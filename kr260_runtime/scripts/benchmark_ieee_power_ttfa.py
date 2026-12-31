#!/usr/bin/env python3
"""
IEEE Fast Evaluation Suite on Xilinx Kria KR260 (Level 3 @ 250 MHz):
  1. Real Board-Level Power & Thermal Profiling via INA260 PMBus (/sys/class/hwmon/)
     - Idle Baseline (FPGA loaded @ 250 MHz)
     - Pure Mode 2 (PS + PL Level 3): per-phase Encoder / Prefill / Decode power (W),
       dynamic delta (Active - Idle W), Energy (J), real measured Board tok/J & Delta tok/J,
       and direct comparison against Vivado Post-Route On-Chip Power (4.328 W).
  2. End-to-End Streaming Speech-to-Speech Time-to-First-Audio (TTFA) Benchmark
     - Overlaps PL LLM Decode (`--stream-text`) with PS Piper TTS (`--json-input`).
     - Reports per-WAV & aggregate: TTFT (Enc+Pre), First-Sentence Text Latency,
       TTFA (Time-to-First-Audio), Stream Wall Latency vs Sequential Equivalent,
       Overlap Savings (s / %), TTFA Reduction (%), and Concurrent Streaming Power (W).

Runs ONLY Mode 2 (PS+PL) — completes all 20 WAVs in ~4–6 minutes (no 107-minute Mode 1 PS).
Zero modifications required to llm_runtime.cpp or benchmark_ps_vs_pl.py.

Usage on KR260:
  # 1. Quick sensor check:
  python3 measure_power_ina260.py --probe

  # 2. Fast 3-WAV smoke test (~45s):
  sudo env RT_NOPREFETCH=1 /usr/bin/python3 -u benchmark_ieee_power_ttfa.py \
    --wav 1,6,11 --idle-s 5 --out-dir ieee_smoke

  # 3. Full 20-WAV IEEE evaluation (~5 min, background-safe):
  nohup sudo env RT_NOPREFETCH=1 /usr/bin/python3 -u benchmark_ieee_power_ttfa.py \
    --idle-s 10 --out-dir ieee_power_ttfa_v3 \
    > ieee_power_ttfa_v3.log 2>&1 &
"""

import argparse
import csv
import json
import os
import queue
import shutil
import statistics
import sys
import tempfile
import threading
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from measure_power_ina260 import BoardPowerMonitor, summarize_samples
from run_s2s import (
    LlmSession,
    PiperSession,
    check_board_health,
    concat_wavs,
    find_piper,
    parse_llm_log,
    resolve_input_wavs,
)

VIVADO_LEVEL3_POWER_W = 4.328  # Post-Route Vivado 2025.2 @ 250 MHz (PS8 2.442W + PL 1.886W)


def resolve_benchmark_wavs(wav_arg, asc_dir):
    if wav_arg:
        return resolve_input_wavs(wav_arg, asc_dir)
    return resolve_input_wavs("1-20", asc_dir)


def run_pure_mode2_power(wav_list, args, bin_path, pkg_dir, tmpl_path, mon, out_dir):
    """
    Phase B: Measure real INA260 board power during pure Mode 2 (PS+PL Level 3)
    inference without TTS contention, tagging exact `m2_encoder`, `m2_prefill`,
    and `m2_decode` windows in real time from llm_runtime's unbuffered stderr.
    """
    print("\n" + "=" * 86)
    print(f"[PHASE B] Pure Mode 2 (PS + PL) Real INA260 Power Benchmark ({len(wav_list)} WAVs)")
    print("=" * 86, flush=True)

    log_dir = os.path.join(out_dir, "m2_logs")
    os.makedirs(log_dir, exist_ok=True)

    with mon.phase("m2_cma_init", restore_phase="between"):
        llm = LlmSession(
            bin_path, pkg_dir, tmpl_path,
            backend="npu", threads=args.threads, max_new=args.max_new,
            spec_k=args.spec_k, max_m=args.max_m, poll_us=0,
            stream_text=False, cpu_affinity=None,
        )
    hw_tag = f" | {llm.hw_info}" if getattr(llm, "hw_info", "") else ""
    print(f"  [Init] LlmSession (--serve, {args.threads}T) pinned CMA ONCE in {llm.init_s:.2f}s{hw_tag}", flush=True)

    results = []
    try:
        if not args.no_warmup and wav_list:
            warm_wav = next((w for w in wav_list if os.path.basename(w).startswith("11.")), wav_list[0])
            print(f"  [Warm-up] Pre-warming Encoder page-cache on {os.path.basename(warm_wav)}...", flush=True)
            with mon.phase("m2_warmup", restore_phase="between"):
                t0 = time.perf_counter()
                llm.run_wav(warm_wav, os.path.join(log_dir, "_warmup.txt"))
                print(f"  [Warm-up] Done in {time.perf_counter() - t0:.2f}s (excluded from metrics)", flush=True)

        for idx, wav_path in enumerate(wav_list, 1):
            wname = os.path.basename(wav_path)
            stem = os.path.splitext(wname)[0]
            out_txt = os.path.join(log_dir, f"{stem}_m2.txt")
            out_log = os.path.join(log_dir, f"{stem}_m2.log")

            def on_line(line):
                if line.startswith("[encoder] mel "):
                    mon.mark("m2_prefill")
                elif line.startswith("[prefill]") and "hang:" in line:
                    mon.mark("m2_decode")

            sample_start_idx = len(mon.get_samples())
            mon.mark("m2_encoder")
            t0 = time.perf_counter()
            log_text = llm.run_wav(wav_path, out_txt, on_line=on_line)
            wall_s = time.perf_counter() - t0
            mon.mark("between")
            wav_samples = mon.get_samples()[sample_start_idx:]

            with open(out_log, "w", encoding="utf-8") as fl:
                fl.write(log_text)

            st = parse_llm_log(log_text)
            p_wav = summarize_samples(wav_samples, phase_filter={"m2_encoder", "m2_prefill", "m2_decode"})
            p_dec = summarize_samples(wav_samples, phase_filter="m2_decode")

            rec = {
                "wav": wname,
                "tokens": st["tokens"],
                "mel_s": round(st["mel_s"], 3),
                "encode_s": round(st["encode_s"], 3),
                "prefill_s": round(st["prefill_s"], 3),
                "decode_s": round(st["decode_s"], 3),
                "infer_s": round(st["infer_s"], 3),
                "wall_s": round(wall_s, 3),
                "tok_per_s": round(st["tok_per_s"], 2),
                "power_mean_w": p_wav["mean_w"],
                "power_peak_w": p_wav["max_w"],
                "decode_power_mean_w": p_dec["mean_w"],
                "energy_j": p_wav["energy_j"],
                "decode_energy_j": p_dec["energy_j"],
            }
            results.append(rec)
            pw_str = (
                f" | P={rec['power_mean_w']:.2f}W (Dec {rec['decode_power_mean_w']:.2f}W, E={rec['energy_j']:.1f}J)"
                if rec["power_mean_w"] is not None and rec["decode_power_mean_w"] is not None
                else (f" | P={rec['power_mean_w']:.2f}W" if rec["power_mean_w"] is not None else "")
            )
            print(
                f"  [M2 {idx:2d}/{len(wav_list)}] {wname:<24s} | {st['infer_s']:5.2f}s "
                f"(Enc {st['encode_s']:4.2f} Pre {st['prefill_s']:4.2f} Dec {st['decode_s']:4.2f}) | "
                f"{st['tokens']:3d} tok @ {st['tok_per_s']:5.2f} tok/s{pw_str}",
                flush=True,
            )
    finally:
        llm.close()

    return {
        "cma_init_s": round(llm.init_s, 3),
        "per_wav": results,
    }


def run_streaming_s2s_ttfa(wav_list, args, bin_path, pkg_dir, tmpl_path, mon, out_dir):
    """
    Phase C: Measure End-to-End Streaming S2S Time-to-First-Audio (TTFA),
    pipeline overlap savings, and concurrent INA260 power across all WAVs.
    """
    print("\n" + "=" * 86)
    print(f"[PHASE C] Streaming S2S TTFA & Concurrent Power Benchmark ({len(wav_list)} WAVs)")
    print("=" * 86, flush=True)

    s2s_dir = os.path.join(out_dir, "stream_s2s")
    os.makedirs(s2s_dir, exist_ok=True)

    p_bin, p_model = find_piper(args.kr260_dir, args.piper_bin, args.tts_model)
    if not (p_bin and p_model and os.path.isfile(p_model)):
        raise RuntimeError(
            "Piper TTS binary/ONNX model not found! "
            "Install Piper in ~/dduong/kr260/tts/ or pass --piper-bin / --tts-model."
        )

    ncpu = os.cpu_count() or 1
    do_pin = args.pin_cores and (ncpu >= 4) and bool(shutil.which("taskset"))
    if do_pin:
        llm_affinity, tts_affinity = "0,1", "2,3"
        llm_threads = min(args.threads, 2)
        tts_threads = min(max(1, args.tts_threads), 2)
    else:
        llm_affinity, tts_affinity = None, None
        llm_threads = args.threads
        tts_threads = max(1, args.tts_threads)

    pin_desc = f"PINNED (LLM:{llm_affinity}/{llm_threads}T | TTS:{tts_affinity}/{tts_threads}T)" if do_pin else f"SHARED (LLM:{llm_threads}T | TTS:{tts_threads}T PASSIVE)"
    print(f"  [Config] Scheduling: {pin_desc} | Poll={args.poll_us}us | SaveWAVs={not args.no_save_wavs}", flush=True)

    with mon.phase("s2s_init", restore_phase="between"):
        piper = PiperSession(
            kr260_dir=args.kr260_dir, piper_bin=args.piper_bin, tts_model=args.tts_model,
            threads=tts_threads, cpu_affinity=tts_affinity,
        )
        llm = LlmSession(
            bin_path, pkg_dir, tmpl_path,
            backend="npu", threads=llm_threads, max_new=args.max_new,
            spec_k=args.spec_k, max_m=args.max_m, poll_us=args.poll_us,
            stream_text=True, cpu_affinity=llm_affinity,
        )
    print(f"  [Init] Piper ({piper.model_name})={piper.init_s:.2f}s | LlmSession (--serve --stream-text)={llm.init_s:.2f}s", flush=True)

    results = []
    try:
        if not args.no_warmup and wav_list:
            warm_wav = next((w for w in wav_list if os.path.basename(w).startswith("11.")), wav_list[0])
            print(f"  [Warm-up] Pre-warming Streaming S2S on {os.path.basename(warm_wav)}...", flush=True)
            with mon.phase("s2s_warmup", restore_phase="between"):
                t0 = time.perf_counter()
                llm.run_wav(warm_wav, os.path.join(s2s_dir, "_warmup.txt"))
                print(f"  [Warm-up] Done in {time.perf_counter() - t0:.2f}s (excluded from metrics)", flush=True)

        for idx, wav_path in enumerate(wav_list, 1):
            wname = os.path.basename(wav_path)
            stem = os.path.splitext(wname)[0]
            out_txt = os.path.join(s2s_dir, f"{stem}_stream.txt")
            out_log = os.path.join(s2s_dir, f"{stem}_stream.log")
            out_wav = os.path.join(s2s_dir, f"{stem}_stream_answer.wav")

            sent_q = queue.Queue()
            chunk_wavs = []
            tts_err = []
            tts_busy_s = [0.0]
            first_sent_text_s = [None]
            first_sent_str = [""]
            first_chunk_tts_s = [None]
            first_chunk_audio_s = [None]
            ttfa_s = [None]
            ttft_wall_s = [None]
            llm_done_s = [None]
            tmp_dir = tempfile.mkdtemp(prefix="ieee_ttfa_")

            t_start = time.perf_counter()

            def tts_worker():
                cidx = 0
                while True:
                    item = sent_q.get()
                    if item is None:
                        sent_q.task_done()
                        break
                    cwav = os.path.join(tmp_dir, f"chunk_{cidx:03d}.wav")
                    try:
                        r = piper.synthesize(item, cwav)
                        tts_busy_s[0] += r["tts_s"]
                        chunk_wavs.append(cwav)
                        if ttfa_s[0] is None:
                            ttfa_s[0] = time.perf_counter() - t_start
                            first_chunk_tts_s[0] = r["tts_s"]
                            first_chunk_audio_s[0] = r["wav_info"]["duration_s"]
                    except Exception as exc:
                        tts_err.append(exc)
                    finally:
                        cidx += 1
                        sent_q.task_done()

            worker = threading.Thread(target=tts_worker, daemon=True)
            worker.start()

            def on_line(line):
                if line.startswith("[prefill]") and "hang:" in line and ttft_wall_s[0] is None:
                    ttft_wall_s[0] = time.perf_counter() - t_start

            def on_sentence(sent):
                if first_sent_text_s[0] is None:
                    first_sent_text_s[0] = time.perf_counter() - t_start
                    first_sent_str[0] = sent
                sent_q.put(sent)

            sample_start_idx = len(mon.get_samples())
            mon.mark("s2s_stream")
            try:
                log_text = llm.run_wav(wav_path, out_txt, on_sentence=on_sentence, on_line=on_line)
                llm_done_s[0] = time.perf_counter() - t_start
            finally:
                sent_q.put(None)
                worker.join()
            stream_wall_s = time.perf_counter() - t_start
            mon.mark("between")
            wav_samples = mon.get_samples()[sample_start_idx:]

            with open(out_log, "w", encoding="utf-8") as fl:
                fl.write(log_text)

            if tts_err:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise RuntimeError(f"Streaming TTS failed on {wname}: {tts_err[0]}")

            answer_text = ""
            if os.path.isfile(out_txt):
                with open(out_txt, "r", encoding="utf-8", errors="replace") as ft:
                    answer_text = ft.read().strip()

            audio_dur_s = 0.0
            if chunk_wavs:
                if args.no_save_wavs:
                    # Validate and sum duration without writing final concatenated file
                    wi = concat_wavs(chunk_wavs, os.path.join(tmp_dir, "merged.wav"))
                    audio_dur_s = wi["duration_s"]
                else:
                    wi = concat_wavs(chunk_wavs, out_wav)
                    audio_dur_s = wi["duration_s"]
            elif answer_text:
                # Fallback if no sentence boundary emitted
                target = os.path.join(tmp_dir, "merged.wav") if args.no_save_wavs else out_wav
                r = piper.synthesize(answer_text, target)
                tts_busy_s[0] += r["tts_s"]
                audio_dur_s = r["wav_info"]["duration_s"]
                ttfa_s[0] = time.perf_counter() - t_start
                stream_wall_s = ttfa_s[0]
                first_chunk_tts_s[0] = r["tts_s"]
                first_chunk_audio_s[0] = audio_dur_s

            shutil.rmtree(tmp_dir, ignore_errors=True)

            st = parse_llm_log(log_text)
            ttft_s = st["mel_s"] + st["encode_s"] + st["prefill_s"]
            if ttfa_s[0] is None:
                ttfa_s[0] = stream_wall_s
            if first_sent_text_s[0] is None:
                first_sent_text_s[0] = llm_done_s[0] or st["infer_s"]

            # Sequential equivalent: full LLM inference + full Piper synthesis back-to-back
            seq_equiv_s = st["infer_s"] + tts_busy_s[0]
            overlap_saved_s = max(0.0, seq_equiv_s - stream_wall_s)
            overlap_saved_pct = (100.0 * overlap_saved_s / seq_equiv_s) if seq_equiv_s > 0 else 0.0
            ttfa_reduction_pct = (100.0 * (seq_equiv_s - ttfa_s[0]) / seq_equiv_s) if seq_equiv_s > 0 else 0.0
            ttfa_speedup_x = (seq_equiv_s / ttfa_s[0]) if ttfa_s[0] > 0 else 0.0
            rtf = (tts_busy_s[0] / audio_dur_s) if audio_dur_s > 0 else 0.0

            p_wav = summarize_samples(wav_samples, phase_filter="s2s_stream")

            rec = {
                "wav": wname,
                "tokens": st["tokens"],
                "chunks": len(chunk_wavs),
                "ttft_s": round(ttft_s, 3),
                "first_sent_text_s": round(first_sent_text_s[0], 3),
                "first_chunk_tts_s": round(first_chunk_tts_s[0] or 0.0, 3),
                "first_chunk_audio_s": round(first_chunk_audio_s[0] or 0.0, 3),
                "ttfa_s": round(ttfa_s[0], 3),
                "llm_infer_s": round(st["infer_s"], 3),
                "llm_decode_tok_s": round(st["tok_per_s"], 2),
                "tts_busy_s": round(tts_busy_s[0], 3),
                "audio_dur_s": round(audio_dur_s, 3),
                "tts_rtf": round(rtf, 3),
                "stream_wall_s": round(stream_wall_s, 3),
                "seq_equiv_s": round(seq_equiv_s, 3),
                "overlap_saved_s": round(overlap_saved_s, 3),
                "overlap_saved_pct": round(overlap_saved_pct, 1),
                "ttfa_reduction_pct": round(ttfa_reduction_pct, 1),
                "ttfa_speedup_x": round(ttfa_speedup_x, 2),
                "power_mean_w": p_wav["mean_w"],
                "power_peak_w": p_wav["max_w"],
                "energy_j": p_wav["energy_j"],
                "first_sentence_preview": first_sent_str[0][:80],
            }
            results.append(rec)

            pw_s = f" | P={rec['power_mean_w']:.2f}W" if rec["power_mean_w"] is not None else ""
            print(
                f"  [S2S {idx:2d}/{len(wav_list)}] {wname:<24s} | TTFT={rec['ttft_s']:4.2f}s | "
                f"TTFA={rec['ttfa_s']:5.2f}s (vs Seq {rec['seq_equiv_s']:5.2f}s -> -{rec['ttfa_reduction_pct']:4.1f}% / {rec['ttfa_speedup_x']:.2f}x) | "
                f"Wall={rec['stream_wall_s']:5.2f}s (saved {rec['overlap_saved_s']:4.2f}s) | {rec['chunks']} ch{pw_s}",
                flush=True,
            )
    finally:
        llm.close()
        piper.close()

    return {
        "scheduling": pin_desc,
        "piper_init_s": round(piper.init_s, 3),
        "llm_init_s": round(llm.init_s, 3),
        "per_wav": results,
    }


def build_ieee_summary(mon_report, m2_res, s2s_res, all_samples=None):
    """Aggregate publication-ready IEEE Table I (Power) & Table II (TTFA) summaries."""
    by_ph = mon_report.get("by_phase", {})
    idle_st = by_ph.get("idle", {})
    idle_w = idle_st.get("mean_w")

    summary = {
        "vivado_onchip_power_w": VIVADO_LEVEL3_POWER_W,
        "ina260_available": mon_report.get("sensor_available", False),
        "ina260_sensor": mon_report.get("sensor"),
        "power_table": {},
        "ttfa_summary": {},
    }

    if idle_st.get("samples", 0) > 0:
        summary["power_table"]["idle"] = idle_st

    if m2_res and m2_res["per_wav"]:
        rows = m2_res["per_wav"]
        tot_tok = sum(r["tokens"] for r in rows)
        tot_dec_s = sum(r["decode_s"] for r in rows)
        tot_inf_s = sum(r["infer_s"] for r in rows)
        avg_tps = statistics.fmean(r["tok_per_s"] for r in rows)
        wt_tps = (tot_tok / tot_dec_s) if tot_dec_s > 0 else 0.0

        for ph in ("m2_encoder", "m2_prefill", "m2_decode"):
            if ph in by_ph and by_ph[ph].get("samples", 0) > 0:
                summary["power_table"][ph] = by_ph[ph]

        if all_samples:
            m2_all = summarize_samples(
                all_samples,
                phase_filter={"m2_encoder", "m2_prefill", "m2_decode"},
                idle_mean_w=idle_w,
            )
            if m2_all.get("samples", 0) > 0:
                summary["power_table"]["m2_active"] = m2_all

        dec_st = by_ph.get("m2_decode", {})
        dec_w = dec_st.get("mean_w")
        dec_dw = dec_st.get("delta_vs_idle_w")
        act_st = summary["power_table"].get("m2_active", {})

        summary["mode2_metrics"] = {
            "wavs": len(rows),
            "total_tokens": tot_tok,
            "total_infer_s": round(tot_inf_s, 2),
            "avg_infer_s": round(tot_inf_s / len(rows), 2),
            "avg_decode_tok_s": round(avg_tps, 2),
            "weighted_decode_tok_s": round(wt_tps, 2),
            "vivado_tok_per_j_avg": round(avg_tps / VIVADO_LEVEL3_POWER_W, 2),
            "measured_board_active_w": act_st.get("mean_w"),
            "measured_board_active_energy_j": act_st.get("energy_j"),
            "measured_energy_per_wav_j": round(act_st["energy_j"] / len(rows), 2) if act_st.get("energy_j") else None,
            "measured_board_decode_w": dec_w,
            "measured_delta_decode_w": dec_dw,
            "measured_board_tok_per_j": round(avg_tps / dec_w, 2) if dec_w and dec_w > 0 else None,
            "measured_delta_tok_per_j": round(avg_tps / dec_dw, 2) if dec_dw and dec_dw > 0 else None,
        }

    if s2s_res and s2s_res["per_wav"]:
        rows = s2s_res["per_wav"]
        n = len(rows)
        if "s2s_stream" in by_ph and by_ph["s2s_stream"].get("samples", 0) > 0:
            summary["power_table"]["s2s_stream"] = by_ph["s2s_stream"]

        avg_ttft = statistics.fmean(r["ttft_s"] for r in rows)
        avg_ttfa = statistics.fmean(r["ttfa_s"] for r in rows)
        p50_ttfa = statistics.median(r["ttfa_s"] for r in rows)
        min_ttfa_row = min(rows, key=lambda r: r["ttfa_s"])
        max_ttfa_row = max(rows, key=lambda r: r["ttfa_s"])
        avg_wall = statistics.fmean(r["stream_wall_s"] for r in rows)
        avg_seq = statistics.fmean(r["seq_equiv_s"] for r in rows)
        tot_wall = sum(r["stream_wall_s"] for r in rows)
        tot_seq = sum(r["seq_equiv_s"] for r in rows)
        tot_saved = max(0.0, tot_seq - tot_wall)
        avg_rtf = (sum(r["tts_busy_s"] for r in rows) / sum(r["audio_dur_s"] for r in rows)) if sum(r["audio_dur_s"] for r in rows) > 0 else 0.0
        avg_dec_tps = statistics.fmean(r["llm_decode_tok_s"] for r in rows)

        summary["ttfa_summary"] = {
            "wavs": n,
            "scheduling": s2s_res["scheduling"],
            "avg_ttft_s": round(avg_ttft, 2),
            "avg_ttfa_s": round(avg_ttfa, 2),
            "p50_ttfa_s": round(p50_ttfa, 2),
            "min_ttfa_s": round(min_ttfa_row["ttfa_s"], 2),
            "min_ttfa_wav": min_ttfa_row["wav"],
            "max_ttfa_s": round(max_ttfa_row["ttfa_s"], 2),
            "max_ttfa_wav": max_ttfa_row["wav"],
            "avg_stream_wall_s": round(avg_wall, 2),
            "avg_seq_equiv_s": round(avg_seq, 2),
            "total_stream_wall_s": round(tot_wall, 2),
            "total_seq_equiv_s": round(tot_seq, 2),
            "total_overlap_saved_s": round(tot_saved, 2),
            "overlap_saved_pct": round(100.0 * tot_saved / tot_seq, 1) if tot_seq > 0 else 0.0,
            "avg_ttfa_reduction_pct": round(100.0 * (avg_seq - avg_ttfa) / avg_seq, 1) if avg_seq > 0 else 0.0,
            "avg_ttfa_speedup_x": round(avg_seq / avg_ttfa, 2) if avg_ttfa > 0 else 0.0,
            "avg_stream_decode_tok_s": round(avg_dec_tps, 2),
            "overall_tts_rtf": round(avg_rtf, 3),
        }

    return summary


def print_ieee_tables(summary, s2s_res):
    print("\n" + "=" * 96)
    print(" TABLE I: MEASURED KR260 BOARD POWER (INA260 PMBus) & THERMAL PROFILE vs VIVADO ESTIMATOR")
    print("=" * 96)
    if not summary["ina260_available"]:
        print("  [NOTE] INA260 sensor was not detected on this host (power columns N/A).")
    else:
        hdr = f"{'Phase':<14s} | {'Mean W':>7s} | {'Std W':>6s} | {'P95 W':>7s} | {'Peak W':>7s} | {'dW vs Idle':>10s} | {'Energy J':>9s} | {'V / A':>12s} | {'PS/PL Max C':>11s}"
        print(hdr)
        print("-" * len(hdr))
        for ph, st in summary["power_table"].items():
            dw = f"{st['delta_vs_idle_w']:+9.3f}W" if st["delta_vs_idle_w"] is not None else f"{'—':>10s}"
            va = f"{st['mean_v']:.2f}V/{st['mean_a']:.2f}A" if st["mean_v"] is not None and st["mean_a"] is not None else "N/A"
            ps_t = f"{st['ps_temp_max_c']:.1f}" if st["ps_temp_max_c"] is not None else "-"
            pl_t = f"{st['pl_temp_max_c']:.1f}" if st["pl_temp_max_c"] is not None else "-"
            print(
                f"{ph:<14s} | {st['mean_w']:7.3f} | {st['std_w']:6.3f} | {st['p95_w']:7.3f} | {st['max_w']:7.3f} | "
                f"{dw} | {st['energy_j']:9.2f} | {va:>12s} | {ps_t+'/'+pl_t:>11s}"
            )
        m2 = summary.get("mode2_metrics")
        if m2:
            print("-" * len(hdr))
            bw = f"{m2['measured_board_decode_w']:.3f} W" if m2["measured_board_decode_w"] is not None else "N/A"
            btj = f"{m2['measured_board_tok_per_j']:.2f} tok/J" if m2["measured_board_tok_per_j"] is not None else "N/A"
            dw = f"{m2['measured_delta_decode_w']:.3f} W" if m2["measured_delta_decode_w"] is not None else "N/A"
            dtj = f"{m2['measured_delta_tok_per_j']:.2f} tok/J" if m2["measured_delta_tok_per_j"] is not None else "N/A"
            print(
                f"  Decode Efficiency: Vivado On-Chip ({VIVADO_LEVEL3_POWER_W:.3f} W) = {m2['vivado_tok_per_j_avg']:.2f} tok/J | "
                f"Measured SOM ({bw}) = {btj} | Dynamic Delta ({dw}) = {dtj}"
            )

    if s2s_res and s2s_res["per_wav"]:
        ts = summary["ttfa_summary"]
        print("\n" + "=" * 96)
        print(" TABLE II: END-TO-END STREAMING S2S TIME-TO-FIRST-AUDIO (TTFA) vs SEQUENTIAL S2S")
        print("=" * 96)
        hdr2 = f"{'WAV':<24s} | {'Tok':>3s} | {'Ch':>2s} | {'TTFT':>6s} | {'TTFA':>6s} | {'Stream':>6s} | {'SeqEq':>6s} | {'Saved':>11s} | {'TTFA Gain':>12s}"
        print(hdr2)
        print("-" * len(hdr2))
        for r in s2s_res["per_wav"]:
            print(
                f"{r['wav']:<24s} | {r['tokens']:3d} | {r['chunks']:2d} | {r['ttft_s']:5.2f}s | {r['ttfa_s']:5.2f}s | "
                f"{r['stream_wall_s']:5.2f}s | {r['seq_equiv_s']:5.2f}s | {r['overlap_saved_s']:4.2f}s ({r['overlap_saved_pct']:4.1f}%) | "
                f"-{r['ttfa_reduction_pct']:4.1f}% ({r['ttfa_speedup_x']:4.2f}x)"
            )
        print("-" * len(hdr2))
        print(
            f"  SUMMARY ({ts['wavs']} WAVs | {ts['scheduling']}):\n"
            f"    Avg TTFT (Enc + Pre)       : {ts['avg_ttft_s']:.2f} s\n"
            f"    Avg TTFA (First Audio Out) : {ts['avg_ttfa_s']:.2f} s  (Median {ts['p50_ttfa_s']:.2f} s | Best {ts['min_ttfa_s']:.2f} s on {ts['min_ttfa_wav']} | Max {ts['max_ttfa_s']:.2f} s on {ts['max_ttfa_wav']})\n"
            f"    Avg Stream Wall vs Seq Eq  : {ts['avg_stream_wall_s']:.2f} s vs {ts['avg_seq_equiv_s']:.2f} s  (Saved {ts['total_overlap_saved_s']:.2f} s = -{ts['overlap_saved_pct']:.1f}% total)\n"
            f"    Perceived TTFA Reduction   : -{ts['avg_ttfa_reduction_pct']:.1f}% ({ts['avg_ttfa_speedup_x']:.2f}x faster time-to-first-audio vs sequential S2S)\n"
            f"    Streaming Decode / TTS RTF : {ts['avg_stream_decode_tok_s']:.2f} tok/s | RTF = {ts['overall_tts_rtf']:.3f}"
        )
    print("=" * 96)


def save_ttfa_csv(s2s_res, csv_path):
    if not (s2s_res and s2s_res["per_wav"]):
        return
    cols = [
        "wav", "tokens", "chunks", "ttft_s", "first_sent_text_s", "first_chunk_tts_s",
        "first_chunk_audio_s", "ttfa_s", "llm_infer_s", "llm_decode_tok_s",
        "tts_busy_s", "audio_dur_s", "tts_rtf", "stream_wall_s", "seq_equiv_s",
        "overlap_saved_s", "overlap_saved_pct", "ttfa_reduction_pct", "ttfa_speedup_x",
        "power_mean_w", "power_peak_w", "energy_j",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in s2s_res["per_wav"]:
            w.writerow(r)


def main():
    default_kr260 = os.path.dirname(SCRIPT_DIR)
    default_asc = os.path.join(os.path.dirname(default_kr260), "Audio_Speech_Conversation")
    if not os.path.isdir(default_kr260):
        default_kr260 = os.path.expanduser("~/dduong/kr260")
    if not os.path.isdir(default_asc):
        default_asc = os.path.expanduser("~/dduong/Audio_Speech_Conversation")

    ap = argparse.ArgumentParser(
        description="IEEE Fast Benchmark: INA260 Real Board Power + Streaming S2S TTFA on Kria KR260"
    )
    ap.add_argument("--wav", default="", help="WAV subset (e.g. '1,6,11' or '1-20'; default: all 20 WAVs)")
    ap.add_argument("--out-dir", default="ieee_power_ttfa_v3", help="Output directory (default: ieee_power_ttfa_v3)")
    ap.add_argument("--kr260-dir", default=default_kr260, help="Path to kr260 directory")
    ap.add_argument("--asc-dir", default=default_asc, help="Path to Audio_Speech_Conversation directory")
    ap.add_argument("--idle-s", type=float, default=10.0, help="Idle baseline sampling seconds (default: 10)")
    ap.add_argument("--hz", type=float, default=10.0, help="INA260 sampling frequency Hz (default: 10)")
    ap.add_argument("--threads", type=int, default=4, help="LLM CPU threads (default: 4)")
    ap.add_argument("--tts-threads", type=int, default=2, help="Piper TTS threads in streaming mode (default: 2)")
    ap.add_argument("--max-new", type=int, default=200, help="Max generated tokens (default: 200)")
    ap.add_argument("--max-m", type=int, default=256, help="Max M rows per PL tile (default: 256)")
    ap.add_argument("--spec-k", type=int, default=0, help="Speculative draft k (default: 0 for Level 3 GEMV64)")
    ap.add_argument("--poll-us", type=int, default=0, help="PL wait poll_us in streaming mode (default: 0)")
    ap.add_argument("--pin-cores", dest="pin_cores", action="store_true", default=True,
                    help="Isolate CPU cores in Streaming S2S via taskset (LLM:0,1 2T | Piper:2,3 2T) to eliminate barrier preemption (default: ON)")
    ap.add_argument("--no-pin-cores", dest="pin_cores", action="store_false",
                    help="Disable CPU core isolation in Streaming S2S (for A/B barrier contention ablation)")
    ap.add_argument("--no-pure-m2", action="store_true", help="Skip Phase B (Pure Mode 2 Power)")
    ap.add_argument("--no-stream-s2s", action="store_true", help="Skip Phase C (Streaming S2S TTFA)")
    ap.add_argument("--no-warmup", action="store_true", help="Skip Encoder page-cache warmup")
    ap.add_argument("--no-save-wavs", action="store_true", help="Do not persist synthesized streaming .wav files")
    ap.add_argument("--piper-bin", default="", help="Explicit path to piper executable")
    ap.add_argument("--tts-model", default="", help="Explicit path to Piper .onnx model")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tools_dir = os.path.join(args.kr260_dir, "tools")
    pkg_dir = os.path.join(args.kr260_dir, "pkg_v1")
    bin_path = os.path.join(tools_dir, "llm_runtime")
    tmpl_path = os.path.join(tools_dir, "in_clip00", "ids.i32")
    if not os.path.isfile(bin_path):
        sys.exit(f"ERROR: llm_runtime binary not found at {bin_path}")

    wav_list = resolve_benchmark_wavs(args.wav, args.asc_dir)
    print("=" * 86)
    print(" IEEE FAST EVALUATION SUITE: INA260 BOARD POWER + STREAMING S2S TTFA (KR260)")
    print("=" * 86)
    print(f"  WAVs={len(wav_list)} | Threads={args.threads} | TTS_Threads={args.tts_threads} | "
          f"Idle={args.idle_s:.0f}s | INA260={args.hz:.0f}Hz | Out={os.path.abspath(args.out_dir)}")
    # Automatically reclaim stale Linux page cache if running as root before CMA pinning
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        try:
            if hasattr(os, "sync"):
                os.sync()
            with open("/proc/sys/vm/drop_caches", "w", encoding="utf-8") as fdc:
                fdc.write("3\n")
            print("  [Mem] Dropped Linux page cache (sync + drop_caches=3) before suite start.", flush=True)
        except OSError:
            pass
    check_board_health("npu")

    mon = BoardPowerMonitor(sample_hz=args.hz)
    if mon.available:
        print(f"  [INA260] Sensor READY: {mon.sensor['name']} ({mon.sensor['hwmon_dir']}) | "
              f"Thermals: {[z['type'] for z in mon.zones]}", flush=True)
    else:
        print("  [WARN] INA260 sensor not found under /sys/class/hwmon — continuing with TTFA timing only.", flush=True)

    t_suite_0 = time.perf_counter()
    m2_res = None
    s2s_res = None

    mon.start(initial_phase="idle")
    try:
        if args.idle_s > 0:
            print(f"\n[PHASE A] Sampling Idle Baseline Power for {args.idle_s:.1f}s...", flush=True)
            time.sleep(args.idle_s)
            idle_snap = summarize_samples(mon.get_samples(), phase_filter="idle")
            if idle_snap["mean_w"] is not None:
                print(
                    f"  [Idle DONE] Mean={idle_snap['mean_w']:.3f}W (std={idle_snap['std_w']:.3f}W, "
                    f"V={idle_snap['mean_v']:.2f}V, I={idle_snap['mean_a']:.2f}A, "
                    f"PS={idle_snap['ps_temp_max_c']}C, PL={idle_snap['pl_temp_max_c']}C)",
                    flush=True,
                )

        if not args.no_pure_m2:
            m2_res = run_pure_mode2_power(wav_list, args, bin_path, pkg_dir, tmpl_path, mon, args.out_dir)

        if not args.no_stream_s2s:
            s2s_res = run_streaming_s2s_ttfa(wav_list, args, bin_path, pkg_dir, tmpl_path, mon, args.out_dir)
    finally:
        mon.stop()

    suite_wall_s = time.perf_counter() - t_suite_0
    mon_report = mon.summarize_all(idle_phase="idle")
    summary = build_ieee_summary(mon_report, m2_res, s2s_res, all_samples=mon.get_samples())
    print_ieee_tables(summary, s2s_res)

    # Save outputs
    csv_pwr = os.path.join(args.out_dir, "ina260_timeseries.csv")
    csv_ttfa = os.path.join(args.out_dir, "ttfa_per_wav.csv")
    json_out = os.path.join(args.out_dir, "ieee_power_ttfa_report.json")

    if mon.available:
        mon.save_csv(csv_pwr)
    save_ttfa_csv(s2s_res, csv_ttfa)

    full_payload = {
        "suite_wall_s": round(suite_wall_s, 2),
        "config": vars(args),
        "summary": summary,
        "power_raw_summary": mon_report,
        "mode2_power": m2_res,
        "streaming_s2s_ttfa": s2s_res,
    }
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(full_payload, f, indent=2, ensure_ascii=False)

    print(f"\n[ALL DONE in {suite_wall_s:.1f}s]")
    print(f"  JSON Report : {os.path.abspath(json_out)}")
    if mon.available:
        print(f"  Power CSV   : {os.path.abspath(csv_pwr)}")
    if s2s_res:
        print(f"  TTFA CSV    : {os.path.abspath(csv_ttfa)}")


if __name__ == "__main__":
    main()
