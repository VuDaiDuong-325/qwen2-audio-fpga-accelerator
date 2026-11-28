#!/usr/bin/env python3
"""
End-to-End Speech-to-Speech (WAV -> Qwen2-Audio INT8 on KR260 -> TTS -> WAV)
Decoupled pipeline keeping llm_runtime bit-exact and preventing RAM/CMA contention.
All console outputs are in English.
"""

import argparse
import glob
import json
import os
import re
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave


def clean_text_for_tts(text):
    """Strip markdown symbols and normalize whitespace for clean TTS pronunciation."""
    if not text:
        return ""
    t = text.strip()
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
    t = re.sub(r"\*(.+?)\*", r"\1", t)
    t = re.sub(r"`(.+?)`", r"\1", t)
    t = re.sub(r"^#+\s*", "", t, flags=re.MULTILINE)
    t = re.sub(r"^\s*[-*•]\s+", "", t, flags=re.MULTILINE)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def validate_wav(wav_path):
    """Verify output WAV exists, is valid RIFF/WAVE, and return metadata dict."""
    if not os.path.isfile(wav_path):
        raise RuntimeError(f"Output WAV file not created: {wav_path}")
    size_bytes = os.path.getsize(wav_path)
    if size_bytes <= 44:
        raise RuntimeError(f"Output WAV is empty or invalid ({size_bytes} bytes): {wav_path}")
    with wave.open(wav_path, "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
    duration_s = (nframes / float(framerate)) if framerate > 0 else 0.0
    return {
        "path": wav_path,
        "size_bytes": size_bytes,
        "channels": channels,
        "bits": sampwidth * 8,
        "sample_rate": framerate,
        "frames": nframes,
        "duration_s": duration_s,
    }


def find_piper(kr260_dir, piper_bin_arg="", model_arg=""):
    """Locate Piper binary and ONNX voice model automatically."""
    piper_bin = piper_bin_arg
    if not piper_bin:
        candidates = [
            os.path.join(kr260_dir, "tts", "piper", "piper"),
            os.path.expanduser("~/dduong/kr260/tts/piper/piper"),
            shutil.which("piper") or "",
        ]
        for c in candidates:
            if c and os.path.isfile(c) and os.access(c, os.X_OK):
                piper_bin = c
                break

    model_path = model_arg
    if not model_path:
        search_dirs = [
            os.path.join(kr260_dir, "tts"),
            os.path.join(kr260_dir, "tts", "piper"),
            os.path.expanduser("~/dduong/kr260/tts"),
        ]
        for d in search_dirs:
            if os.path.isdir(d):
                found = sorted(glob.glob(os.path.join(d, "*.onnx")))
                if found:
                    model_path = found[0]
                    break

    return piper_bin, model_path


class PiperSession:
    """
    Persistent Piper TTS process using `--json-input`.
    Loads the ONNX model ONCE (measured as `init_s`), eliminating ~1.8 s cold-start
    overhead on every subsequent utterance while keeping `llm_runtime` decoupled.
    """

    def __init__(self, kr260_dir="", piper_bin="", tts_model="", warmup_timeout_s=90.0):
        self.piper_bin, self.model_path = find_piper(kr260_dir, piper_bin, tts_model)
        if not (self.piper_bin and os.path.isfile(self.piper_bin)):
            raise RuntimeError(f"Piper binary not found: {self.piper_bin or '(auto)'}")
        if not (self.model_path and os.path.isfile(self.model_path)):
            raise RuntimeError(f"Piper ONNX model not found: {self.model_path or '(auto)'}")

        self.model_name = os.path.basename(self.model_path)
        self.proc = None
        self._stderr_lines = []
        self._stderr_thread = None
        self.init_s = 0.0
        self._start_and_warmup(warmup_timeout_s)

    def _drain_stderr(self):
        try:
            for line in self.proc.stderr:
                self._stderr_lines.append(line.rstrip())
                if len(self._stderr_lines) > 40:
                    self._stderr_lines.pop(0)
        except Exception:
            pass

    def _readline_with_timeout(self, timeout_s):
        if os.name == "posix" and self.proc and self.proc.stdout:
            ready, _, _ = select.select([self.proc.stdout], [], [], timeout_s)
            if not ready:
                raise TimeoutError(f"Piper persistent process timed out after {timeout_s:.0f}s")
        return self.proc.stdout.readline()

    def _start_and_warmup(self, timeout_s):
        env = os.environ.copy()
        piper_dir = os.path.dirname(os.path.abspath(self.piper_bin))
        env["LD_LIBRARY_PATH"] = piper_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

        cmd = [self.piper_bin, "--model", self.model_path, "--json-input"]
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

        # Perform a tiny 1-word warmup so `init_s` captures one-time ONNX load cleanly
        # and verifies `--json-input` support before processing real answers.
        fd, tmp_wav = tempfile.mkstemp(prefix="piper_warmup_", suffix=".wav")
        os.close(fd)
        try:
            payload = json.dumps({"text": "Ready.", "output_file": tmp_wav}, ensure_ascii=False)
            self.proc.stdin.write(payload + "\n")
            self.proc.stdin.flush()
            out_line = self._readline_with_timeout(timeout_s)
            if not out_line or self.proc.poll() is not None:
                err_tail = "\n".join(self._stderr_lines[-10:])
                raise RuntimeError(f"Piper --json-input warmup failed (rc={self.proc.poll()}): {err_tail}")
            validate_wav(tmp_wav)
            self.init_s = time.perf_counter() - t0
        except Exception:
            self.close()
            raise
        finally:
            if os.path.exists(tmp_wav):
                try:
                    os.remove(tmp_wav)
                except OSError:
                    pass

    def synthesize(self, text, out_wav, timeout_s=300.0):
        clean_txt = clean_text_for_tts(text)
        if not clean_txt:
            raise RuntimeError("Empty text provided to TTS synthesizer.")
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError("Piper persistent session is not running.")

        abs_out = os.path.abspath(out_wav)
        out_dir = os.path.dirname(abs_out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        if os.path.exists(abs_out):
            try:
                os.remove(abs_out)
            except OSError:
                pass

        t0 = time.perf_counter()
        payload = json.dumps({"text": clean_txt, "output_file": abs_out}, ensure_ascii=False)
        self.proc.stdin.write(payload + "\n")
        self.proc.stdin.flush()
        out_line = self._readline_with_timeout(timeout_s)
        tts_s = time.perf_counter() - t0

        if not out_line or self.proc.poll() is not None:
            err_tail = "\n".join(self._stderr_lines[-10:])
            raise RuntimeError(f"Piper synthesis failed (rc={self.proc.poll()}): {err_tail}")

        info = validate_wav(out_wav)
        return {
            "engine": "piper",
            "model": self.model_name,
            "tts_s": tts_s,
            "wav_info": info,
            "persistent": True,
        }

    def close(self):
        if self.proc is not None:
            try:
                if self.proc.stdin and not self.proc.stdin.closed:
                    self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=2)
                except Exception:
                    pass
            self.proc = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


def synthesize_wav(text, out_wav, engine="auto", kr260_dir="", piper_bin="", tts_model=""):
    """
    Synthesize text to a WAV file using Piper (preferred) or espeak-ng/espeak fallback.
    Returns dict: {engine, tts_s, wav_info}.
    """
    clean_txt = clean_text_for_tts(text)
    if not clean_txt:
        raise RuntimeError("Empty text provided to TTS synthesizer.")

    out_dir = os.path.dirname(os.path.abspath(out_wav))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    p_bin, p_model = find_piper(kr260_dir, piper_bin, tts_model)
    espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak") or ""

    chosen = engine
    if chosen == "auto":
        if p_bin and p_model and os.path.isfile(p_model):
            chosen = "piper"
        elif espeak_bin:
            chosen = "espeak"
        else:
            raise RuntimeError(
                "No TTS engine found! Install Piper in ~/dduong/kr260/tts/ "
                "or install espeak-ng (sudo apt install -y espeak-ng)."
            )

    t0 = time.perf_counter()
    if chosen == "piper":
        if not (p_bin and os.path.isfile(p_bin)):
            raise RuntimeError(f"Piper binary not found: {p_bin or '(auto)'}")
        if not (p_model and os.path.isfile(p_model)):
            raise RuntimeError(f"Piper ONNX model not found: {p_model or '(auto)'}")
        env = os.environ.copy()
        piper_dir = os.path.dirname(os.path.abspath(p_bin))
        env["LD_LIBRARY_PATH"] = piper_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        cmd = [p_bin, "--model", p_model, "--output_file", out_wav]
        proc = subprocess.run(
            cmd,
            input=(clean_txt + "\n").encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Piper TTS failed (exit {proc.returncode}): {proc.stderr.decode('utf-8', errors='replace')}"
            )
    elif chosen == "espeak":
        if not espeak_bin:
            raise RuntimeError("espeak-ng/espeak not found! Install via: sudo apt install -y espeak-ng")
        cmd = [espeak_bin, "-s", "160", "-w", out_wav, clean_txt]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            raise RuntimeError(
                f"espeak failed (exit {proc.returncode}): {proc.stderr.decode('utf-8', errors='replace')}"
            )
    else:
        raise RuntimeError(f"Unsupported TTS engine: {chosen}")

    tts_s = time.perf_counter() - t0
    info = validate_wav(out_wav)
    return {
        "engine": chosen,
        "model": os.path.basename(p_model) if chosen == "piper" else os.path.basename(espeak_bin),
        "tts_s": tts_s,
        "wav_info": info,
    }


def check_board_health(backend):
    """Lightweight pre-flight check for RAM, CMA, and FPGA bitstream state on KR260."""
    meminfo = {}
    if os.path.isfile("/proc/meminfo"):
        with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    meminfo[parts[0].rstrip(":")] = int(parts[1])  # kB

    mem_avail_mb = meminfo.get("MemAvailable", 0) / 1024.0
    cma_free_mb = meminfo.get("CmaFree", 0) / 1024.0
    cma_total_mb = meminfo.get("CmaTotal", 0) / 1024.0

    fpga_state = "N/A"
    fpga_path = "/sys/class/fpga_manager/fpga0/state"
    if os.path.isfile(fpga_path):
        with open(fpga_path, "r", encoding="utf-8", errors="ignore") as f:
            fpga_state = f.read().strip()

    print(
        f"[CHECK] MemAvailable={mem_avail_mb:.0f} MB | "
        f"CmaFree={cma_free_mb:.0f}/{cma_total_mb:.0f} MB | FPGA={fpga_state}"
    )

    if backend == "npu":
        if fpga_state not in ("operating", "N/A"):
            print(
                f"[WARN] FPGA state is '{fpga_state}' (expected 'operating'). "
                "Load bitstream first with: ./kr260_check.sh bit"
            )
        if cma_total_mb > 0 and cma_free_mb < 650:
            print(
                f"[WARN] CmaFree ({cma_free_mb:.0f} MB) is low (< 650 MB). "
                "Consider freeing caches: sync && echo 3 | sudo tee /proc/sys/vm/drop_caches"
            )


def parse_llm_log(log_text):
    """Parse phase timings and token count from llm_runtime log output."""
    def grab(pat, default=0.0):
        m = re.search(pat, log_text)
        return float(m.group(1)) if m else default

    load_s = grab(r"\[load\].*?\s([0-9.]+)\s*s")
    mel_s = grab(r"\[mel\].*?\(([0-9.]+)\s*s\)")
    enc_s = grab(r"\[encoder\].*?:\s*([0-9.]+)\s*s")
    pre_s = grab(r"\[prefill\].*?:\s*([0-9.]+)\s*s")

    n_tok, dec_s, tps = 0, 0.0, 0.0
    m_dec = re.search(r"DECODE:\s*(\d+)\s*token\s*trong\s*([0-9.]+)\s*s\s*=\s*([0-9.]+)\s*token/s", log_text)
    if m_dec:
        n_tok = int(m_dec.group(1))
        dec_s = float(m_dec.group(2))
        tps = float(m_dec.group(3))

    return {
        "load_s": load_s,
        "mel_s": mel_s,
        "encode_s": enc_s,
        "prefill_s": pre_s,
        "decode_s": dec_s,
        "infer_s": mel_s + enc_s + pre_s + dec_s,
        "tokens": n_tok,
        "tok_per_s": tps,
    }


def resolve_input_wav(wav_arg, asc_dir):
    """Resolve explicit path, filename, or numeric index (e.g. '11' -> 11.wav)."""
    if os.path.isfile(wav_arg):
        return os.path.abspath(wav_arg)

    cand_dirs = [
        os.path.join(asc_dir, "LLM_Question"),
        os.path.join(asc_dir, "LLM_Questions"),
        os.getcwd(),
    ]
    for d in cand_dirs:
        if not os.path.isdir(d):
            continue
        direct = os.path.join(d, wav_arg)
        if os.path.isfile(direct):
            return os.path.abspath(direct)
        if wav_arg.isdigit():
            num = int(wav_arg)
            for wf in sorted(glob.glob(os.path.join(d, "*.wav"))):
                m = re.match(r"^(\d+)", os.path.basename(wf))
                if m and int(m.group(1)) == num:
                    return os.path.abspath(wf)
    raise FileNotFoundError(f"Could not find input WAV matching '{wav_arg}' in {cand_dirs}")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_kr260 = os.path.dirname(script_dir)
    default_asc = os.path.join(os.path.dirname(default_kr260), "Audio_Speech_Conversation")
    if not os.path.isdir(default_kr260):
        default_kr260 = os.path.expanduser("~/dduong/kr260")
    if not os.path.isdir(default_asc):
        default_asc = os.path.expanduser("~/dduong/Audio_Speech_Conversation")

    ap = argparse.ArgumentParser(
        description="End-to-End Speech-to-Speech Pipeline on Kria KR260 (WAV -> Qwen2-Audio INT8 -> TTS -> WAV)"
    )
    ap.add_argument("--wav", default="", help="Input WAV path, filename, or index (e.g. '11' or '11.wav')")
    ap.add_argument("--out", default="", help="Output answer WAV path (default: <out-dir>/<stem>_answer.wav)")
    ap.add_argument("--out-dir", default="s2s_out", help="Output directory for .txt/.log/.wav (default: s2s_out)")
    ap.add_argument("--kr260-dir", default=default_kr260, help="Path to kr260 directory")
    ap.add_argument("--asc-dir", default=default_asc, help="Path to Audio_Speech_Conversation directory")
    ap.add_argument("--backend", choices=["npu", "soft"], default="npu",
                    help="Inference backend: 'npu' (PS+PL FPGA, default) or 'soft' (100%% PS CPU)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for PS ops (default: 4)")
    ap.add_argument("--max-new", type=int, default=200, help="Max generated tokens (default: 200)")
    ap.add_argument("--tts", choices=["auto", "piper", "espeak", "none"], default="auto",
                    help="TTS engine: 'auto' (Piper then espeak fallback), 'piper', 'espeak', or 'none'")
    ap.add_argument("--piper-bin", default="", help="Explicit path to piper executable")
    ap.add_argument("--tts-model", default="", help="Explicit path to Piper .onnx voice model")
    ap.add_argument("--tts-only", default="",
                    help="Skip LLM inference and run TTS directly on this text string or .txt file")
    ap.add_argument("--play", action="store_true", help="Play output WAV via aplay if audio device exists")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Mode A: TTS-only quick verification
    if args.tts_only:
        src_text = args.tts_only
        if os.path.isfile(src_text):
            with open(src_text, "r", encoding="utf-8", errors="replace") as f:
                src_text = f.read().strip()
        out_wav = args.out or os.path.join(args.out_dir, "tts_test.wav")
        print(f"[TTS-ONLY] Synthesizing text ({len(src_text)} chars) -> {out_wav}")
        res = synthesize_wav(
            src_text, out_wav, engine=args.tts,
            kr260_dir=args.kr260_dir, piper_bin=args.piper_bin, tts_model=args.tts_model
        )
        wi = res["wav_info"]
        rtf = res["tts_s"] / wi["duration_s"] if wi["duration_s"] > 0 else 0.0
        print(
            f"[OK] TTS Engine={res['engine']} ({res['model']}) | "
            f"Time={res['tts_s']:.2f}s | Audio={wi['duration_s']:.2f}s (RTF={rtf:.2f}) | "
            f"{wi['sample_rate']} Hz {wi['bits']}-bit {wi['channels']}-ch | {wi['size_bytes']/1024:.1f} KB"
        )
        print(f"[OUT] WAV saved to: {os.path.abspath(out_wav)}")
        if args.play and shutil.which("aplay"):
            subprocess.run(["aplay", out_wav], check=False)
        return

    if not args.wav:
        ap.error("Please provide --wav <input.wav|index> (or --tts-only <text>).")

    in_wav = resolve_input_wav(args.wav, args.asc_dir)
    stem = os.path.splitext(os.path.basename(in_wav))[0]
    out_wav = args.out or os.path.join(args.out_dir, f"{stem}_answer.wav")
    out_txt = os.path.join(args.out_dir, f"{stem}_answer.txt")
    out_log = os.path.join(args.out_dir, f"{stem}_s2s.log")

    tools_dir = os.path.join(args.kr260_dir, "tools")
    pkg_dir = os.path.join(args.kr260_dir, "pkg_v1")
    bin_path = os.path.join(tools_dir, "llm_runtime")
    tmpl_path = os.path.join(tools_dir, "in_clip00", "ids.i32")

    if not os.path.isfile(bin_path):
        sys.exit(f"ERROR: llm_runtime binary not found at {bin_path}")

    print("=" * 78)
    print(" END-TO-END SPEECH-TO-SPEECH PIPELINE (KRIA KR260)")
    print("=" * 78)
    print(f" Input WAV : {in_wav}")
    print(f" Output WAV: {os.path.abspath(out_wav)}")
    print(f" Backend   : {args.backend.upper()} | Threads={args.threads} | MaxNew={args.max_new} | TTS={args.tts}")
    check_board_health(args.backend)

    # Stage 1: Qwen2-Audio INT8 Inference (PS + PL)
    print("\n[Stage 1/2] Running Qwen2-Audio INT8 Inference (Audio -> Text)...")
    env = os.environ.copy()
    if args.backend == "npu":
        env["NPU_PL_OK"] = "1"
    if args.threads >= 4 and "RT_NOPREFETCH" not in env:
        env["RT_NOPREFETCH"] = "1"

    cmd = [
        bin_path,
        "--pkg", pkg_dir,
        "--wav", in_wav,
        "--template", tmpl_path,
        "--backend", args.backend,
        "--threads", str(args.threads),
        "--max-new", str(args.max_new),
        "--text-out", out_txt,
    ]
    t_s1 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    wall_s1 = time.perf_counter() - t_s1

    with open(out_log, "w", encoding="utf-8") as fl:
        fl.write(proc.stdout)

    if proc.returncode != 0:
        print(proc.stdout)
        sys.exit(f"ERROR: llm_runtime failed with exit code {proc.returncode}. See {out_log}")

    answer_text = ""
    if os.path.isfile(out_txt):
        with open(out_txt, "r", encoding="utf-8", errors="replace") as ft:
            answer_text = ft.read().strip()

    stats = parse_llm_log(proc.stdout)
    print(f"[Stage 1 DONE] {stats['tokens']} tokens | {stats['tok_per_s']:.2f} tok/s | "
          f"Infer={stats['infer_s']:.2f}s (Load={stats['load_s']:.2f}s, Wall={wall_s1:.2f}s)")
    print(f"\nGenerated Answer Text:\n  \"{answer_text}\"\n")

    # Stage 2: Offline TTS Synthesis (Text -> WAV)
    # Note: llm_runtime has already exited and released all CMA + heap RAM!
    tts_res = None
    if args.tts != "none":
        print(f"[Stage 2/2] Running Offline TTS Synthesis (Text -> WAV, engine={args.tts})...")
        tts_res = synthesize_wav(
            answer_text, out_wav, engine=args.tts,
            kr260_dir=args.kr260_dir, piper_bin=args.piper_bin, tts_model=args.tts_model
        )
        wi = tts_res["wav_info"]
        rtf = tts_res["tts_s"] / wi["duration_s"] if wi["duration_s"] > 0 else 0.0
        print(
            f"[Stage 2 DONE] Engine={tts_res['engine']} ({tts_res['model']}) | "
            f"TTS Time={tts_res['tts_s']:.2f}s | Audio={wi['duration_s']:.2f}s (RTF={rtf:.2f})"
        )
        print(
            f"[VERIFIED] Output WAV: {os.path.abspath(out_wav)} "
            f"({wi['sample_rate']} Hz, {wi['bits']}-bit, {wi['channels']}-ch, {wi['size_bytes']/1024:.1f} KB)"
        )
    else:
        print("[Stage 2/2] Skipped (--tts none).")

    # Summary Table
    tts_s = tts_res["tts_s"] if tts_res else 0.0
    e2e_proc_s = stats["infer_s"] + tts_s
    print("\n" + "=" * 78)
    print(" SPEECH-TO-SPEECH END-TO-END SUMMARY")
    print("=" * 78)
    print(f"  Stage 1 - Audio Encode (Mel+Enc) : {stats['mel_s'] + stats['encode_s']:6.2f} s")
    print(f"  Stage 1 - LLM Prefill            : {stats['prefill_s']:6.2f} s")
    print(f"  Stage 1 - LLM Decode ({stats['tokens']:3d} tok)   : {stats['decode_s']:6.2f} s ({stats['tok_per_s']:.2f} tok/s)")
    print(f"  Stage 1 - Inference Subtotal     : {stats['infer_s']:6.2f} s")
    if tts_res:
        print(f"  Stage 2 - TTS Synthesis ({tts_res['engine']:<6s}) : {tts_s:6.2f} s (Audio {tts_res['wav_info']['duration_s']:.2f} s)")
    print("  ------------------------------------------------------------------------")
    print(f"  Total Speech-to-Speech Latency   : {e2e_proc_s:6.2f} s (excl. model load {stats['load_s']:.2f} s)")
    print(f"  Output Text File                 : {os.path.abspath(out_txt)}")
    if tts_res:
        print(f"  Output Audio File                : {os.path.abspath(out_wav)}")
    print("=" * 78)

    if args.play and tts_res:
        if shutil.which("aplay"):
            print(f"[PLAY] Playing {out_wav} via aplay...")
            subprocess.run(["aplay", out_wav], check=False)
        else:
            print("[WARN] --play requested, but 'aplay' is not installed (sudo apt install alsa-utils).")


if __name__ == "__main__":
    main()
