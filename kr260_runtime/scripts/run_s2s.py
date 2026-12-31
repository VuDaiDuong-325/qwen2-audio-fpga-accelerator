#!/usr/bin/env python3
"""
End-to-End Speech-to-Speech (WAV -> Qwen2-Audio INT8 on KR260 -> TTS -> WAV)
Supports:
  - Sentence-level Streaming S2S (--stream, default ON): overlaps PL LLM Decode
    with PS Piper TTS via `--stream-text` + `--poll-us 200` + persistent PiperSession,
    dramatically reducing Time-to-First-Audio (TTFA) and hiding TTS latency.
  - Persistent Daemon Mode (--serve / multi-WAV / --interactive): loads CMA weights
    and Piper ONNX model ONCE, eliminating ~2.5s + ~3.3s reload overhead per utterance.
  - Optional Prompt-Lookup Speculative Decoding (--spec-k 8) for 1.4x-2.0x faster decode.
All console outputs are strictly in English.
"""

import argparse
import glob
import json
import os
import queue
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


def concat_wavs(wav_paths, out_wav, pause_ms=120):
    """Concatenate one or more PCM WAV chunks with identical format into out_wav."""
    if not wav_paths:
        raise RuntimeError("No WAV chunks to concatenate.")
    out_dir = os.path.dirname(os.path.abspath(out_wav))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if len(wav_paths) == 1:
        shutil.copyfile(wav_paths[0], out_wav)
        return validate_wav(out_wav)

    params = None
    frames_list = []
    silence = b""
    for idx, p in enumerate(wav_paths):
        with wave.open(p, "rb") as wf:
            cur = (wf.getnchannels(), wf.getsampwidth(), wf.getframerate())
            if params is None:
                params = cur
                n_sil = int(cur[2] * pause_ms / 1000.0)
                silence = b"\x00" * (n_sil * cur[0] * cur[1])
            elif cur != params:
                raise RuntimeError(f"WAV format mismatch in chunk {p}: {cur} != {params}")
            if idx > 0 and silence:
                frames_list.append(silence)
            frames_list.append(wf.readframes(wf.getnframes()))

    with wave.open(out_wav, "wb") as out_f:
        out_f.setnchannels(params[0])
        out_f.setsampwidth(params[1])
        out_f.setframerate(params[2])
        out_f.writeframes(b"".join(frames_list))
    return validate_wav(out_wav)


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
    Loads the ONNX model ONCE (`init_s`), eliminating cold-start overhead on every utterance
    and enabling sentence-level streaming synthesis concurrent with PL LLM decoding.
    """

    def __init__(self, kr260_dir="", piper_bin="", tts_model="", warmup_timeout_s=90.0,
                 threads=2, cpu_affinity=None):
        self.piper_bin, self.model_path = find_piper(kr260_dir, piper_bin, tts_model)
        if not (self.piper_bin and os.path.isfile(self.piper_bin)):
            raise RuntimeError(f"Piper binary not found: {self.piper_bin or '(auto)'}")
        if not (self.model_path and os.path.isfile(self.model_path)):
            raise RuntimeError(f"Piper ONNX model not found: {self.model_path or '(auto)'}")

        self.model_name = os.path.basename(self.model_path)
        self.threads = max(0, int(threads))
        self.cpu_affinity = cpu_affinity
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
        if self.threads > 0:
            env["OMP_WAIT_POLICY"] = "PASSIVE"
            env["GOMP_SPINCOUNT"] = "0"
            env["OMP_NUM_THREADS"] = str(self.threads)
            env["ORT_NUM_THREADS"] = str(self.threads)

        cmd = [self.piper_bin, "--model", self.model_path, "--json-input"]
        if self.cpu_affinity and shutil.which("taskset"):
            cmd = ["taskset", "-c", str(self.cpu_affinity)] + cmd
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


class LlmSession:
    """
    Persistent `llm_runtime --serve` daemon process.
    Keeps all ~498 MB LLM weights pinned in CMA across utterances (0s reload per turn).
    """

    def __init__(self, bin_path, pkg_dir, tmpl_path, backend="npu", threads=4,
                 max_new=200, spec_k=0, max_m=256, poll_us=0, stream_text=True,
                 cpu_affinity=None, verbose=False):
        env = os.environ.copy()
        if backend == "npu":
            env["NPU_PL_OK"] = "1"
        if threads >= 4 and "RT_NOPREFETCH" not in env:
            env["RT_NOPREFETCH"] = "1"

        cmd = [
            bin_path,
            "--pkg", pkg_dir,
            "--template", tmpl_path,
            "--backend", backend,
            "--threads", str(threads),
            "--max-new", str(max_new),
            "--max-m", str(max_m),
            "--serve",
        ]
        if stream_text:
            cmd.append("--stream-text")
        if spec_k > 0:
            cmd += ["--spec-k", str(spec_k)]
        if poll_us > 0:
            cmd += ["--poll-us", str(poll_us)]
        if verbose:
            cmd.append("--verbose")
        if cpu_affinity and shutil.which("taskset"):
            cmd = ["taskset", "-c", str(cpu_affinity)] + cmd

        is_root = hasattr(os, "geteuid") and os.geteuid() == 0
        if backend == "npu" and not is_root:
            sudo_env = ["sudo", "env", "NPU_PL_OK=1"]
            if "RT_NOPREFETCH" in env:
                sudo_env.append(f"RT_NOPREFETCH={env['RT_NOPREFETCH']}")
            cmd = sudo_env + cmd

        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        self.init_lines = []
        self.hw_info = ""
        ready = False
        for line in self.proc.stdout:
            self.init_lines.append(line)
            if "[npu] hw_version" in line:
                self.hw_info = line.strip()
            if line.strip() == "READY":
                ready = True
                break
        self.init_s = time.perf_counter() - t0
        if not ready:
            rc = self.proc.poll()
            tail = "".join(self.init_lines[-20:])
            self.close()
            raise RuntimeError(f"llm_runtime --serve failed to start (exit={rc}):\n{tail}")

    @staticmethod
    def _explain_exit_code(rc):
        if rc is None:
            return "unknown (process still running or pipe closed)"
        if rc == -9:
            return "-9 (SIGKILL — likely Linux OOM killer; run 'sync && echo 3 | sudo tee /proc/sys/vm/drop_caches')"
        if rc == -11:
            return "-11 (SIGSEGV — segmentation fault)"
        if rc == -7:
            return "-7 (SIGBUS — bus/MMIO alignment error)"
        if rc == -6:
            return "-6 (SIGABRT — aborted)"
        return str(rc)

    def run_wav(self, wav_path, out_txt, on_sentence=None, on_line=None):
        """Send one WAV utterance to persistent daemon; stream sentences via callback."""
        if self.proc is None or self.proc.poll() is not None:
            rc = None if self.proc is None else self.proc.poll()
            raise RuntimeError(f"llm_runtime --serve process is not running (exit={self._explain_exit_code(rc)}).")
        req = f"{os.path.abspath(wav_path)}\t{os.path.abspath(out_txt)}\n"
        try:
            self.proc.stdin.write(req)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            rc = self.proc.poll()
            raise RuntimeError(
                f"llm_runtime --serve stdin broken before '{os.path.basename(wav_path)}' "
                f"(exit={self._explain_exit_code(rc)}): {exc}"
            ) from exc
        lines = []
        saw_done = False
        for line in self.proc.stdout:
            if line.strip() == "DONE_UTTERANCE":
                saw_done = True
                break
            lines.append(line)
            if on_line is not None:
                on_line(line)
            if on_sentence is not None and line.startswith("STREAM_SENTENCE:"):
                sent = line[len("STREAM_SENTENCE:"):].strip()
                if sent:
                    on_sentence(sent)
            elif any(k in line for k in (
                "[npu] cap", "[npu] het CMA", "[npu] ERR", "[npu] BUSY",
                "[npu] TIMEOUT", "[npu] HW_VERSION", "that bai", "DUNG LAI",
            )):
                print(f"  {line.strip()}", flush=True)
        if not saw_done:
            rc = self.proc.poll()
            if rc is None:
                try:
                    rc = self.proc.wait(timeout=2)
                except Exception:
                    rc = self.proc.poll()
            tail = "".join(lines[-25:]).strip() or "(no output before exit)"
            raise RuntimeError(
                f"llm_runtime --serve exited unexpectedly during '{os.path.basename(wav_path)}' "
                f"without DONE_UTTERANCE (exit={self._explain_exit_code(rc)}).\n"
                f"--- llm_runtime last output ---\n{tail}\n-------------------------------"
            )
        return "".join(lines)

    def close(self):
        if self.proc is not None:
            try:
                if self.proc.stdin and not self.proc.stdin.closed:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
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


def synthesize_wav(text, out_wav, engine="auto", kr260_dir="", piper_bin="", tts_model=""):
    """One-shot TTS synthesis fallback (Piper or espeak-ng/espeak)."""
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
                    meminfo[parts[0].rstrip(":")] = int(parts[1])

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
    """Parse exact phase timings and token count from llm_runtime stdout/stderr log."""
    load_s = 0.0
    for pat in (
        r"\[pkg\].*doc manifest\s+([0-9.]+)\s*s",
        r"\[pkg\] encoder:.*nap manifest\s+([0-9.]+)\s*s",
        r"\[npu\] prepare\s+([0-9.]+)\s*s",
    ):
        m = re.search(pat, log_text)
        if m:
            load_s += float(m.group(1))

    mel_s, enc_s = 0.0, 0.0
    m_enc = re.search(r"\[encoder\] mel .*log-mel\s+([0-9.]+)\s*s\s*\|\s*encoder\s+([0-9.]+)\s*s", log_text)
    if m_enc:
        mel_s = float(m_enc.group(1))
        enc_s = float(m_enc.group(2))

    pre_s = 0.0
    m_pre = re.search(r"\[prefill\]\s+\d+\s+hang:\s+([0-9.]+)\s*s", log_text)
    if m_pre:
        pre_s = float(m_pre.group(1))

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


def resolve_input_wavs(wav_arg, asc_dir):
    """Resolve one or multiple WAV inputs (path, filename, index, '11,13', or '15-20')."""
    if os.path.isfile(wav_arg):
        return [os.path.abspath(wav_arg)]

    cand_dirs = [
        os.path.join(asc_dir, "LLM_Question"),
        os.path.join(asc_dir, "LLM_Questions"),
        os.getcwd(),
    ]
    all_wavs = []
    for d in cand_dirs:
        if os.path.isdir(d):
            found = sorted(glob.glob(os.path.join(d, "*.wav")))
            if found:
                all_wavs = found
                break

    wanted = []
    for part in wav_arg.split(","):
        part = part.strip()
        if not part:
            continue
        if os.path.isfile(part):
            wanted.append(os.path.abspath(part))
            continue
        m_rng = re.match(r"^(\d+)-(\d+)$", part)
        if m_rng:
            lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
            for wf in all_wavs:
                m = re.match(r"^(\d+)", os.path.basename(wf))
                if m and lo <= int(m.group(1)) <= hi:
                    wanted.append(os.path.abspath(wf))
            continue
        if part.isdigit():
            num = int(part)
            for wf in all_wavs:
                m = re.match(r"^(\d+)", os.path.basename(wf))
                if m and int(m.group(1)) == num:
                    wanted.append(os.path.abspath(wf))
                    break
            continue
        matched = False
        for d in cand_dirs:
            p = os.path.join(d, part)
            if os.path.isfile(p):
                wanted.append(os.path.abspath(p))
                matched = True
                break
        if not matched:
            for wf in all_wavs:
                if part.lower() in os.path.basename(wf).lower():
                    wanted.append(os.path.abspath(wf))
                    break

    if not wanted:
        raise FileNotFoundError(f"Could not find input WAV matching '{wav_arg}' in {cand_dirs}")
    return wanted


def run_one_utterance(in_wav, out_wav, out_txt, out_log, args, bin_path, pkg_dir, tmpl_path,
                      llm_sess=None, piper_sess=None, llm_threads=None, llm_affinity=None):
    """Run one S2S utterance (streaming sentence-overlap or sequential)."""
    use_stream = args.stream and (args.tts != "none") and (piper_sess is not None)
    eff_threads = args.threads if llm_threads is None else llm_threads
    t_start = time.perf_counter()

    if use_stream:
        sent_q = queue.Queue()
        chunk_wavs = []
        tts_err = []
        tts_busy_s = [0.0]
        ttfa_s = [None]
        tmp_dir = tempfile.mkdtemp(prefix="s2s_chunks_")
        has_aplay = args.play and (shutil.which("aplay") is not None)

        def tts_worker():
            idx = 0
            while True:
                item = sent_q.get()
                if item is None:
                    sent_q.task_done()
                    break
                cwav = os.path.join(tmp_dir, f"chunk_{idx:03d}.wav")
                try:
                    r = piper_sess.synthesize(item, cwav)
                    tts_busy_s[0] += r["tts_s"]
                    chunk_wavs.append(cwav)
                    if ttfa_s[0] is None:
                        ttfa_s[0] = time.perf_counter() - t_start
                        print(f"  [STREAM] First audio chunk ready (TTFA = {ttfa_s[0]:.2f}s): \"{item}\"")
                    if has_aplay:
                        subprocess.run(["aplay", "-q", cwav], check=False)
                except Exception as exc:
                    tts_err.append(exc)
                finally:
                    idx += 1
                    sent_q.task_done()

        worker = threading.Thread(target=tts_worker, daemon=True)
        worker.start()

        def on_sent(s):
            sent_q.put(s)

        try:
            if llm_sess is not None:
                log_text = llm_sess.run_wav(in_wav, out_txt, on_sentence=on_sent)
            else:
                env = os.environ.copy()
                if args.backend == "npu":
                    env["NPU_PL_OK"] = "1"
                if eff_threads >= 4 and "RT_NOPREFETCH" not in env:
                    env["RT_NOPREFETCH"] = "1"
                cmd = [
                    bin_path, "--pkg", pkg_dir, "--wav", in_wav, "--template", tmpl_path,
                    "--backend", args.backend, "--threads", str(eff_threads),
                    "--max-new", str(args.max_new), "--max-m", str(args.max_m),
                    "--poll-us", str(args.poll_us), "--stream-text", "--text-out", out_txt,
                ]
                if args.spec_k > 0:
                    cmd += ["--spec-k", str(args.spec_k)]
                if llm_affinity and shutil.which("taskset"):
                    cmd = ["taskset", "-c", str(llm_affinity)] + cmd
                is_root = hasattr(os, "geteuid") and os.geteuid() == 0
                if args.backend == "npu" and not is_root:
                    sudo_env = ["sudo", "env", "NPU_PL_OK=1"]
                    if "RT_NOPREFETCH" in env:
                        sudo_env.append(f"RT_NOPREFETCH={env['RT_NOPREFETCH']}")
                    cmd = sudo_env + cmd
                proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8", errors="replace", bufsize=1)
                lines = []
                for line in proc.stdout:
                    lines.append(line)
                    if line.startswith("STREAM_SENTENCE:"):
                        s = line[len("STREAM_SENTENCE:"):].strip()
                        if s:
                            on_sent(s)
                    elif "[npu] cap" in line or "[npu] het CMA" in line or "[npu] ERR" in line:
                        print(f"  {line.strip()}", flush=True)
                rc = proc.wait()
                log_text = "".join(lines)
                if rc != 0:
                    with open(out_log, "w", encoding="utf-8") as fl:
                        fl.write(log_text)
                    raise RuntimeError(f"llm_runtime failed (rc={rc}). See {out_log}")
        finally:
            sent_q.put(None)
            worker.join()

        with open(out_log, "w", encoding="utf-8") as fl:
            fl.write(log_text)

        if tts_err:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise RuntimeError(f"Streaming TTS failed: {tts_err[0]}")

        answer_text = ""
        if os.path.isfile(out_txt):
            with open(out_txt, "r", encoding="utf-8", errors="replace") as ft:
                answer_text = ft.read().strip()

        if chunk_wavs:
            wi = concat_wavs(chunk_wavs, out_wav)
        elif answer_text:
            r = piper_sess.synthesize(answer_text, out_wav)
            tts_busy_s[0] += r["tts_s"]
            wi = r["wav_info"]
            ttfa_s[0] = time.perf_counter() - t_start
        else:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise RuntimeError("Empty generated text; no audio synthesized.")

        shutil.rmtree(tmp_dir, ignore_errors=True)
        total_wall_s = time.perf_counter() - t_start
        stats = parse_llm_log(log_text)
        tts_res = {
            "engine": "piper-stream",
            "model": piper_sess.model_name,
            "tts_s": tts_busy_s[0],
            "ttfa_s": ttfa_s[0] if ttfa_s[0] is not None else total_wall_s,
            "total_wall_s": total_wall_s,
            "chunks": len(chunk_wavs),
            "wav_info": wi,
        }
        return answer_text, stats, tts_res

    # Sequential (non-streaming or --tts none / espeak)
    if llm_sess is not None:
        log_text = llm_sess.run_wav(in_wav, out_txt)
    else:
        env = os.environ.copy()
        if args.backend == "npu":
            env["NPU_PL_OK"] = "1"
        if args.threads >= 4 and "RT_NOPREFETCH" not in env:
            env["RT_NOPREFETCH"] = "1"
        cmd = [
            bin_path, "--pkg", pkg_dir, "--wav", in_wav, "--template", tmpl_path,
            "--backend", args.backend, "--threads", str(args.threads),
            "--max-new", str(args.max_new), "--max-m", str(args.max_m),
            "--text-out", out_txt,
        ]
        if args.spec_k > 0:
            cmd += ["--spec-k", str(args.spec_k)]
        is_root = hasattr(os, "geteuid") and os.geteuid() == 0
        if args.backend == "npu" and not is_root:
            sudo_env = ["sudo", "env", "NPU_PL_OK=1"]
            if "RT_NOPREFETCH" in env:
                sudo_env.append(f"RT_NOPREFETCH={env['RT_NOPREFETCH']}")
            cmd = sudo_env + cmd
        proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        log_text = proc.stdout
        with open(out_log, "w", encoding="utf-8") as fl:
            fl.write(log_text)
        if proc.returncode != 0:
            raise RuntimeError(f"llm_runtime failed (rc={proc.returncode}). See {out_log}")

    with open(out_log, "w", encoding="utf-8") as fl:
        fl.write(log_text)

    answer_text = ""
    if os.path.isfile(out_txt):
        with open(out_txt, "r", encoding="utf-8", errors="replace") as ft:
            answer_text = ft.read().strip()

    stats = parse_llm_log(log_text)
    tts_res = None
    if args.tts != "none":
        if piper_sess is not None:
            tts_res = piper_sess.synthesize(answer_text, out_wav)
        else:
            tts_res = synthesize_wav(
                answer_text, out_wav, engine=args.tts,
                kr260_dir=args.kr260_dir, piper_bin=args.piper_bin, tts_model=args.tts_model
            )
        tts_res["total_wall_s"] = time.perf_counter() - t_start
        tts_res["ttfa_s"] = tts_res["total_wall_s"]
        if args.play and shutil.which("aplay"):
            subprocess.run(["aplay", "-q", out_wav], check=False)
    return answer_text, stats, tts_res


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_kr260 = os.path.dirname(script_dir)
    default_asc = os.path.join(os.path.dirname(default_kr260), "Audio_Speech_Conversation")
    if not os.path.isdir(default_kr260):
        default_kr260 = os.path.expanduser("~/dduong/kr260")
    if not os.path.isdir(default_asc):
        default_asc = os.path.expanduser("~/dduong/Audio_Speech_Conversation")

    ap = argparse.ArgumentParser(
        description="End-to-End Streaming Speech-to-Speech Pipeline on Kria KR260 (WAV -> Qwen2-Audio INT8 -> TTS -> WAV)"
    )
    ap.add_argument("--wav", default="", help="Input WAV(s): path, index, '11,13', or '15-20'")
    ap.add_argument("--out", default="", help="Output answer WAV path (single WAV mode)")
    ap.add_argument("--out-dir", default="s2s_out", help="Output directory for .txt/.log/.wav (default: s2s_out)")
    ap.add_argument("--kr260-dir", default=default_kr260, help="Path to kr260 directory")
    ap.add_argument("--asc-dir", default=default_asc, help="Path to Audio_Speech_Conversation directory")
    ap.add_argument("--backend", choices=["npu", "soft"], default="npu", help="Inference backend (default: npu)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for PS ops (default: 4)")
    ap.add_argument("--tts-threads", type=int, default=2, help="CPU threads for concurrent Piper TTS (default: 2)")
    ap.add_argument("--max-new", type=int, default=200, help="Max generated tokens (default: 200)")
    ap.add_argument("--max-m", type=int, default=256, help="Max M rows per PL tile call (default: 256)")
    ap.add_argument("--spec-k", type=int, default=0, help="Prompt-Lookup Speculative Decoding k (0=off, 4..12)")
    ap.add_argument("--poll-us", type=int, default=0, help="PL wait sleep us (default: 0 = zero-overhead yield, 3 ARM cores remain free for Piper)")
    ap.add_argument("--stream", dest="stream", action="store_true", default=True,
                    help="Enable sentence-level streaming S2S overlap (default: ON)")
    ap.add_argument("--no-stream", dest="stream", action="store_false",
                    help="Disable streaming overlap (run Stage 1 then Stage 2 sequentially)")
    ap.add_argument("--pin-cores", dest="pin_cores", action="store_true", default=True,
                    help="Isolate CPU cores in streaming mode via taskset (LLM:0,1 | TTS:2,3) to prevent contention (default: ON)")
    ap.add_argument("--no-pin-cores", dest="pin_cores", action="store_false",
                    help="Disable CPU core affinity pinning")
    ap.add_argument("--serve", action="store_true",
                    help="Keep llm_runtime pinned in CMA across utterances (auto-enabled for multi-WAV / --interactive)")
    ap.add_argument("--interactive", action="store_true",
                    help="Interactive loop: enter WAV index/path repeatedly with 0s model reload")
    ap.add_argument("--tts", choices=["auto", "piper", "espeak", "none"], default="auto",
                    help="TTS engine (default: auto)")
    ap.add_argument("--piper-bin", default="", help="Explicit path to piper executable")
    ap.add_argument("--tts-model", default="", help="Explicit path to Piper .onnx voice model")
    ap.add_argument("--tts-only", default="", help="Skip LLM inference and run TTS on text/file")
    ap.add_argument("--play", action="store_true", help="Play output WAV via aplay")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.tts_only:
        src_text = args.tts_only
        if os.path.isfile(src_text):
            with open(src_text, "r", encoding="utf-8", errors="replace") as f:
                src_text = f.read().strip()
        out_wav = args.out or os.path.join(args.out_dir, "tts_test.wav")
        res = synthesize_wav(
            src_text, out_wav, engine=args.tts,
            kr260_dir=args.kr260_dir, piper_bin=args.piper_bin, tts_model=args.tts_model
        )
        wi = res["wav_info"]
        rtf = res["tts_s"] / wi["duration_s"] if wi["duration_s"] > 0 else 0.0
        print(
            f"[OK] TTS={res['engine']} ({res['model']}) | Time={res['tts_s']:.2f}s | "
            f"Audio={wi['duration_s']:.2f}s (RTF={rtf:.2f}) | {os.path.abspath(out_wav)}"
        )
        if args.play and shutil.which("aplay"):
            subprocess.run(["aplay", out_wav], check=False)
        return

    if not args.wav and not args.interactive:
        ap.error("Provide --wav <input.wav|index|range>, --interactive, or --tts-only <text>.")

    tools_dir = os.path.join(args.kr260_dir, "tools")
    pkg_dir = os.path.join(args.kr260_dir, "pkg_v1")
    bin_path = os.path.join(tools_dir, "llm_runtime")
    tmpl_path = os.path.join(tools_dir, "in_clip00", "ids.i32")
    if not os.path.isfile(bin_path):
        sys.exit(f"ERROR: llm_runtime binary not found at {bin_path}")

    wav_list = resolve_input_wavs(args.wav, args.asc_dir) if args.wav else []
    use_serve = args.serve or args.interactive or (len(wav_list) > 1)

    # Isolate 4-core ARM Cortex-A53 in streaming mode: cores 0,1 for LLM (2T), cores 2,3 for Piper (2T)
    ncpu = os.cpu_count() or 1
    do_pin = args.stream and (args.tts != "none") and args.pin_cores and (ncpu >= 4) and bool(shutil.which("taskset"))
    if do_pin:
        llm_affinity, tts_affinity = "0,1", "2,3"
        llm_threads = min(args.threads, 2)
        tts_threads = min(max(1, args.tts_threads), 2)
    else:
        llm_affinity, tts_affinity = None, None
        llm_threads = args.threads
        tts_threads = 0 if not args.stream else max(1, args.tts_threads)

    print("=" * 78)
    print(" END-TO-END SPEECH-TO-SPEECH PIPELINE (KRIA KR260)")
    print("=" * 78)
    pin_str = f"ON (LLM:{llm_affinity}/{llm_threads}T | TTS:{tts_affinity}/{tts_threads}T)" if do_pin else "OFF"
    print(
        f" Backend={args.backend.upper()} | Threads={llm_threads} | MaxM={args.max_m} | "
        f"SpecK={args.spec_k} | Stream={'ON' if args.stream else 'OFF'} | Serve={'ON' if use_serve else 'OFF'} | PinCores={pin_str}"
    )
    check_board_health(args.backend)

    piper_sess = None
    if args.tts in ("auto", "piper"):
        p_bin, p_model = find_piper(args.kr260_dir, args.piper_bin, args.tts_model)
        if p_bin and p_model and os.path.isfile(p_model):
            try:
                piper_sess = PiperSession(
                    kr260_dir=args.kr260_dir, piper_bin=args.piper_bin,
                    tts_model=args.tts_model, threads=tts_threads, cpu_affinity=tts_affinity,
                )
                print(f"[INIT] PiperSession ready ({piper_sess.model_name}) in {piper_sess.init_s:.2f}s")
            except Exception as exc:
                print(f"[WARN] Persistent Piper unavailable ({exc}); falling back to one-shot TTS.")

    llm_sess = None
    if use_serve:
        llm_sess = LlmSession(
            bin_path, pkg_dir, tmpl_path, backend=args.backend, threads=llm_threads,
            max_new=args.max_new, spec_k=args.spec_k, max_m=args.max_m,
            poll_us=(args.poll_us if args.stream else 0), stream_text=args.stream,
            cpu_affinity=llm_affinity,
        )
        print(f"[INIT] LlmSession (--serve) pinned CMA weights ONCE in {llm_sess.init_s:.2f}s")

    def print_summary(in_wav, out_txt, out_wav, answer_text, stats, tts_res):
        print(f"\nAnswer ({os.path.basename(in_wav)}):\n  \"{answer_text}\"\n")
        print("=" * 78)
        print(f"  Audio Encode (Mel + Enc) : {stats['mel_s'] + stats['encode_s']:6.2f} s "
              f"(Mel {stats['mel_s']:.2f}s + Enc {stats['encode_s']:.2f}s)")
        print(f"  LLM Prefill              : {stats['prefill_s']:6.2f} s")
        print(f"  LLM Decode ({stats['tokens']:3d} tok)     : {stats['decode_s']:6.2f} s ({stats['tok_per_s']:.2f} tok/s)")
        print(f"  Stage 1 Subtotal         : {stats['infer_s']:6.2f} s (Load {stats['load_s']:.2f}s)")
        if tts_res:
            wi = tts_res["wav_info"]
            rtf = tts_res["tts_s"] / wi["duration_s"] if wi["duration_s"] > 0 else 0.0
            ttfa_infer = max(0.0, tts_res["ttfa_s"] - stats["load_s"])
            wall_infer = max(0.0, tts_res["total_wall_s"] - stats["load_s"])
            print(f"  Stage 2 TTS ({tts_res['engine']:<12s}): {tts_res['tts_s']:6.2f} s "
                  f"(Audio {wi['duration_s']:.2f}s | RTF {rtf:.2f})")
            print(f"  Time-to-First-Audio(TTFA): {ttfa_infer:6.2f} s (wall incl. load: {tts_res['ttfa_s']:.2f}s)")
            print(f"  Total S2S Latency        : {wall_infer:6.2f} s (wall incl. load: {tts_res['total_wall_s']:.2f}s)")
            print(f"  Output WAV               : {os.path.abspath(out_wav)}")
        print(f"  Output TXT               : {os.path.abspath(out_txt)}")
        print("=" * 78)

    try:
        for i, in_wav in enumerate(wav_list):
            stem = os.path.splitext(os.path.basename(in_wav))[0]
            out_wav = args.out if (args.out and len(wav_list) == 1) else os.path.join(args.out_dir, f"{stem}_answer.wav")
            out_txt = os.path.join(args.out_dir, f"{stem}_answer.txt")
            out_log = os.path.join(args.out_dir, f"{stem}_s2s.log")
            print(f"\n[{i+1}/{len(wav_list)}] Processing: {in_wav}")
            ans, st, tr = run_one_utterance(
                in_wav, out_wav, out_txt, out_log, args, bin_path, pkg_dir, tmpl_path,
                llm_sess=llm_sess, piper_sess=piper_sess,
                llm_threads=llm_threads, llm_affinity=llm_affinity,
            )
            print_summary(in_wav, out_txt, out_wav, ans, st, tr)

        if args.interactive:
            print("\n[INTERACTIVE] Enter WAV index/path (or 'q' to quit):")
            while True:
                try:
                    raw = input("s2s> ").strip()
                except EOFError:
                    break
                if not raw or raw.lower() in ("q", "quit", "exit"):
                    break
                try:
                    wfs = resolve_input_wavs(raw, args.asc_dir)
                except FileNotFoundError as exc:
                    print(f"[ERR] {exc}")
                    continue
                for in_wav in wfs:
                    stem = os.path.splitext(os.path.basename(in_wav))[0]
                    out_wav = os.path.join(args.out_dir, f"{stem}_answer.wav")
                    out_txt = os.path.join(args.out_dir, f"{stem}_answer.txt")
                    out_log = os.path.join(args.out_dir, f"{stem}_s2s.log")
                    ans, st, tr = run_one_utterance(
                        in_wav, out_wav, out_txt, out_log, args, bin_path, pkg_dir, tmpl_path,
                        llm_sess=llm_sess, piper_sess=piper_sess,
                        llm_threads=llm_threads, llm_affinity=llm_affinity,
                    )
                    print_summary(in_wav, out_txt, out_wav, ans, st, tr)
    finally:
        if llm_sess is not None:
            llm_sess.close()
        if piper_sess is not None:
            piper_sess.close()


if __name__ == "__main__":
    main()
