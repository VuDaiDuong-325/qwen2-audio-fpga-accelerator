#!/usr/bin/env python3
"""
Benchmark & Quality Comparison: Mode 1 (100% PS) vs Mode 2 (PS + PL GEMM)
on Xilinx Kria KR260 for Qwen2-Audio Dialogue (20 WAVs).
All console outputs are strictly in English.
"""

import argparse
import difflib
import gc
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time

QUESTIONS = [
    "If you had to live in a video game universe for a year, which one would you choose?",
    "Would you rather be able to speak every language fluently or play every musical instrument perfectly?",
    "If animals could talk, which species do you think would be the rudest?",
    "If you found a suitcase with $1 million inside but no ID, would you keep it or turn it in?",
    "If you were a ghost, who would you haunt and how?",
    "Would you rather travel 100 years into the past or 100 years into the future?",
    "If you could only eat one cuisine (Italian, Japanese, Mexican, etc.) for the rest of your life, what would it be?",
    "If you were forced to participate in the Olympics, which sport would you have the best chance of not embarrassing yourself in?",
    "If you could cure one disease or solve one world problem, which would you pick?",
    "If you had to delete all apps from your phone except for three, which ones would you keep?",
    "What is the capital city of Vietnam?",
    "Vietnam is consistently one of the world's top two exporters of which caffeinated commodity?",
    "What is the ancient name of Hanoi, which translates to Ascending Dragon?",
    "In Vietnamese culture, what are the specific flowers used to decorate homes during the Tet holiday (Lunar New Year) in the North versus the South?",
    "What makes you different from other assistant models?",
    "Can you share a brief summary of your existence?",
    "Can you give me an introduction of yourself?",
    "Tell me about the movie Star Wars.",
    "Suggest ways to reduce daily water use by households.",
    "Classify the following movie genres: comedy, action, drama.",
]

QUESTION_BY_FILE = {
    "01.wav": QUESTIONS[0],
    "02.wav": QUESTIONS[1],
    "03.wav": QUESTIONS[2],
    "04.wav": QUESTIONS[3],
    "05.wav": QUESTIONS[4],
    "06.wav": QUESTIONS[5],
    "07.wav": QUESTIONS[6],
    "08.wav": QUESTIONS[7],
    "09.wav": QUESTIONS[8],
    "10.wav": QUESTIONS[9],
    "11.wav": QUESTIONS[10],
    "12.wav": QUESTIONS[11],
    "13.wav": QUESTIONS[12],
    "14.wav": QUESTIONS[13],
    "15_voiceassistant.wav": QUESTIONS[14],
    "15.wav": QUESTIONS[14],
    "16_voiceassistant.wav": QUESTIONS[15],
    "16.wav": QUESTIONS[15],
    "17_voiceassistant.wav": QUESTIONS[16],
    "17.wav": QUESTIONS[16],
    "18_alpacaaudio.wav": QUESTIONS[17],
    "18.wav": QUESTIONS[17],
    "19_alpacaaudio.wav": QUESTIONS[18],
    "19.wav": QUESTIONS[18],
    "20_alpacaaudio.wav": QUESTIONS[19],
    "20.wav": QUESTIONS[19],
}


def get_question_for_wav(wav_name, idx):
    if wav_name in QUESTION_BY_FILE:
        return QUESTION_BY_FILE[wav_name]
    m = re.match(r"^(\d+)", wav_name)
    if m:
        num = int(m.group(1))
        if 1 <= num <= len(QUESTIONS):
            return QUESTIONS[num - 1]
    return QUESTIONS[idx] if idx < len(QUESTIONS) else "N/A"

DEFAULT_INSTRUCTION = (
    "You are a virtual assistant, answering questions and providing information "
    "in a clear and polite manner."
)


def normalize_words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def word_error_rate(ref_text, hyp_text):
    r = normalize_words(ref_text)
    h = normalize_words(hyp_text)
    if not r:
        return 0.0 if not h else 100.0
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    return 100.0 * d[len(r)][len(h)] / len(r)


def similarity_metrics(ref_text, hyp_text):
    char_sim = 100.0 * difflib.SequenceMatcher(None, ref_text.lower(), hyp_text.lower()).ratio()
    rw = normalize_words(ref_text)
    hw = normalize_words(hyp_text)
    word_sim = 100.0 * difflib.SequenceMatcher(None, rw, hw).ratio() if (rw or hw) else 100.0
    wer = word_error_rate(ref_text, hyp_text)
    return word_sim, char_sim, wer


def parse_llm_runtime_log(log_text, backend="npu"):
    res = {
        "load_s": 0.0,
        "logmel_s": 0.0,
        "encode_s": 0.0,
        "prefill_s": 0.0,
        "decode_s": 0.0,
        "xfer_s": 0.0,
        "hw_compute_s": 0.0,
        "ps_compute_s": 0.0,
        "proc_s": 0.0,
        "total_s": 0.0,
        "tokens": 0,
        "tok_per_s": 0.0,
        "ms_per_tok": 0.0,
        "spec_accepted": 0,
        "spec_drafted": 0,
        "text": "",
    }
    m = re.search(r"\[pkg\].*doc manifest\s+([0-9.]+)\s+s", log_text)
    if m:
        res["load_s"] += float(m.group(1))
    m = re.search(r"\[pkg\] encoder:.*nap manifest\s+([0-9.]+)\s+s", log_text)
    if m:
        res["load_s"] += float(m.group(1))
    m = re.search(r"\[npu\] prepare\s+([0-9.]+)\s+s", log_text)
    if m:
        res["load_s"] += float(m.group(1))

    m = re.search(r"\[encoder\] mel .*log-mel\s+([0-9.]+)\s+s\s*\|\s*encoder\s+([0-9.]+)\s+s", log_text)
    if m:
        res["logmel_s"] = float(m.group(1))
        res["encode_s"] = float(m.group(2))

    enc_dyn = 0.0
    enc_hw = 0.0
    enc_copy = 0.0
    m = re.search(
        r"\[encoder\] GEMM .*PL\s+([0-9.]+)\s+\(nap dong\s+([0-9.]+),\s*PL chay thuc\s+([0-9.]+),\s*chep A/C\s+([0-9.]+)\)",
        log_text,
    )
    if m:
        enc_dyn = float(m.group(2))
        enc_hw = float(m.group(3))
        enc_copy = float(m.group(4))

    m = re.search(r"\[prefill\]\s+\d+\s+hang:\s+([0-9.]+)\s+s", log_text)
    if m:
        res["prefill_s"] = float(m.group(1))

    m = re.search(r"DECODE:\s+(\d+)\s+token trong\s+([0-9.]+)\s+s\s*=\s*([0-9.]+)\s+token/s", log_text)
    if m:
        res["tokens"] = int(m.group(1))
        res["decode_s"] = float(m.group(2))
        res["tok_per_s"] = float(m.group(3))
        if res["tokens"] > 0:
            res["ms_per_tok"] = 1000.0 * res["decode_s"] / res["tokens"]

    m_sp = re.search(r"SPEC:\s+k=\d+\s+\|\s+accepted\s+(\d+)/(\d+)", log_text)
    if m_sp:
        res["spec_accepted"] = int(m_sp.group(1))
        res["spec_drafted"] = int(m_sp.group(2))

    dec_pl_wall_ms = 0.0
    dec_pl_hw_ms = 0.0
    m = re.search(r"PL wall\s+([0-9.]+)\s+ms/token\s*\(phan cung\s+([0-9.]+)\s+ms/token", log_text)
    if m:
        dec_pl_wall_ms = float(m.group(1))
        dec_pl_hw_ms = float(m.group(2))

    res["total_s"] = res["logmel_s"] + res["encode_s"] + res["prefill_s"] + res["decode_s"]
    if backend == "npu":
        dec_xfer_s = max(0.0, (dec_pl_wall_ms - dec_pl_hw_ms) * res["tokens"] / 1000.0)
        dec_hw_s = dec_pl_hw_ms * res["tokens"] / 1000.0
        res["xfer_s"] = enc_dyn + enc_copy + dec_xfer_s
        res["hw_compute_s"] = enc_hw + dec_hw_s
        res["proc_s"] = max(0.0, res["total_s"] - res["xfer_s"])
        res["ps_compute_s"] = max(0.0, res["proc_s"] - res["hw_compute_s"])
    else:
        res["xfer_s"] = 0.0
        res["hw_compute_s"] = 0.0
        res["proc_s"] = res["total_s"]
        res["ps_compute_s"] = res["total_s"]

    m = re.search(r"===== VAN BAN SINH RA =====\n(.*?)\n===========================", log_text, re.S)
    if m:
        res["text"] = " ".join(m.group(1).strip().split())
    return res


class LiveProgress:
    """Thread-safe terminal progress bar with live elapsed heartbeat (no external deps)."""

    def __init__(self, mode_label, total_wavs):
        self.mode_label = mode_label
        self.total_wavs = max(1, total_wavs)
        self.idx = 0
        self.wav_name = ""
        self.phase = "Init"
        self.t0 = time.perf_counter()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._is_tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._spin = "|/-\\"
        self._tick = 0

    def start(self):
        if self._is_tty:
            self._thread.start()

    def stop(self):
        self._stop.set()
        if self._is_tty:
            self._thread.join(timeout=1.0)
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()

    def update(self, idx=None, wav_name=None, phase=None, reset_timer=False):
        with self._lock:
            if idx is not None:
                self.idx = idx
            if wav_name is not None:
                self.wav_name = wav_name
            if phase is not None:
                self.phase = phase
            if reset_timer:
                self.t0 = time.perf_counter()

    def finish_wav(self, wav_name, summary_str):
        with self._lock:
            dt = time.perf_counter() - self.t0
            if self._is_tty:
                sys.stdout.write("\r\033[K")
            print(f"[{self.mode_label}] [{self.idx}/{self.total_wavs}] {wav_name} DONE in {dt:.2f}s | {summary_str}")
            sys.stdout.flush()

    def _render(self):
        with self._lock:
            pct = 100.0 * self.idx / self.total_wavs
            filled = int(14 * self.idx / self.total_wavs)
            bar = "#" * filled + "-" * (14 - filled)
            sp = self._spin[self._tick % 4]
            self._tick += 1
            dt = time.perf_counter() - self.t0
            line = (
                f"\r\033[K[{self.mode_label}] [{bar}] {self.idx}/{self.total_wavs} ({pct:4.0f}%) "
                f"{sp} {self.wav_name} | {self.phase} | {dt:5.1f}s"
            )
            sys.stdout.write(line)
            sys.stdout.flush()

    def _loop(self):
        while not self._stop.wait(0.5):
            self._render()


def run_llm_runtime(bin_path, pkg_dir, wav_path, template_path, backend, max_new, threads, out_txt, out_log,
                    progress=None, spec_k=0, max_m=256, poll_us=0):
    cmd = [
        bin_path,
        "--pkg", pkg_dir,
        "--wav", wav_path,
        "--template", template_path,
        "--backend", backend,
        "--max-new", str(max_new),
        "--threads", str(threads),
        "--max-m", str(max_m),
        "--text-out", out_txt,
        "--verbose",
    ]
    if spec_k > 0:
        cmd += ["--spec-k", str(spec_k)]
    if poll_us > 0:
        cmd += ["--poll-us", str(poll_us)]
    env = os.environ.copy()
    if backend == "npu":
        env["NPU_PL_OK"] = "1"
    if threads >= 4 and "RT_NOPREFETCH" not in env:
        env["RT_NOPREFETCH"] = "1"

    is_root = hasattr(os, "geteuid") and os.geteuid() == 0
    if backend == "npu" and not is_root:
        sudo_env = ["sudo", "env", "NPU_PL_OK=1"]
        if "RT_NOPREFETCH" in env:
            sudo_env.append(f"RT_NOPREFETCH={env['RT_NOPREFETCH']}")
        cmd = sudo_env + cmd

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for line in proc.stdout:
        lines.append(line)
        if progress is not None:
            if line.startswith("[npu] nap trong so"):
                m = re.search(r"(\d+%)", line)
                progress.update(phase=f"Load weights {m.group(1) if m else ''}".strip())
            elif line.startswith("[wav]"):
                progress.update(phase="Audio Encoding")
            elif line.startswith("[encoder]"):
                progress.update(phase="Prefill")
            elif line.startswith("[prefill]"):
                progress.update(phase=f"Decoding 0/{max_new}")
            elif line.strip().startswith("token "):
                m = re.search(r"token\s+(\d+)", line)
                if m:
                    progress.update(phase=f"Decoding {int(m.group(1)) + 1}/{max_new}")
    rc = proc.wait()
    wall_s = time.perf_counter() - t0
    full_out = "".join(lines)
    with open(out_log, "w", encoding="utf-8") as f:
        f.write(full_out)
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}\nSee {out_log}")
    parsed = parse_llm_runtime_log(full_out, backend=backend)
    if os.path.exists(out_txt):
        with open(out_txt, "r", encoding="utf-8") as f:
            txt = " ".join(f.read().strip().split())
            if txt:
                parsed["text"] = txt
    parsed["wall_s"] = wall_s
    return parsed


def run_torch_ps_all(asc_dir, wav_files, max_new, threads, torch_dtype="bfloat16"):
    sys.path.insert(0, asc_dir)
    import torch
    import librosa
    from models.modeling_qwen2_audio import Qwen2AudioForConditionalGeneration
    from models.processing_qwen2_audio import Qwen2AudioProcessor

    torch.set_num_threads(threads)
    device = torch.device("cpu")
    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    dtype = dtype_map[torch_dtype]
    ckpt = os.path.join(asc_dir, "qwen2-audio-dialogue")

    prog = LiveProgress("Mode 1: 100% PS", len(wav_files))
    prog.update(idx=0, wav_name="model", phase=f"Loading {torch_dtype} model...", reset_timer=True)
    prog.start()

    t_load0 = time.perf_counter()
    processor = Qwen2AudioProcessor.from_pretrained(ckpt)
    try:
        model = Qwen2AudioForConditionalGeneration.from_pretrained(
            ckpt, dtype=dtype, low_cpu_mem_usage=True
        ).to(device).eval()
    except TypeError:
        try:
            model = Qwen2AudioForConditionalGeneration.from_pretrained(
                ckpt, torch_dtype=dtype, low_cpu_mem_usage=True
            ).to(device).eval()
        except Exception:
            model = Qwen2AudioForConditionalGeneration.from_pretrained(
                ckpt, torch_dtype=dtype
            ).to(device).eval()
    except Exception:
        model = Qwen2AudioForConditionalGeneration.from_pretrained(
            ckpt, dtype=dtype
        ).to(device).eval()
    load_s = time.perf_counter() - t_load0
    im_end_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    target_sr = processor.feature_extractor.sampling_rate

    phase = {"enc_s": 0.0, "pre_s": 0.0, "dec_s": 0.0, "in_llm_pre": False, "dec_step": 0}

    def hook_enc_pre(_m, _inp):
        phase["_t_enc"] = time.perf_counter()
        prog.update(phase="Audio Encoding")

    def hook_enc_post(_m, _inp, _out):
        phase["enc_s"] += time.perf_counter() - phase["_t_enc"]

    def hook_llm_pre(_m, args, kwargs):
        phase["_t_llm"] = time.perf_counter()
        past = kwargs.get("past_key_values", None)
        is_pre = False
        if past is None:
            is_pre = True
        elif hasattr(past, "get_seq_length"):
            is_pre = past.get_seq_length() == 0
        elif isinstance(past, (tuple, list)) and len(past) == 0:
            is_pre = True
        phase["in_llm_pre"] = is_pre
        if is_pre:
            prog.update(phase="LLM Prefill")
        else:
            phase["dec_step"] += 1
            prog.update(phase=f"Decoding {phase['dec_step']}/{max_new}")

    def hook_llm_post(_m, _inp, _out):
        dt = time.perf_counter() - phase["_t_llm"]
        if phase["in_llm_pre"]:
            phase["pre_s"] += dt
        else:
            phase["dec_s"] += dt

    h1 = model.audio_tower.register_forward_pre_hook(hook_enc_pre)
    h2 = model.audio_tower.register_forward_hook(hook_enc_post)
    h3 = model.multi_modal_projector.register_forward_pre_hook(hook_enc_pre)
    h4 = model.multi_modal_projector.register_forward_hook(hook_enc_post)
    h5 = model.language_model.register_forward_pre_hook(hook_llm_pre, with_kwargs=True)
    h6 = model.language_model.register_forward_hook(hook_llm_post)

    results = []
    try:
        for idx, wav_path in enumerate(wav_files, 1):
            wname = os.path.basename(wav_path)
            phase["enc_s"] = 0.0
            phase["pre_s"] = 0.0
            phase["dec_s"] = 0.0
            phase["dec_step"] = 0
            prog.update(idx=idx, wav_name=wname, phase="Preprocessing WAV", reset_timer=True)

            t_prep0 = time.perf_counter()
            audio, _ = librosa.load(wav_path, sr=target_sr)
            prompt = (
                f"<|audio_bos|><|AUDIO|><|audio_eos|>"
                f"<|im_start|>user\n"
                f"Audio content provided. {DEFAULT_INSTRUCTION}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            inputs = processor(
                text=prompt, audio=audio, return_tensors="pt",
                sampling_rate=target_sr, padding=True
            )
            inputs = {
                k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device))
                for k, v in inputs.items()
            }
            logmel_s = time.perf_counter() - t_prep0

            t_gen0 = time.perf_counter()
            with torch.no_grad():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new,
                    do_sample=False,
                    repetition_penalty=1.1,
                    eos_token_id=im_end_id,
                    pad_token_id=processor.tokenizer.pad_token_id,
                    use_cache=True,
                )
            gen_s = time.perf_counter() - t_gen0
            in_len = inputs["input_ids"].size(1)
            out_ids = gen_ids[:, in_len:]
            n_tok = int(out_ids.size(1))
            text = processor.batch_decode(
                out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            text = " ".join(text.strip().split())

            enc_s = phase["enc_s"]
            pre_s = phase["pre_s"]
            dec_s = phase["dec_s"]
            other_s = max(0.0, gen_s - (enc_s + pre_s + dec_s))
            dec_s_adj = dec_s + other_s
            total_s = logmel_s + gen_s
            tps = (n_tok / dec_s_adj) if dec_s_adj > 0 else 0.0
            prog.finish_wav(wname, f"{n_tok} tokens | {tps:.2f} tok/s | total {total_s:.2f}s")
            results.append({
                "load_s": load_s if idx == 1 else 0.0,
                "load_model_s": load_s,
                "logmel_s": logmel_s,
                "encode_s": enc_s,
                "prefill_s": pre_s,
                "decode_s": dec_s_adj,
                "xfer_s": 0.0,
                "proc_s": total_s,
                "total_s": total_s,
                "tokens": n_tok,
                "tok_per_s": tps,
                "ms_per_tok": (1000.0 * dec_s_adj / n_tok) if n_tok > 0 else 0.0,
                "text": text,
            })
    finally:
        prog.stop()
        for h in (h1, h2, h3, h4, h5, h6):
            h.remove()
    return results


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_kr260 = os.path.dirname(script_dir)
    default_asc = os.path.join(os.path.dirname(default_kr260), "Audio_Speech_Conversation")
    if not os.path.isdir(default_kr260):
        default_kr260 = os.path.expanduser("~/dduong/kr260")
    if not os.path.isdir(default_asc):
        default_asc = os.path.expanduser("~/dduong/Audio_Speech_Conversation")

    ap = argparse.ArgumentParser(description="Compare Mode 1 (100% PS) vs Mode 2 (PS + PL GEMM) on KR260")
    ap.add_argument("--kr260-dir", default=default_kr260)
    ap.add_argument("--asc-dir", default=default_asc)
    ap.add_argument("--wav-dir", default="", help="Optional explicit path to WAV folder")
    ap.add_argument("--ps-mode", choices=["torch", "soft"], default="soft",
                    help="Mode 1 backend: 'soft' (INT8 C++ on PS with pkg_v1, default) or 'torch' (PyTorch on PS)")
    ap.add_argument("--torch-dtype", choices=["bfloat16", "float32", "float16"], default="bfloat16",
                    help="PyTorch dtype for Mode 1 if --ps-mode torch is selected")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--wav", default="",
                    help="Run specific WAV(s): e.g. '16', '16_voiceassistant.wav', '15,16,18', or '15-20'")
    ap.add_argument("--limit", type=int, default=0, help="Run only first N wavs (0 = all)")
    ap.add_argument("--out-dir", default="ps_pl_compare")
    ap.add_argument("--tts", choices=["none", "auto", "piper", "espeak"], default="none",
                    help="Optional Speech-to-Speech WAV synthesis for Mode 2 answers (default: none)")
    ap.add_argument("--piper-bin", default="", help="Optional explicit path to Piper binary")
    ap.add_argument("--tts-model", default="", help="Optional explicit path to Piper .onnx model")
    ap.add_argument("--warmup", choices=["auto", "on", "off"], default="auto",
                    help="Pre-warm Mode 2 (PS+PL) Page Cache & CMA before timing (default: auto = on when >=2 WAVs)")
    ap.add_argument("--spec-k", type=int, default=0,
                    help="Prompt-Lookup Speculative Decoding draft length for Mode 2 (0=off, 4..12 recommended)")
    ap.add_argument("--max-m", type=int, default=256,
                    help="Max M tile rows per PL call (default: 256 matching RTL M_BLK=256)")
    ap.add_argument("--poll-us", type=int, default=0,
                    help="PL wait poll sleep microseconds (0=spin, >0 frees ARM cores)")
    ap.add_argument("--serve", dest="serve", action="store_true", default=True,
                    help="Keep Mode 2 weights pinned once in CMA via --serve for >=2 WAVs (default: ON)")
    ap.add_argument("--no-serve", dest="serve", action="store_false",
                    help="Spawn a fresh Mode 2 process per WAV (reloads CMA every WAV)")
    args = ap.parse_args()

    if args.wav_dir:
        wav_dir = os.path.expanduser(args.wav_dir)
    else:
        cand1 = os.path.join(args.asc_dir, "LLM_Question")
        cand2 = os.path.join(args.asc_dir, "LLM_Questions")
        if os.path.isdir(cand2) and glob.glob(os.path.join(cand2, "*.wav")):
            wav_dir = cand2
        else:
            wav_dir = cand1
    wav_files = sorted(glob.glob(os.path.join(wav_dir, "*.wav")))
    if not wav_files:
        sys.exit(f"ERROR: No .wav files found in {wav_dir}")

    if args.wav:
        wanted_nums = set()
        wanted_names = set()
        for part in args.wav.split(","):
            part = part.strip()
            if not part:
                continue
            m_rng = re.match(r"^(\d+)-(\d+)$", part)
            if m_rng:
                for k in range(int(m_rng.group(1)), int(m_rng.group(2)) + 1):
                    wanted_nums.add(k)
            elif part.isdigit():
                wanted_nums.add(int(part))
            else:
                wanted_names.add(part.lower())
        filtered = []
        for wf in wav_files:
            bname = os.path.basename(wf)
            bl = bname.lower()
            m_num = re.match(r"^(\d+)", bname)
            fnum = int(m_num.group(1)) if m_num else -1
            if fnum in wanted_nums or bl in wanted_names or any(w in bl for w in wanted_names):
                filtered.append(wf)
        if not filtered:
            sys.exit(f"ERROR: No .wav file matching --wav '{args.wav}' found in {wav_dir}")
        wav_files = filtered

    if args.limit > 0:
        wav_files = wav_files[: args.limit]

    tools_dir = os.path.join(args.kr260_dir, "tools")
    pkg_dir = os.path.join(args.kr260_dir, "pkg_v1")
    bin_path = os.path.join(tools_dir, "llm_runtime")
    tmpl_path = os.path.join(tools_dir, "in_clip00", "ids.i32")
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Running benchmark on {len(wav_files)} WAV files | Mode 1: 100% PS ({args.ps_mode}) | Mode 2: PS + PL (npu)")
    print(f"Parameters: max_new={args.max_new}, threads={args.threads}")

    # Pre-flight check before spending ~100 min on Mode 1: verify FPGA bitstream state & report RAM/CMA
    def _board_mem_and_drop_caches(drop=False):
        if drop and hasattr(os, "geteuid") and os.geteuid() == 0:
            try:
                if hasattr(os, "sync"):
                    os.sync()
                with open("/proc/sys/vm/drop_caches", "w", encoding="utf-8") as fdc:
                    fdc.write("3\n")
                print("  [Mem] Dropped Linux page cache (sync + drop_caches=3) before Mode 2 CMA pin.", flush=True)
            except OSError as exc:
                print(f"  [WARN] Could not drop page cache: {exc}", flush=True)
        mem = {}
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fm:
                for ln in fm:
                    k = ln.split(":", 1)[0]
                    if k in ("MemAvailable", "CmaFree", "CmaTotal"):
                        mem[k] = int(ln.split()[1]) // 1024
        except OSError:
            pass
        fpga_st = "unknown"
        try:
            with open("/sys/class/fpga_manager/fpga0/state", "r", encoding="utf-8") as fs:
                fpga_st = fs.read().strip()
        except OSError:
            pass
        if mem or fpga_st != "unknown":
            print(f"  [Board Check] FPGA={fpga_st} | MemAvailable={mem.get('MemAvailable', '?')} MB | "
                  f"CmaFree={mem.get('CmaFree', '?')}/{mem.get('CmaTotal', '?')} MB", flush=True)
        return fpga_st

    fpga_st_init = _board_mem_and_drop_caches(drop=False)
    if fpga_st_init not in ("operating", "unknown"):
        sys.exit(f"ERROR: FPGA state is '{fpga_st_init}' (expected 'operating'). Load bitstream via ./run.sh before benchmarking.")

    # Run Mode 1 (100% PS)
    m1_results = []
    if args.ps_mode == "torch":
        print(f"\n[Step 1/2] Running Mode 1: 100% PS (PyTorch {args.torch_dtype} on ARM CPU)...")
        m1_results = run_torch_ps_all(args.asc_dir, wav_files, args.max_new, args.threads, args.torch_dtype)
        gc.collect()
    else:
        print("\n[Step 1/2] Running Mode 1: 100% PS (C++ INT8 SoftBackend on ARM CPU)...")
        prog1 = LiveProgress("Mode 1: 100% PS", len(wav_files))
        prog1.start()
        try:
            for idx, wf in enumerate(wav_files, 1):
                wname = os.path.basename(wf)
                base = os.path.splitext(wname)[0]
                prog1.update(idx=idx, wav_name=wname, phase="Starting...", reset_timer=True)
                r = run_llm_runtime(
                    bin_path, pkg_dir, wf, tmpl_path, "soft", args.max_new, args.threads,
                    os.path.join(args.out_dir, f"{base}_ps.txt"),
                    os.path.join(args.out_dir, f"{base}_ps.log"),
                    progress=prog1,
                )
                prog1.finish_wav(wname, f"{r['tokens']} tokens | {r['tok_per_s']:.2f} tok/s | total {r['total_s']:.2f}s")
                m1_results.append(r)
        finally:
            prog1.stop()

    # Run Mode 2 (PS + PL) — use persistent --serve daemon when >=2 WAVs to pin CMA ONCE (0 fragmentation, saves ~50s)
    m2_init_s = 0.0
    m2_warmup_s = 0.0
    do_warmup = (args.warmup == "on") or (args.warmup == "auto" and len(wav_files) >= 2)
    use_m2_serve = args.serve and (len(wav_files) >= 2)
    m2_results = []

    if use_m2_serve:
        try:
            import run_s2s
        except ImportError:
            sys.path.insert(0, script_dir)
            import run_s2s
        print("\n[Step 2/2] Running Mode 2: PS + PL (Persistent --serve INT8 GEMM Accelerator on KR260)...")
        # Mode 1 ran 20 WAVs (~1.8 GB page cache). Reclaim page cache before pinning ~512 MB CMA to prevent OOM kill!
        _board_mem_and_drop_caches(drop=True)
        llm_sess = run_s2s.LlmSession(
            bin_path, pkg_dir, tmpl_path, backend="npu", threads=args.threads,
            max_new=args.max_new, spec_k=args.spec_k, max_m=args.max_m,
            poll_us=args.poll_us, stream_text=False, verbose=True,
        )
        m2_init_s = llm_sess.init_s
        hw_tag = f" | {llm_sess.hw_info}" if getattr(llm_sess, "hw_info", "") else ""
        print(f"  [Mode 2 Init] Pinned CMA weights ONCE in {m2_init_s:.2f}s (--serve){hw_tag}")
        try:
            if do_warmup:
                warm_wf = wav_files[0]
                for cand in wav_files:
                    if os.path.basename(cand).startswith("11"):
                        warm_wf = cand
                        break
                warm_txt = os.path.join(args.out_dir, "_warmup_pl.txt")
                print(f"  [Warm-up] Pre-warming Encoder Page Cache inside --serve on {os.path.basename(warm_wf)}...")
                t_w0 = time.perf_counter()
                try:
                    llm_sess.run_wav(warm_wf, warm_txt)
                    m2_warmup_s = time.perf_counter() - t_w0
                    print(f"  [Warm-up DONE] completed in {m2_warmup_s:.2f}s (excluded from Steady-State metrics)")
                finally:
                    if os.path.exists(warm_txt):
                        try:
                            os.remove(warm_txt)
                        except OSError:
                            pass

            prog2 = LiveProgress("Mode 2: PS + PL", len(wav_files))
            prog2.start()
            try:
                for idx, wf in enumerate(wav_files, 1):
                    wname = os.path.basename(wf)
                    base = os.path.splitext(wname)[0]
                    out_txt = os.path.join(args.out_dir, f"{base}_pl.txt")
                    out_log = os.path.join(args.out_dir, f"{base}_pl.log")
                    prog2.update(idx=idx, wav_name=wname, phase="Audio Encoding", reset_timer=True)

                    def _on_line(line):
                        if line.startswith("[encoder]"):
                            prog2.update(phase="Prefill")
                        elif line.startswith("[prefill]"):
                            prog2.update(phase=f"Decoding 0/{args.max_new}")
                        elif line.strip().startswith("token "):
                            m = re.search(r"token\s+(\d+)", line)
                            if m:
                                prog2.update(phase=f"Decoding {int(m.group(1)) + 1}/{args.max_new}")

                    t_u0 = time.perf_counter()
                    full_out = llm_sess.run_wav(wf, out_txt, on_line=_on_line)
                    wall_s = time.perf_counter() - t_u0
                    with open(out_log, "w", encoding="utf-8") as fl:
                        fl.write(full_out)
                    r = parse_llm_runtime_log(full_out, backend="npu")
                    if idx == 1:
                        r["load_s"] = llm_sess.init_s
                    if os.path.exists(out_txt):
                        with open(out_txt, "r", encoding="utf-8") as ft:
                            txt = " ".join(ft.read().strip().split())
                            if txt:
                                r["text"] = txt
                    r["wall_s"] = wall_s
                    prog2.finish_wav(wname, f"{r['tokens']} tokens | {r['tok_per_s']:.2f} tok/s | total {r['total_s']:.2f}s")
                    m2_results.append(r)
            finally:
                prog2.stop()
        finally:
            llm_sess.close()
    else:
        if do_warmup:
            warm_wf = wav_files[0]
            for cand in wav_files:
                if os.path.basename(cand).startswith("11"):
                    warm_wf = cand
                    break
            warm_txt = os.path.join(args.out_dir, "_warmup_pl.txt")
            warm_log = os.path.join(args.out_dir, "_warmup_pl.log")
            print(
                f"\n[Warm-up] Pre-warming Mode 2 (PS + PL) Page Cache & CMA on "
                f"{os.path.basename(warm_wf)} (max_new=5)..."
            )
            t_w0 = time.perf_counter()
            try:
                run_llm_runtime(
                    bin_path, pkg_dir, warm_wf, tmpl_path, "npu", min(5, args.max_new), args.threads,
                    warm_txt, warm_log, progress=None,
                )
                m2_warmup_s = time.perf_counter() - t_w0
                print(
                    f"[Warm-up DONE] Cold-Start warmup completed in {m2_warmup_s:.2f}s "
                    "(excluded from Steady-State metrics)"
                )
            finally:
                for tmpf in (warm_txt, warm_log):
                    if os.path.exists(tmpf):
                        try:
                            os.remove(tmpf)
                        except OSError:
                            pass

        print("\n[Step 2/2] Running Mode 2: PS + PL (INT8 GEMM Accelerator on KR260)...")
        prog2 = LiveProgress("Mode 2: PS + PL", len(wav_files))
        prog2.start()
        try:
            for idx, wf in enumerate(wav_files, 1):
                wname = os.path.basename(wf)
                base = os.path.splitext(wname)[0]
                prog2.update(idx=idx, wav_name=wname, phase="Starting...", reset_timer=True)
                r = run_llm_runtime(
                    bin_path, pkg_dir, wf, tmpl_path, "npu", args.max_new, args.threads,
                    os.path.join(args.out_dir, f"{base}_pl.txt"),
                    os.path.join(args.out_dir, f"{base}_pl.log"),
                    progress=prog2, spec_k=args.spec_k, max_m=args.max_m, poll_us=args.poll_us,
                )
                prog2.finish_wav(wname, f"{r['tokens']} tokens | {r['tok_per_s']:.2f} tok/s | total {r['total_s']:.2f}s")
                m2_results.append(r)
        finally:
            prog2.stop()

    # Optional Stage 3: Offline TTS synthesis for Mode 2 (PS + PL) answers
    # Uses persistent PiperSession (--json-input) when available to load ONNX only ONCE.
    tts_results = [None] * len(wav_files)
    tts_init_s = 0.0
    if args.tts != "none":
        try:
            import run_s2s
        except ImportError:
            sys.path.insert(0, script_dir)
            import run_s2s
        print(f"\n[Step 3/3] Synthesizing Mode 2 answers to WAV (TTS={args.tts})...")
        piper_sess = None
        if args.tts in ("auto", "piper"):
            p_bin, p_model = run_s2s.find_piper(args.kr260_dir, args.piper_bin, args.tts_model)
            if p_bin and p_model and os.path.isfile(p_model):
                try:
                    piper_sess = run_s2s.PiperSession(
                        kr260_dir=args.kr260_dir,
                        piper_bin=args.piper_bin,
                        tts_model=args.tts_model,
                        threads=0,
                    )
                    tts_init_s = piper_sess.init_s
                    print(
                        f"  [TTS Init] Loaded Piper ONNX ({piper_sess.model_name}) ONCE in "
                        f"{tts_init_s:.2f}s (Cold-Start, persistent --json-input)"
                    )
                except Exception as exc:
                    print(f"  [WARN] Persistent Piper session unavailable ({exc}); falling back to one-shot mode.")
                    piper_sess = None
        try:
            for idx, wf in enumerate(wav_files):
                base = os.path.splitext(os.path.basename(wf))[0]
                ans_wav = os.path.join(args.out_dir, f"{base}_pl_answer.wav")
                if piper_sess is not None:
                    t_res = piper_sess.synthesize(m2_results[idx]["text"], ans_wav)
                else:
                    t_res = run_s2s.synthesize_wav(
                        m2_results[idx]["text"], ans_wav,
                        engine=args.tts, kr260_dir=args.kr260_dir,
                        piper_bin=args.piper_bin, tts_model=args.tts_model,
                    )
                tts_results[idx] = t_res
                wi = t_res["wav_info"]
                rtf = t_res["tts_s"] / wi["duration_s"] if wi["duration_s"] > 0 else 0.0
                print(
                    f"  [TTS {idx+1}/{len(wav_files)}] {base}_pl_answer.wav "
                    f"({t_res['engine']} | {t_res['tts_s']:.2f}s | audio {wi['duration_s']:.2f}s | "
                    f"RTF {rtf:.2f} | {wi['size_bytes']/1024:.1f} KB)"
                )
        finally:
            if piper_sess is not None:
                piper_sess.close()

    # Print per-WAV Q&A Comparison in English
    print("\n" + "=" * 80)
    print("PER-WAV QUALITATIVE COMPARISON (MODE 1: 100% PS vs MODE 2: PS + PL)")
    print("=" * 80)
    rows = []
    for i, wf in enumerate(wav_files):
        name = os.path.basename(wf)
        q = get_question_for_wav(name, i)
        r1 = m1_results[i]
        r2 = m2_results[i]
        wsim, csim, wer = similarity_metrics(r1["text"], r2["text"])
        speedup = (r1["total_s"] / r2["total_s"]) if r2["total_s"] > 0 else 0.0
        tok_diff = r2["tokens"] - r1["tokens"]

        print("-----")
        print(f"WAV: {name}")
        print(f"Question: {q}")
        print(f"Answer (Mode 1 - 100% PS): {r1['text']}")
        print(f"Answer (Mode 2 - PS + PL): {r2['text']}")
        print("-----")

        row_entry = {
            "wav": name,
            "question": q,
            "m1": r1,
            "m2": r2,
            "speedup": speedup,
            "word_sim_pct": wsim,
            "char_sim_pct": csim,
            "wer_pct": wer,
            "tok_diff": tok_diff,
        }
        if tts_results[i] is not None:
            tr = tts_results[i]
            aud_dur = tr["wav_info"]["duration_s"]
            row_entry["tts"] = {
                "engine": tr["engine"],
                "model": tr["model"],
                "tts_s": tr["tts_s"],
                "audio_dur_s": aud_dur,
                "rtf": (tr["tts_s"] / aud_dur) if aud_dur > 0 else 0.0,
                "persistent": bool(tr.get("persistent", False)),
                "tts_init_s": tts_init_s if i == 0 else 0.0,
                "wav_path": tr["wav_info"]["path"],
            }
        rows.append(row_entry)

    # Print Performance & Deviation Table
    print("\n" + "=" * 154)
    print("BENCHMARK & DEVIATION COMPARISON TABLE: MODE 1 (100% PS) vs MODE 2 (PS + PL)")
    print("=" * 154)
    hdr = (
        f"{'WAV':<22} | {'M1 Load':>7} {'M2 Load':>7} | {'M2 Xfer':>7} | "
        f"{'M1 Proc':>8} {'M2 Proc':>7} | {'M1 Enc/Pre/Dec':>17} | {'M2 Enc/Pre/Dec':>17} | "
        f"{'M1 Tok/s':>8} {'M2 Tok/s':>8} | {'M1 Tot':>8} {'M2 Tot':>7} | "
        f"{'Speedup':>7} | {'WordSim':>7} {'WER':>6}"
    )
    print(hdr)
    print("-" * len(hdr))

    for row in rows:
        r1, r2 = row["m1"], row["m2"]
        m1_epd = f"{r1['encode_s']:.1f}/{r1['prefill_s']:.1f}/{r1['decode_s']:.1f}"
        m2_epd = f"{r2['encode_s']:.1f}/{r2['prefill_s']:.1f}/{r2['decode_s']:.1f}"
        m1_ld = r1.get("load_model_s", r1["load_s"])
        print(
            f"{row['wav']:<22} | {m1_ld:6.2f}s {r2['load_s']:6.2f}s | {r2['xfer_s']:6.2f}s | "
            f"{r1['proc_s']:7.2f}s {r2['proc_s']:6.2f}s | {m1_epd:>17} | {m2_epd:>17} | "
            f"{r1['tok_per_s']:8.2f} {r2['tok_per_s']:8.2f} | {r1['total_s']:7.2f}s {r2['total_s']:6.2f}s | "
            f"{row['speedup']:6.2f}x | {row['word_sim_pct']:6.1f}% {row['wer_pct']:5.1f}%"
        )

    print("-" * len(hdr))
    n = len(rows)
    avg_m1_tot = sum(r["m1"]["total_s"] for r in rows) / n
    avg_m2_tot = sum(r["m2"]["total_s"] for r in rows) / n
    tot_m1 = sum(r["m1"]["total_s"] for r in rows)
    tot_m2 = sum(r["m2"]["total_s"] for r in rows)
    overall_speedup = tot_m1 / tot_m2 if tot_m2 > 0 else 0.0
    avg_m1_tps = sum(r["m1"]["tok_per_s"] for r in rows) / n
    avg_m2_tps = sum(r["m2"]["tok_per_s"] for r in rows) / n
    avg_wsim = sum(r["word_sim_pct"] for r in rows) / n
    avg_csim = sum(r["char_sim_pct"] for r in rows) / n
    avg_wer = sum(r["wer_pct"] for r in rows) / n
    avg_xfer = sum(r["m2"]["xfer_s"] for r in rows) / n

    print("\nSUMMARY METRICS:")
    print(f"  Total WAV files processed       : {n}")
    if m2_init_s > 0:
        print(f"  Mode 2 Cold-Start CMA Init (1x) : {m2_init_s:.2f} s (--serve, pinned once)")
    if m2_warmup_s > 0:
        print(f"  Mode 2 Cold-Start Warm-up (1x)  : {m2_warmup_s:.2f} s (excluded from Steady-State)")
    print(f"  Mode 1 (100% PS) Total Time     : {tot_m1:.2f} s (Avg {avg_m1_tot:.2f} s/wav)")
    print(f"  Mode 2 (PS + PL) Total Time     : {tot_m2:.2f} s (Avg {avg_m2_tot:.2f} s/wav)")
    print(f"  Overall End-to-End Speedup      : {overall_speedup:.2f}x faster (PS+PL vs 100% PS)")
    print(f"  Avg Decode Speed (Mode 1 vs 2)  : {avg_m1_tps:.2f} tok/s vs {avg_m2_tps:.2f} tok/s")
    tot_spec_dr = sum(r["m2"].get("spec_drafted", 0) for r in rows)
    tot_spec_ac = sum(r["m2"].get("spec_accepted", 0) for r in rows)
    if args.spec_k > 0 or tot_spec_dr > 0:
        acc_pct = (100.0 * tot_spec_ac / tot_spec_dr) if tot_spec_dr > 0 else 0.0
        print(f"  Speculative Decoding (k={args.spec_k:<2d})     : accepted {tot_spec_ac}/{tot_spec_dr} drafted ({acc_pct:.1f}%)")
    print(f"  Avg Mode 2 Data Transfer Time   : {avg_xfer:.2f} s/wav")
    print(f"  Avg Answer Word Similarity      : {avg_wsim:.2f}%")
    print(f"  Avg Answer Char Similarity      : {avg_csim:.2f}%")
    print(f"  Avg Word Error Rate (WER)       : {avg_wer:.2f}%")
    if args.tts != "none":
        tot_tts = sum(r["tts"]["tts_s"] for r in rows if "tts" in r)
        tot_aud = sum(r["tts"]["audio_dur_s"] for r in rows if "tts" in r)
        avg_tts = tot_tts / n
        avg_aud = tot_aud / n
        overall_rtf = (tot_tts / tot_aud) if tot_aud > 0 else 0.0
        if tts_init_s > 0:
            print(f"  TTS Cold-Start Init (1-time)    : {tts_init_s:.2f} s (Piper persistent --json-input)")
        print(f"  Avg TTS Steady-State Time (PS)  : {avg_tts:.2f} s/wav (Avg Audio {avg_aud:.2f} s | RTF {overall_rtf:.3f})")
        print(f"  Avg Full S2S Latency (M2 + TTS) : {avg_m2_tot + avg_tts:.2f} s/wav")

    report_path = os.path.join(args.out_dir, "pspl_compare_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nDetailed JSON report saved to: {report_path}")


if __name__ == "__main__":
    main()
