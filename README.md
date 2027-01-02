# Qwen2-Audio Dialogue FPGA Accelerator (Xilinx Kria KR260)

> **MM2S patch for v3.1, HW_VERSION `0x0009_0003`.** Read errors from the shared DataMover and B0–B3 set CTRL[3] at offset `0x2C`. Discard the entire output on ERR. Wait for BUSY to clear before buffer reuse. If the software timeout expires, keep buffers reserved until the DMA subsystem is safely quiesced. No hardware watchdog. Historical measurements below predate this patch. Rebuild the bitstream and use the matching driver before deployment.

An **End-to-End Speech-to-Speech Hardware/Software Co-Design** accelerating the multimodal **Qwen2-Audio Dialogue** model (32-layer Whisper-large Audio Encoder + Audio Projector + 24-layer Qwen2-0.5B LLM + Neural Piper TTS) on the **AMD/Xilinx Kria KR260 (Zynq UltraScale+ MPSoC)** platform.

---

## I. Overview

This repository provides a complete edge Speech-to-Speech (`WAV -> Text -> WAV`) inference pipeline on the Kria KR260, partitioning execution across the **Quad-Core ARM Cortex-A53 Processing System (PS)** and a custom **250 MHz Hybrid Dual-Engine INT8 Accelerator (`16×16` OS GEMM + `64-MAC` 4-Port Streaming GEMV, `Level 3A v3.1`, `0x0009_0002`) in Programmable Logic (PL)**:

```mermaid
flowchart LR
    A["Input Audio (.wav)\n16kHz, 1-ch PCM"] --> B["PS: Log-Mel & Conv1d\n(ARM Cortex-A53 NEON)"]
    C["PL + PS: 32-Layer Whisper Encoder\n(PL 16x16 INT8 GEMM + PL Attention @ 250 MHz\nMax-M=256 + Ping-Pong CMA)"]
    B --> C
    C --> D["PL + PS: Audio Projector\n(AvgPool + LayerNorm + GEMM)"]
    D --> E["PL + PS: 24-Layer Qwen2-0.5B LLM\n(Persistent --serve | Prefill: 16x16 GEMM\nDecode: 64-MAC GEMV 4xHP | --stream-text)"]
    E --> F["Generated Text Response\n(100% Bit-True PS+PL vs PS\n90.69% TF Top-1 / 99.79% Top-5 vs FP32)"]
    F --> G["PS: Persistent Piper TTS\n(Sentence Streaming & Sequential\nOutput .wav @ 22.05 kHz)"]
```

### Key System Capabilities (`Level 3A v3.1`)
* **250 MHz Hybrid Dual-Engine PL Accelerator (`0x0009_0002`):** Combines a $16 \times 16$ Output-Stationary INT8 GEMM engine (peak **128.0 GOPS**) for Audio Encoder / Prefill / Level 3B Encoder Attention with a **64-MAC 4-Port Streaming GEMV engine** (`4×HP0..HP3`, `512-bit`, zero extra CMA via striped weights) for memory-bound $M = 1$ LLM decode — closing timing at **`250 MHz` (`WNS = +0.026 ns`, `29.59%` LUT, `30.85%` DSP, `4.444 W` on-chip, `77/77` `xsim` PASS)**.
* **Accuracy-Preserving Quantization (`INT8 P1.5` + Single-Pass 3-Digit Outlier Fallback):** Combines offline **SmoothQuant** migration, symmetric **Per-Channel INT8** weight quantization, static activation quantization (`margin = 1.5`), and a single-pass **base-128 3-digit INT8 decomposition** for massive activation outliers (`1.356%` of rows), preserving FP32 semantic accuracy without retraining.
* **Persistent Daemon (`--serve`), Page-Cache Reclamation & Ping-Pong CMA:** Pins all 24 LLM layers and `lm_head` weights into physically contiguous **CMA memory (`/dev/dma_heap/reserved`, enforced `< 2 GiB DDR_LOW`)** once (`0.00 s` reload on subsequent queries), frees LLM page-cache via `madvise(MADV_DONTNEED)`, overlaps Encoder staging with PL compute via dual ping-pong slots, and aligns Encoder tiles to RTL `M_BLK=256`.
* **Sentence-Level Streaming S2S & Core Isolation (`--stream`, `--stream-text`, `--pin-cores`):** Streams BPE-decoded sentences directly from C++ Decode to a concurrent persistent Piper ONNX session (`--json-input`, `en_US-lessac-medium.onnx`) using CPU core affinity pinning (`LLM: cores 0,1 | TTS: cores 2,3`) and non-busy-wait PL polling (`--poll-us`), cutting Time-to-First-Audio (TTFA).
* **Board-Level Power & Thermal Profiling (`TI INA260` + `ZynqMP AMS`):** Includes standalone telemetry and IEEE evaluation scripts (`measure_power_ina260.py`, `benchmark_ieee_power_ttfa.py`) to sample real 5V SOM power at `10 Hz`, PS/PL die temperatures, and end-to-end streaming `TTFA`.

---

## II. Final Results (`Level 3A v3.1 @ 250 MHz`)

### 1. Hardware Acceleration, Bit-True Verification & Speech-to-Speech Latency on Kria KR260
Evaluated across the 20-query audio benchmark suite (`1,451` generated tokens) comparing **Mode 1 (`100% PS` — 4-thread ARM Cortex-A53 NEON)** against **Mode 2 (`PS + PL` — Persistent `--serve` + 250 MHz Hybrid Dual-Engine PL `0x0009_0002` + Persistent Piper TTS)**:

| Evaluation Metric (20 WAVs, `1,451` tokens) | Mode 1: `100% PS` (CPU) | Mode 2: `PS + PL` (`v3.1 @ 250 MHz`) | Speedup / Outcome |
| :--- | :---: | :---: | :---: |
| **Output Equivalence (`PS + PL` vs. `100% PS`)** | Baseline | **`100.00%` Bit-True** | `WordSim = 100.00%`, `WER = 0.00%` (`20/20` files, 6-way verified) |
| **Total LLM Inference Time (20 `.wav` files)** | `6,424.05 s` (`107.1 min`) | **`212.48 s`** | **`30.23x`** (Orig 14: `31.14x` / OOD 6: `27.31x`) |
| **Average LLM Latency per `.wav` Query** | `321.20 s/wav` | **`10.62 s/wav`** | Peak **`37.15x`** (`4.40 s` on `11.wav`) |
| **Phase 1: Audio Encoder (32-layer Whisper)** | `3,763.83 s` | **`101.38 s`** | **`37.13x`** (with Level 3B PL Attention) |
| **Phase 2: LLM Prefill (24-layer Qwen2)** | `1,656.66 s` | **`35.00 s`** | **`47.33x`** |
| **Phase 3: LLM Decode (`M = 1`, `64-MAC GEMV 4×HP`)** | `1,000.39 s` (`1.46 tok/s`) | **`73.19 s`** (**`20.06 tok/s`** avg) | **`13.67x`** (peak **`21.85 tok/s`**, `4.51–4.92 tok/J` chip) |
| **PS↔PL Data Transfer & Cache (`M2 Xfer`)** | `0.00 s` | **`0.18 s/wav`** (`3.51 s` total) | `1.7%` of Mode 2 |
| **Phase 4: Persistent Piper TTS (`Text -> .wav`)** | — | **`11.67 s/wav`** (`233.45 s` total) | **`RTF = 0.562`** (`22.05 kHz` PCM, `415.38 s` audio) |
| **Full Sequential S2S Latency (`M2 + TTS`)** | — | **`22.30 s/wav`** | **`5.92 s`** total `.wav -> .wav` on `11.wav` |
| **Streaming S2S `TTFA` (Unpinned / Pinned)** | — | **`14.51 s` / `15.82 s`** | **`-34.9%` / `-29.0%`** vs. Sequential (`-73.2%` / `-60.5%` vs. self seq-equiv; Long-6: `-51.5%` / `-48.0%`) |
| **Sustained PL GEMM Peak Throughput (`41/41` layers)** | `~2.1 – 7.6 GOPS` | **`126.16 GOPS`** (`41/41` Bit-True) | **`98.56%`** of theoretical peak (`128.0 GOPS` on `L00/fc2`) |
| **Vivado Post-Route On-Chip Power & Utilization** | — | **`4.444 W`** (`Tj = 35.3°C`) | LUT `29.59%`, FF `22.95%`, DSP `30.85%`, BRAM `72.57%`, URAM `31.25%` |
| **Measured 5V SOM Power (`TI INA260`) & Die Temp (`AMS`)** | — | **`5.57 W` M2 Active / `6.27–6.39 W` Decode / `4.89 W` S2S** (`PS/PL max: 29.2°C / 25.3°C`) | **`3.13–3.19 tok/s/W`** SOM / **`7.82–8.21 tok/s/W`** dynamic (`ΔP = +2.44 to +2.56 W`) |

*(One-time Cold-Start overhead excluded from steady-state: Mode 2 CMA Init `--serve` `9.13 s`, Encoder Page-Cache Warm-up `11.95 s`, Persistent Piper ONNX Init `3.29 s`. Measured on clean Kria KR260 silicon with bitstream `HW_VERSION = 0x0009_0002 @ 250.000 MHz`; independently cross-verified by INA260 Phase B clean Mode 2 run at `213.08 s` total / `10.65 s/wav` / `20.01 tok/s` avg.)*

<p align="center">
  <img src="results_and_evaluation/evaluation_reports/figures/fig1_e2e_speedup_20wavs.png" alt="End-to-End Speedup across 20 WAVs" width="100%">
</p>

<p align="center">
  <img src="results_and_evaluation/evaluation_reports/figures/fig2_phase_and_runtime_breakdown.png" alt="Phase Speedup and Runtime Breakdown" width="100%">
</p>

<p align="center">
  <img src="results_and_evaluation/evaluation_reports/figures/fig6_ina260_power_ttfa.png" alt="TI INA260 Board Power, ZynqMP AMS Thermal & Streaming S2S TTFA" width="100%">
</p>

---

### 2. Model Quality: `KR260 INT8 P1.5` vs. `PyTorch FP32 / BF16`
End-to-end numerical and semantic comparison between quantized **`INT8 P1.5`** outputs and the unquantized **`PyTorch FP32 / BF16`** baseline on GPU:

| Evaluation Benchmark | Metric | `INT8 P1.5` Result | Comparison vs. `FP32` / `BF16` |
| :--- | :--- | :---: | :--- |
| **20-Query Dialogue Suite** *(1,428 tokens)* | Teacher-Forced **Top-1 / Top-5 Agreement** | **`90.69%` / `99.79%`** | 17/20 queries achieve `100.00%` Top-5 agreement |
| **6 Unseen OOD Queries** *(426 tokens)* | Teacher-Forced **Top-1 / Top-5 Agreement** | **`93.90%` / `100.00%`** | **`91.57%` Semantic Cosine Similarity** (near `BF16` at `96.56%`) |
| **50 Calibration Audio Clips** *(3,410 tokens)* | Teacher-Forced **Top-1 Agreement & KL Div** | **`91.96%`** (`KL = 0.0248`) | **`0.0 / 1000`** catastrophic token flips |
| **150-Question OOD Audio Quiz** | Multiple-Choice **Accuracy** | **`107 / 150` (`71.3%`)** | **Identical to `BF16` (`71.3%`)**, statistically indistinguishable from `FP32` (`74.0%`, McNemar $p = 0.344$) |
| **KR260 `v3.1` On-Board Bit-True Check** | `Mode 2 (PS+PL)` vs. `Mode 1 (100% PS)` | **`100.00%` (`0.00%` WER)** | `20/20` WAVs (`1,451/1,451` tokens) bit-exact on `0x0009_0002` (6-way verified) |

<p align="center">
  <img src="results_and_evaluation/evaluation_reports/figures/fig3_fp32_vs_kr260_accuracy.png" alt="Accuracy Comparison FP32 vs KR260 INT8" width="100%">
</p>

<p align="center">
  <img src="results_and_evaluation/evaluation_reports/figures/fig4_roofline_and_gemm_gops.png" alt="Roofline and GEMM GOPS" width="49%">
  <img src="results_and_evaluation/evaluation_reports/figures/fig5_fpga_resource_and_power.png" alt="FPGA Resource and Power" width="49%">
</p>

*(Detailed per-query benchmark tables and qualitative comparisons are available in [`BENCHMARK_20WAVS_EVALUATION.md`](results_and_evaluation/evaluation_reports/BENCHMARK_20WAVS_EVALUATION.md) and [`FP32_VS_KR260_INT8_EVALUATION.md`](results_and_evaluation/evaluation_reports/FP32_VS_KR260_INT8_EVALUATION.md)).*

---

## III. Project Structure

```text
qwen2-audio-fpga-accelerator/
├── LICENSE
├── README.md
├── kr260_runtime/
│   ├── src/                       # Multi-threaded C++17 inference engine (v3.1 Level 3A, --serve, --stream-text) & GEMM runner
│   ├── microbenchmarks/           # On-board PS NEON & M-scaling hardware benchmarks
│   └── scripts/                   # Streaming S2S pipeline (run_s2s.py), PS vs. PL benchmark, INA260 power & TTFA suite
├── model_and_dataset/
│   └── LLM_Question/              # 20 evaluation audio queries (16 kHz mono PCM) & baseline script
├── quantization_notebooks/
│   ├── export_and_sim/            # INT8 P1.5 weight export (pkg_v1) & bit-accurate Python simulator
│   └── quality_evaluation/        # 50-clip calibration, 150-quiz OOD & KR260 vs. FP32 notebooks
└── results_and_evaluation/
    ├── evaluation_reports/        # English evaluation reports, plot generator & publication figures (fig1..fig6)
    └── tts_output_wavs/           # 20 synthesized Speech-to-Speech output audio files (*_pl_answer.wav)
```

---

## IV. Sources & Dataset Licenses

### 1. Hardware IP, Model Baseline & Analysis Links
| Component | Resource / Link | Description |
| :--- | :--- | :--- |
| **PL Hardware IP & Low-Level Drivers** | [`int8-matmul-accelerator`](https://github.com/VuDaiDuong-325/int8-matmul-accelerator) | Verilog-2001 RTL core (`16x16` OS Systolic Array + `64-MAC` Streaming GEMV, L2 Tiling AGU, Shared Requant, v3.1 AXI-Lite), 5 SystemVerilog testbenches (`77` tests), Vivado 2025.2 Block Design + `create_project.tcl`, and Linux NPU drivers. |
| **Target Model Baseline (GitHub)** | [`tranquangchung/Audio_Speech_Conversation`](https://github.com/tranquangchung/Audio_Speech_Conversation) | Upstream Qwen2-Audio Dialogue architecture, baseline inference scripts, and the 14 original audio test queries (`01.wav`–`14.wav`). |
| **Model Checkpoint (Hugging Face)** | [`tranquangchung/qwen2-audio-dialogue`](https://huggingface.co/tranquangchung/qwen2-audio-dialogue) | Fine-tuned Qwen2-Audio Dialogue checkpoint (32-layer Whisper-large Audio Tower + Projector + 24-layer Qwen2-0.5B, `~5.1 GB` FP32). |
| **Quantization & Verification Analysis (Kaggle)** | [`duynguynngphng/qwen2-analysis`](https://www.kaggle.com/code/duynguynngphng/qwen2-analysis) | Detailed analysis of INT8 quantization error, activation/weight distributions, and accuracy verification on Qwen2-Audio. |

### 2. Audio Evaluation Datasets & Licenses (`LLM_Question/*.wav`)
The 20 audio test files (`16 kHz`, mono, `16-bit PCM`) in [`model_and_dataset/LLM_Question/`](model_and_dataset/LLM_Question/) consist of 14 in-domain samples (`01.wav`–`14.wav` from `tranquangchung/Audio_Speech_Conversation`) and 6 Out-of-Distribution (OOD) samples (`15`–`20`) curated from open datasets:

* **`gpt-omni/VoiceAssistant-400K` (Mini-Omni)** — *Samples `15_voiceassistant.wav` to `17_voiceassistant.wav`*:
  * **Source:** [Hugging Face Dataset](https://huggingface.co/datasets/gpt-omni/VoiceAssistant-400K) | [GitHub (`gpt-omni/mini-omni`)](https://github.com/gpt-omni/mini-omni)
  * **License:** **Apache License 2.0 (`apache-2.0`)** — Permits free use, modification (resampling to 16 kHz, 1-ch, 16-bit PCM), and public redistribution with attribution.
* **`AudioLLMs/alpaca_audio_test` (AudioBench)** — *Samples `18_alpacaaudio.wav` to `20_alpacaaudio.wav`*:
  * **Source:** [Hugging Face Dataset](https://huggingface.co/datasets/AudioLLMs/alpaca_audio_test) | [GitHub (`AudioLLMs/AudioBench`)](https://github.com/AudioLLMs/AudioBench) | [Upstream (`tatsu-lab/alpaca`)](https://huggingface.co/datasets/tatsu-lab/alpaca)
  * **License:** **Apache License 2.0** (*AudioBench framework*) & **CC BY-NC 4.0** (*Stanford Alpaca*) — Permits modification and public redistribution for academic and non-commercial research.

---

*Project by:*
* **Nguyen Dang Phuong Duy** - [DuyNDP](https://github.com/DuyNDP)
* **Vu Dai Duong** - [VuDaiDuong_325](https://github.com/VuDaiDuong-325)
