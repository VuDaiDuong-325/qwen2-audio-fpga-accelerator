# Qwen2-Audio Dialogue FPGA Accelerator (Xilinx Kria KR260)

An **End-to-End Speech-to-Speech Hardware/Software Co-Design** accelerating the multimodal **Qwen2-Audio Dialogue** model (32-layer Whisper-large Audio Encoder + Audio Projector + 24-layer Qwen2-0.5B LLM + Neural Piper TTS) on the **AMD/Xilinx Kria KR260 (Zynq UltraScale+ MPSoC)** platform.

---

## I. Overview

This repository provides a complete edge Speech-to-Speech (`WAV -> Text -> WAV`) inference pipeline on the Kria KR260, partitioning execution across the **ARM Cortex-A53 Processing System (PS)** and a custom **200 MHz $16 \times 16$ INT8 GEMM Accelerator in Programmable Logic (PL)**:

```mermaid
flowchart LR
    A["Input Audio (.wav)\n16kHz, 1-ch PCM"] --> B["PS: Log-Mel & Conv1d\n(ARM Cortex-A53 NEON)"]
    C["PL + PS: 32-Layer Whisper Encoder\n(PL 16x16 INT8 GEMM @ 200MHz\nMax-M=256 + Ping-Pong CMA)"]
    B --> C
    C --> D["PL + PS: Audio Projector\n(AvgPool + LayerNorm + GEMM)"]
    D --> E["PL + PS: 24-Layer Qwen2-0.5B LLM\n(Persistent --serve | Prefill & Decode\nSpeculative Decode k=8 | --stream-text)"]
    E --> F["Generated Text Response\n(100% Bit-True PS+PL vs PS\n90.69% TF Top-1 / 99.79% Top-5 vs FP32)"]
    F --> G["PS: Persistent Piper TTS\n(Sentence Streaming & Sequential\nOutput .wav @ 22.05kHz, RTF 0.562)"]
```

### Key System Capabilities
* **Accuracy-Preserving Quantization (`INT8 P1.5` + Single-Pass 3-Digit Outlier Fallback):** Combines offline **SmoothQuant** migration, symmetric **Per-Channel INT8** weight quantization, static activation quantization (`margin = 1.5`), and a single-pass **base-128 3-digit INT8 decomposition** for massive activation outliers (`1.356%` of rows), preserving FP32 semantic accuracy without retraining.
* **Persistent Daemon (`--serve`), Ping-Pong CMA & Large-Tile Batching (`--max-m 256`):** Pins all 24 LLM layers and `lm_head` weights (`~475 MB`) into physically contiguous **CMA memory (`/dev/dma_heap/reserved`)** once (`0.00 s` reload on subsequent utterances), overlaps Encoder weight staging (`memcpy + dc cvac`) with PL compute via dual ping-pong CMA slots (`0.42 s/wav` transfer, `1.7%` of runtime), and aligns Encoder tiles to RTL `M_BLK=256` (`-82%` PL launches).
* **Sentence-Level Streaming S2S & Core Isolation (`--stream`, `--stream-text`, `--pin-cores`):** Streams BPE-decoded sentences directly from C++ Decode to a concurrent persistent Piper ONNX session (`--json-input`, `en_US-lessac-medium.onnx`) using CPU core affinity pinning (`LLM: cores 0,1 | TTS: cores 2,3`) and non-busy-wait PL polling (`--poll-us`), hiding TTS latency behind PL Decode and cutting Time-to-First-Audio (TTFA).
* **Greedy-Exact Speculative Decoding (`--spec-k 8`) & NEON PS Kernels:** Verifies prompt-lookup draft tokens in parallel (`M <= 16`) with 100% bit-exact greedy equivalence, while parallelizing `Log-Mel`, `LayerNorm`, `RMSNorm`, `RoPE`, `GELU LUT`, `SiLU`, `Softmax`, and `KV-Cache Quantization` across ARMv8 NEON SIMD with zero heap allocation in the decode loop.
* **200 MHz PL Systolic Array Acceleration:** Offloads all 41 dense matrix multiplications across the Audio Encoder, Projector, and Qwen2 LLM to the $16 \times 16$ Output-Stationary INT8 GEMM core in PL (peak **102.4 GOPS**) within a **3.652 W** total chip power envelope.

---

## II. Final Results

### 1. Hardware Acceleration, Bit-True Verification & Speech-to-Speech Latency on Kria KR260
Evaluated across the 20-query audio benchmark suite (`1,451` generated tokens) comparing **Mode 1 (`100% PS` — 4-thread ARM Cortex-A53 NEON)** against **Mode 2 (`PS + PL` — Persistent `--serve` + 200 MHz FPGA Accelerator + Persistent Piper TTS)**:

| Evaluation Metric | Mode 1: `100% PS` (CPU) | Mode 2: `PS + PL` (FPGA `v2`) | Speedup / Outcome |
| :--- | :---: | :---: | :---: |
| **Output Equivalence (`PS + PL` vs. `100% PS`)** | Baseline | **100% Bit-True** | `WordSim = 100%`, `WER = 0.00%` (20/20 files) |
| **Total LLM Inference Time (20 `.wav` files)** | `6,435.94 s` | **`510.73 s`** | **`12.60x` faster** (overall steady-state) |
| **Average LLM Latency per `.wav` Query** | `321.80 s / wav` | **`25.54 s / wav`** | **Peak `22.06x` speedup** (`7.52 s` on `11.wav`) |
| **Phase 1: Audio Encoder (32-layer Whisper)** | `188.58 s / wav` | **`7.53 s / wav`** | **`25.02x` faster** (`-82%` PL passes via `max_m=256`) |
| **Phase 2: LLM Prefill (24-layer Qwen2)** | `82.92 s / wav` | **`2.41 s / wav`** | **`34.45x` faster** |
| **Phase 3: LLM Decode (`M = 1`, `spec_k = 8`)** | `1.46 tokens/s` | **`4.72 tokens/s`** | **`3.25x` faster** (peak `5.05 tok/s`; `10/56` spec accepted) |
| **PS↔PL Data Transfer & Cache (`M2 Xfer`)** | `0.00 s` | **`0.42 s / wav`** | Only **`1.7%`** of Mode 2 (`72.7%` PL Compute / `25.6%` PS) |
| **Phase 4: Persistent Piper TTS (`Text -> .wav`)** | — | **`11.77 s / wav`** | **`RTF = 0.562`** (`20.96 s` avg audio, `22.05 kHz` PCM) |
| **Full Speech-to-Speech Latency (`M2 + TTS`)** | — | **`37.31 s / wav`** | **`8.87 s`** total `.wav -> .wav` on `11.wav` |
| **Sustained PL GEMM Throughput** | `~2.1 – 7.6 GOPS` | **`101.29 GOPS`** | **`98.9%`** of theoretical peak (`102.4 GOPS`) |
| **Total Chip Power & Energy Efficiency** | — | **`3.652 W`** | **`28.0 GOPS / W`** (LUT `19.4%`, DSP `25.6%`, BRAM `66.3%`) |

*(One-time Cold-Start overhead excluded from steady-state: Mode 2 CMA Init `--serve` `2.77 s`, Encoder Page-Cache Warm-up `9.53 s`, Persistent Piper ONNX Init `3.74 s`).*

<p align="center">
  <img src="results_and_evaluation/evaluation_reports/figures/fig1_e2e_speedup_20wavs.png" alt="End-to-End Speedup across 20 WAVs" width="100%">
</p>

<p align="center">
  <img src="results_and_evaluation/evaluation_reports/figures/fig2_phase_and_runtime_breakdown.png" alt="Phase Speedup and Runtime Breakdown" width="100%">
</p>

---

### 2. Model Quality: `KR260 INT8 P1.5` vs. `PyTorch FP32 / BF16`
End-to-end numerical and semantic comparison between hardware-generated responses on **Kria KR260 (`INT8 P1.5`)** and the unquantized **`PyTorch FP32 / BF16`** baseline on GPU:

| Evaluation Benchmark | Metric | `KR260 INT8` Result | Comparison vs. `FP32` / `BF16` |
| :--- | :--- | :---: | :--- |
| **20-Query Dialogue Suite** *(1,428 tokens)* | Teacher-Forced **Top-1 / Top-5 Agreement** | **`90.69%` / `99.79%`** | 17/20 queries achieve `100.00%` Top-5 agreement |
| **6 Unseen OOD Queries** *(426 tokens)* | Teacher-Forced **Top-1 / Top-5 Agreement** | **`93.90%` / `100.00%`** | **`91.57%` Semantic Cosine Similarity** (near `BF16` at `96.56%`) |
| **50 Calibration Audio Clips** *(3,410 tokens)* | Teacher-Forced **Top-1 Agreement & KL Div** | **`91.96%`** (`KL = 0.0248`) | **`0.0 / 1000`** catastrophic token flips |
| **150-Question OOD Audio Quiz** | Multiple-Choice **Accuracy** | **`107 / 150` (`71.3%`)** | **Identical to `BF16` (`71.3%`)**, statistically indistinguishable from `FP32` (`74.0%`, McNemar $p = 0.344$) |

<p align="center">
  <img src="results_and_evaluation/evaluation_reports/figures/fig3_fp32_vs_kr260_accuracy.png" alt="Accuracy Comparison FP32 vs KR260 INT8" width="100%">
</p>

<p align="center">
  <img src="results_and_evaluation/evaluation_reports/figures/fig4_roofline_and_gemm_gops.png" alt="Roofline and GEMM GOPS" width="49%">
  <img src="results_and_evaluation/evaluation_reports/figures/fig5_fpga_resource_and_power.png" alt="FPGA Resource and Power" width="49%">
</p>

*(Complete per-query benchmark tables and logs are available in [`BENCHMARK_20WAVS_EVALUATION.md`](results_and_evaluation/evaluation_reports/BENCHMARK_20WAVS_EVALUATION.md) and [`FP32_VS_KR260_INT8_EVALUATION.md`](results_and_evaluation/evaluation_reports/FP32_VS_KR260_INT8_EVALUATION.md)).*

---

## III. Project Structure

```text
qwen2-audio-fpga-accelerator/
├── LICENSE
├── README.md
├── kr260_runtime/
│   ├── src/                       # Multi-threaded C++ inference engine (--serve, --stream-text, spec-k) & GEMM runner
│   ├── microbenchmarks/           # On-board PS NEON & M-scaling hardware benchmarks
│   └── scripts/                   # Streaming S2S pipeline (run_s2s.py), PS vs. PL benchmark & board scripts
├── model_and_dataset/
│   └── LLM_Question/              # 20 evaluation audio queries (16 kHz mono PCM) & baseline script
├── quantization_notebooks/
│   ├── export_and_sim/            # INT8 P1.5 weight export (pkg_v1) & bit-accurate Python simulator
│   └── quality_evaluation/        # 50-clip calibration, 150-quiz OOD & KR260 vs. FP32 notebooks
└── results_and_evaluation/
    ├── evaluation_reports/        # Evaluation tables, plot generator & publication figures (figures/)
    └── tts_output_wavs/           # 20 synthesized Speech-to-Speech output audio files (*_pl_answer.wav)
```

---

## IV. Sources & Dataset Licenses

### 1. Hardware IP, Model Baseline & Analysis Links
| Component | Resource / Link | Description |
| :--- | :--- | :--- |
| **PL Hardware IP & Low-Level Drivers** | [`int8-matmul-accelerator`](https://github.com/VuDaiDuong-325/int8-matmul-accelerator) | Verilog RTL core (`16x16` Systolic Array, L2 Tiling AGU, Per-Channel Requant), SystemVerilog verification suite, Vivado Block Design, and Linux NPU drivers. |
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
