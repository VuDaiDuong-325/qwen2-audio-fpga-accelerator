# Qwen2-Audio Dialogue FPGA Accelerator (Xilinx Kria KR260)

An **End-to-End Speech-to-Speech Hardware/Software Co-Design** accelerating the multimodal **Qwen2-Audio Dialogue** model (32-layer Whisper-large Audio Encoder + Audio Projector + 24-layer Qwen2-0.5B LLM + Neural Piper TTS) on the **AMD/Xilinx Kria KR260 (Zynq UltraScale+ MPSoC)** platform.

---

## I. Overview

This repository provides a complete edge Speech-to-Speech (`WAV -> Text -> WAV`) inference pipeline on the Kria KR260, partitioning execution across the **ARM Cortex-A53 Processing System (PS)** and a custom **200 MHz $16 \times 16$ INT8 GEMM Accelerator in Programmable Logic (PL)**:

```mermaid
flowchart LR
    A["Input Audio (.wav)\n16kHz, 1-ch PCM"] --> B["PS: Log-Mel & Conv1d\n(ARM Cortex-A53 NEON)"]
    C["PL + PS: 32-Layer Whisper Encoder\n(PL 16x16 INT8 GEMM @ 200MHz)"]
    B --> C
    C --> D["PL + PS: Audio Projector\n(AvgPool + LayerNorm + GEMM)"]
    D --> E["PL + PS: 24-Layer Qwen2-0.5B LLM\n(Prefill M=N_prompt | Decode M=1)"]
    E --> F["Generated Text Response\n(100% Bit-True PS+PL vs PS\n90.69% TF Top-1 / 99.79% Top-5 vs FP32)"]
    F --> G["PS: Persistent Piper TTS\n(Output .wav @ 22.05kHz, RTF 0.561)"]
```

### Key System Capabilities
* **Accuracy-Preserving Quantization (`INT8 P1.5` + 3-Digit Outlier Fallback):** Combines offline **SmoothQuant** migration, symmetric **Per-Channel INT8** weight quantization, static activation quantization (`margin = 1.5`), and a dynamic **base-128 3-digit INT8 decomposition** for massive activation outliers (`1.356%` of rows), preserving FP32 semantic accuracy without retraining.
* **Multi-Threaded C++ Runtime & Zero-Copy CMA:** Executes the full multimodal pipeline in standalone C++ on ARM64 Linux; statically pins all 24 LLM layers and `lm_head` weights in physically contiguous **CMA memory (`/dev/dma_heap/reserved`)** with user-space ARMv8 hardware cache maintenance (`dc cvac` / `dc civac`).
* **NEON-Vectorized Non-Linear PS Kernels:** Parallelizes `Log-Mel Spectrogram`, `LayerNorm`, `RMSNorm`, `RoPE`, `GELU LUT`, `SiLU`, `Attention Softmax`, and `KV-Cache Quantization` across all 4 Cortex-A53 cores using ARMv8 NEON SIMD with pre-allocated static buffers (**zero heap allocation** during token generation).
* **200 MHz PL Systolic Array Acceleration:** Offloads all 41 dense matrix multiplications across the Audio Encoder, Projector, and Qwen2 LLM to the $16 \times 16$ Output-Stationary INT8 GEMM core in PL (peak **102.4 GOPS**) within a **3.652 W** total chip power envelope.
* **Decoupled Persistent Speech-to-Speech TTS (`PiperSession`):** Synthesizes generated text responses into `22,050 Hz` mono PCM `.wav` audio on the PS using a persistent `--json-input` Piper ONNX process (`en_US-lessac-medium.onnx`), achieving a real-time factor of **`RTF = 0.561`** (`1.78x` faster than real-time) without CMA/RAM contention.

---

## II. Final Results

### 1. Hardware Acceleration, Bit-True Verification & Speech-to-Speech Latency on Kria KR260
Evaluated across the 20-query audio benchmark suite (`1,451` generated tokens) comparing **Mode 1 (`100% PS` — 4-thread ARM Cortex-A53 NEON)** against **Mode 2 (`PS + PL` — CPU + 200 MHz FPGA Accelerator + Persistent Piper TTS)**:

| Evaluation Metric | Mode 1: `100% PS` (CPU) | Mode 2: `PS + PL` (FPGA) | Speedup / Outcome |
| :--- | :---: | :---: | :---: |
| **Output Equivalence (`PS + PL` vs. `100% PS`)** | Baseline | **100% Bit-True** | `WordSim = 100%`, `WER = 0.00%` (20/20 files) |
| **Total LLM Inference Time (20 `.wav` files)** | `6,432.46 s` | **`515.92 s`** | **`12.47x` faster** (overall end-to-end) |
| **Average LLM Latency per `.wav` Query** | `321.62 s / wav` | **`25.80 s / wav`** | **Peak `20.85x` speedup** (`8.04 s` on `11.wav`) |
| **Phase 1: Audio Encoder (32-layer Whisper)** | `188.58 s / wav` | **`7.74 s / wav`** | **`24.35x` faster** (`25.13x` on OOD queries) |
| **Phase 2: LLM Prefill (24-layer Qwen2)** | `82.92 s / wav` | **`2.43 s / wav`** | **`34.19x` faster** |
| **Phase 3: LLM Decode (`M = 1` autoregressive)** | `1.46 tokens/s` | **`4.72 tokens/s`** | **`3.23x` faster** (peak `5.05 tokens/s` on `11.wav`) |
| **Phase 4: Persistent Piper TTS (`Text -> .wav`)** | — | **`11.62 s / wav`** | **`RTF = 0.561`** (`20.71 s` avg audio, `22.05 kHz` PCM) |
| **Full Speech-to-Speech Latency (`M2 + TTS`)** | — | **`37.42 s / wav`** | **`9.43 s`** total `.wav -> .wav` on `11.wav` |
| **Sustained PL GEMM Throughput** | `~2.1 – 7.6 GOPS` | **`101.29 GOPS`** | **`98.9%`** of theoretical peak (`102.4 GOPS`) |
| **Total Chip Power & Energy Efficiency** | — | **`3.652 W`** | **`28.0 GOPS / W`** (LUT `19.4%`, DSP `25.6%`, BRAM `66.3%`) |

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
│   ├── src/                       # Multi-threaded C++ inference engine & layer-level GEMM runner
│   ├── microbenchmarks/           # On-board PS NEON, M-scaling & double-buffering benchmarks
│   └── scripts/                   # End-to-end S2S pipeline (run_s2s.py), PS vs. PL benchmark & board scripts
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
