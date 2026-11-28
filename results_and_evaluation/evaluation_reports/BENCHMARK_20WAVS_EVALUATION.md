# Mode 1 (100% PS) vs. Mode 2 (PS + PL GEMM Accelerator + Persistent Piper TTS) Benchmark Results on Xilinx Kria KR260

* **Target Platform:** Xilinx Kria KR260 Robotics Starter Kit (Zynq UltraScale+ MPSoC `XCK26-SFVC784-2LV-C`)
* **Processing System (PS):** Quad-Core ARM Cortex-A53 @ 1.33 GHz (4 threads, ARMv8 NEON SIMD)
* **Programmable Logic (PL):** `16×16` Output-Stationary INT8 GEMM Accelerator @ **200 MHz** (`102.4 GOPS` peak, `3.652 W` total chip power)
* **Model:** `tranquangchung/qwen2-audio-dialogue` (32-layer Whisper Audio Encoder + Audio Projector + 24-layer Qwen2-0.5B LLM, quantized to **INT8 P1.5**)
* **TTS Engine (Speech-to-Speech):** Persistent Piper Neural TTS (`en_US-lessac-medium.onnx`, `--json-input`, `22,050 Hz` 16-bit mono PCM output in [`../tts_output_wavs/`](../tts_output_wavs/))
* **Dataset:** **20 `.wav` files** (`16 kHz`, mono) — 14 in-domain queries (`01.wav`–`14.wav`) and 6 Out-of-Distribution (OOD) queries (`15_voiceassistant.wav`–`20_alpacaaudio.wav`)

---

## 1. Aggregate Performance & Speech-to-Speech Summary

| Evaluation Metric (20 WAVs, `1,451` tokens) | Mode 1: `100% PS` (4-Core ARM A53) | Mode 2: `PS + PL` (KR260 GEMM @ 200 MHz) | Improvement / Speedup |
| :--- | :---: | :---: | :---: |
| **Bit-True Output Match (`PS + PL` vs. `100% PS`)** | Baseline (`100%`) | **`100.00%`** (`0.00%` WER, `tok_diff = 0`) | **100% Bit-Exact on 20/20 files** |
| **Log-Mel Spectrogram (20 WAVs)** | `3.30 s` (`0.165 s/wav`) | **`3.27 s`** (`0.164 s/wav`) | NEON + 4-thread parallelized |
| **Audio Encoder (32-layer Whisper, 20 WAVs)** | `3,771.56 s` (`188.58 s/wav`) | **`154.86 s`** (`7.74 s/wav`) | **`24.35x` faster** (`25.13x` on OOD) |
| **LLM Prefill (24-layer Qwen2, 20 WAVs)** | `1,658.42 s` (`82.92 s/wav`) | **`48.51 s`** (`2.43 s/wav`) | **`34.19x` faster** |
| **LLM Decode (`1,451` tokens, `M = 1`)** | `999.18 s` (`1.46 tok/s`) | **`309.28 s`** (`4.72 tok/s`) | **`3.23x` faster** (peak `5.05 tok/s` on `11.wav`) |
| **Total LLM Inference Time (20 WAVs)** | **`6,432.46 s`** (`321.62 s/wav`) | **`515.92 s`** (`25.80 s/wav`) | **`12.47x` faster** (In-domain `13.17x`, OOD `10.45x`) |
| **Peak Single-Query Speedup (`11.wav`, 10 tokens)** | `167.62 s` | **`8.04 s`** | **`20.85x` faster** |
| **Mode 2 Breakdown: PL Compute / PS Ops / DMA Xfer** | `0% / 100% / 0%` | **`370.01 s` (`71.7%`) / `129.23 s` (`25.0%`) / `16.69 s` (`3.2%`)** | Avg DMA & Cache overhead: **`0.83 s/wav`** |
| **One-Time Cold-Start Overhead (Excluded from Steady-State)** | — | `Mode 2 Warm-up: 9.40 s` \| `TTS Init: 3.32 s` | Pre-warms Page Cache/CMA & loads ONNX once |
| **Persistent Piper TTS Synthesis (20 WAVs)** | — | **`232.38 s`** (`11.62 s/wav`) | **`RTF = 0.561`** (`414.23 s` total synthesized audio) |
| **Full Speech-to-Speech Latency (`Mode 2 + TTS`)** | — | **`748.30 s`** (**`37.42 s/wav`**) | **`9.43 s`** end-to-end `.wav -> .wav` on `11.wav` |

---

## 2. Per-WAV Speech-to-Speech & Hardware Breakdown Table

| Audio Query | Tokens | Mode 1 Total (`s`) | Mode 2 Total (`s`) | Mode 2 Enc / Pre / Dec (`s`) | Mode 2 PS Ops (`s`) | Mode 2 Xfer (`s`) | Speedup (`M1/M2`) | Piper TTS (`s`) | Output Audio (`s`) | TTS `RTF` | Full S2S (`M2+TTS`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01.wav` | 86 | `381.23` | `30.41` | `9.1 / 2.8 / 18.3` | `7.64` | `0.90` | `12.54x` | `13.13` | `23.30` | `0.56` | `43.54 s` |
| `02.wav` | 98 | `413.75` | `34.14` | `10.0 / 3.0 / 20.9` | `8.48` | `0.95` | `12.12x` | `16.38` | `29.48` | `0.56` | `50.52 s` |
| `03.wav` | 64 | `264.76` | `21.81` | `6.1 / 2.1 / 13.6` | `5.00` | `0.77` | `12.14x` | `9.80` | `17.17` | `0.57` | `31.61 s` |
| `04.wav` | 69 | `339.14` | `25.61` | `8.2 / 2.5 / 14.7` | `6.69` | `0.85` | `13.24x` | `10.94` | `19.85` | `0.55` | `36.55 s` |
| `05.wav` | 63 | `258.55` | `21.42` | `5.9 / 2.0 / 13.4` | `4.86` | `0.77` | `12.07x` | `9.38` | `16.59` | `0.57` | `30.80 s` |
| `06.wav` | 134 | `409.96` | `40.66` | `9.1 / 2.8 / 28.6` | `8.14` | `0.95` | `10.08x` | `23.34` | `40.38` | `0.58` | `64.00 s` |
| `07.wav` | 67 | `429.07` | `28.98` | `11.3 / 3.3 / 14.2` | `9.20` | `0.93` | `14.81x` | `10.27` | `18.92` | `0.54` | `39.25 s` |
| `08.wav` | 76 | `395.64` | `29.39` | `10.1 / 3.0 / 16.2` | `8.26` | `0.91` | `13.46x` | `11.69` | `20.70` | `0.56` | `41.08 s` |
| `09.wav` | 75 | `329.45` | `26.51` | `7.8 / 2.5 / 16.0` | `6.50` | `0.85` | `12.43x` | `13.32` | `23.25` | `0.57` | `39.83 s` |
| `10.wav` | 96 | `401.16` | `33.28` | `9.7 / 2.9 / 20.4` | `8.17` | `0.93` | `12.05x` | `13.65` | `24.41` | `0.56` | `46.93 s` |
| **`11.wav`** | **10** | **`167.62`** | **`8.04`** | **`4.3 / 1.6 / 2.0`** | **`3.13`** | **`0.64`** | **`20.85x`** | **`1.39`** | **`2.52`** | **`0.55`** | **`9.43 s`** |
| `12.wav` | 59 | `451.88` | `28.61` | `12.4 / 3.4 / 12.6` | `9.92` | `0.98` | `15.79x` | `9.08` | `16.01` | `0.57` | `37.69 s` |
| `13.wav` | 25 | `256.99` | `13.99` | `6.5 / 2.1 / 5.2` | `4.96` | `0.74` | `18.37x` | `2.92` | `5.26` | `0.56` | `16.91 s` |
| `14.wav` | 97 | `547.91` | `40.45` | `15.3 / 4.1 / 20.8` | `12.87` | `1.11` | `13.55x` | `14.75` | `26.57` | `0.56` | `55.20 s` |
| `15_voiceassistant.wav` | 62 | `193.92` | `18.84` | `4.0 / 1.6 / 13.2` | `3.52` | `0.69` | `10.29x` | `11.29` | `19.97` | `0.57` | `30.13 s` |
| `16_voiceassistant.wav` | 46 | `207.08` | `16.25` | `4.7 / 1.7 / 9.7` | `3.80` | `0.70` | `12.74x` | `8.66` | `15.70` | `0.55` | `24.91 s` |
| `17_voiceassistant.wav` | 46 | `190.93` | `15.61` | `4.2 / 1.6 / 9.8` | `3.50` | `0.68` | `12.23x` | `7.05` | `12.80` | `0.55` | `22.66 s` |
| `18_alpacaaudio.wav` | 127 | `241.24` | `33.02` | `4.0 / 1.5 / 27.4` | `4.22` | `0.77` | `7.31x` | `21.25` | `37.97` | `0.56` | `54.27 s` |
| `19_alpacaaudio.wav` | 117 | `270.15` | `32.04` | `4.9 / 1.7 / 25.3` | `4.82` | `0.80` | `8.43x` | `19.53` | `35.25` | `0.55` | `51.57 s` |
| `20_alpacaaudio.wav` | 34 | `282.03` | `16.86` | `7.2 / 2.4 / 7.2` | `5.56` | `0.77` | `16.73x` | `4.55` | `8.13` | `0.56` | `21.41 s` |
| **Total / Average** | **1,451** | **`6,432.46`** | **`515.92`** | **`154.9 / 48.5 / 309.3`** | **`129.23`** | **`0.83`** | **`12.47x`** | **`11.62 s/wav`** | **`20.71 s/wav`** | **`0.561`** | **`37.42 s/wav`** |

---

## 3. On-Board Console Output Log (`benchmark_ps_vs_pl.py --tts piper`)

```text
Running benchmark on 20 WAV files | Mode 1: 100% PS (soft) | Mode 2: PS + PL (npu)
Parameters: max_new=200, threads=4

[Step 1/2] Running Mode 1: 100% PS (C++ INT8 SoftBackend on ARM CPU)...
[Mode 1: 100% PS] [1/20] 01.wav DONE in 381.47s | 86 tokens | 1.48 tok/s | total 381.23s
[Mode 1: 100% PS] [2/20] 02.wav DONE in 414.00s | 98 tokens | 1.46 tok/s | total 413.75s
[Mode 1: 100% PS] [3/20] 03.wav DONE in 265.00s | 64 tokens | 1.48 tok/s | total 264.76s
[Mode 1: 100% PS] [4/20] 04.wav DONE in 339.38s | 69 tokens | 1.46 tok/s | total 339.14s
[Mode 1: 100% PS] [5/20] 05.wav DONE in 258.78s | 63 tokens | 1.46 tok/s | total 258.55s
[Mode 1: 100% PS] [6/20] 06.wav DONE in 410.22s | 134 tokens | 1.47 tok/s | total 409.96s
[Mode 1: 100% PS] [7/20] 07.wav DONE in 429.31s | 67 tokens | 1.48 tok/s | total 429.07s
[Mode 1: 100% PS] [8/20] 08.wav DONE in 395.89s | 76 tokens | 1.48 tok/s | total 395.64s
[Mode 1: 100% PS] [9/20] 09.wav DONE in 329.70s | 75 tokens | 1.44 tok/s | total 329.45s
[Mode 1: 100% PS] [10/20] 10.wav DONE in 401.40s | 96 tokens | 1.47 tok/s | total 401.16s
[Mode 1: 100% PS] [11/20] 11.wav DONE in 167.85s | 10 tokens | 1.55 tok/s | total 167.62s
[Mode 1: 100% PS] [12/20] 12.wav DONE in 452.12s | 59 tokens | 1.48 tok/s | total 451.88s
[Mode 1: 100% PS] [13/20] 13.wav DONE in 257.23s | 25 tokens | 1.50 tok/s | total 256.99s
[Mode 1: 100% PS] [14/20] 14.wav DONE in 548.16s | 97 tokens | 1.47 tok/s | total 547.91s
[Mode 1: 100% PS] [15/20] 15_voiceassistant.wav DONE in 194.16s | 62 tokens | 1.44 tok/s | total 193.92s
[Mode 1: 100% PS] [16/20] 16_voiceassistant.wav DONE in 207.31s | 46 tokens | 1.46 tok/s | total 207.08s
[Mode 1: 100% PS] [17/20] 17_voiceassistant.wav DONE in 191.16s | 46 tokens | 1.44 tok/s | total 190.93s
[Mode 1: 100% PS] [18/20] 18_alpacaaudio.wav DONE in 241.48s | 127 tokens | 1.39 tok/s | total 241.24s
[Mode 1: 100% PS] [19/20] 19_alpacaaudio.wav DONE in 270.39s | 117 tokens | 1.37 tok/s | total 270.15s
[Mode 1: 100% PS] [20/20] 20_alpacaaudio.wav DONE in 282.27s | 34 tokens | 1.47 tok/s | total 282.03s

[Warm-up] Pre-warming Mode 2 (PS + PL) Page Cache & CMA on 11.wav (max_new=5)...
[Warm-up DONE] Cold-Start warmup completed in 9.40s (excluded from Steady-State metrics)

[Step 2/2] Running Mode 2: PS + PL (INT8 GEMM Accelerator on KR260)...
[Mode 2: PS + PL] [1/20] 01.wav DONE in 33.48s | 86 tokens | 4.70 tok/s | total 30.41s
[Mode 2: PS + PL] [2/20] 02.wav DONE in 37.21s | 98 tokens | 4.69 tok/s | total 34.14s
[Mode 2: PS + PL] [3/20] 03.wav DONE in 24.78s | 64 tokens | 4.72 tok/s | total 21.81s
[Mode 2: PS + PL] [4/20] 04.wav DONE in 28.69s | 69 tokens | 4.69 tok/s | total 25.61s
[Mode 2: PS + PL] [5/20] 05.wav DONE in 24.49s | 63 tokens | 4.71 tok/s | total 21.42s
[Mode 2: PS + PL] [6/20] 06.wav DONE in 43.74s | 134 tokens | 4.68 tok/s | total 40.66s
[Mode 2: PS + PL] [7/20] 07.wav DONE in 32.04s | 67 tokens | 4.71 tok/s | total 28.98s
[Mode 2: PS + PL] [8/20] 08.wav DONE in 32.06s | 76 tokens | 4.70 tok/s | total 29.39s
[Mode 2: PS + PL] [9/20] 09.wav DONE in 29.18s | 75 tokens | 4.68 tok/s | total 26.51s
[Mode 2: PS + PL] [10/20] 10.wav DONE in 35.95s | 96 tokens | 4.69 tok/s | total 33.28s
[Mode 2: PS + PL] [11/20] 11.wav DONE in 10.69s | 10 tokens | 5.05 tok/s | total 8.04s
[Mode 2: PS + PL] [12/20] 12.wav DONE in 31.28s | 59 tokens | 4.70 tok/s | total 28.61s
[Mode 2: PS + PL] [13/20] 13.wav DONE in 16.56s | 25 tokens | 4.82 tok/s | total 13.99s
[Mode 2: PS + PL] [14/20] 14.wav DONE in 43.13s | 97 tokens | 4.67 tok/s | total 40.45s
[Mode 2: PS + PL] [15/20] 15_voiceassistant.wav DONE in 21.31s | 62 tokens | 4.71 tok/s | total 18.84s
[Mode 2: PS + PL] [16/20] 16_voiceassistant.wav DONE in 18.72s | 46 tokens | 4.74 tok/s | total 16.25s
[Mode 2: PS + PL] [17/20] 17_voiceassistant.wav DONE in 18.08s | 46 tokens | 4.72 tok/s | total 15.61s
[Mode 2: PS + PL] [18/20] 18_alpacaaudio.wav DONE in 35.50s | 127 tokens | 4.64 tok/s | total 33.02s
[Mode 2: PS + PL] [19/20] 19_alpacaaudio.wav DONE in 34.52s | 117 tokens | 4.62 tok/s | total 32.04s
[Mode 2: PS + PL] [20/20] 20_alpacaaudio.wav DONE in 19.53s | 34 tokens | 4.75 tok/s | total 16.86s

[Step 3/3] Synthesizing Mode 2 answers to WAV (TTS=piper)...
  [TTS Init] Loaded Piper ONNX (en_US-lessac-medium.onnx) ONCE in 3.32s (Cold-Start, persistent --json-input)
  [TTS 1/20] 01_pl_answer.wav (piper | 13.13s | audio 23.30s | RTF 0.56 | 1003.6 KB)
  [TTS 2/20] 02_pl_answer.wav (piper | 16.38s | audio 29.48s | RTF 0.56 | 1269.8 KB)
  [TTS 3/20] 03_pl_answer.wav (piper | 9.80s | audio 17.17s | RTF 0.57 | 739.4 KB)
  [TTS 4/20] 04_pl_answer.wav (piper | 10.94s | audio 19.85s | RTF 0.55 | 855.0 KB)
  [TTS 5/20] 05_pl_answer.wav (piper | 9.38s | audio 16.59s | RTF 0.57 | 714.4 KB)
  [TTS 6/20] 06_pl_answer.wav (piper | 23.34s | audio 40.38s | RTF 0.58 | 1739.1 KB)
  [TTS 7/20] 07_pl_answer.wav (piper | 10.27s | audio 18.92s | RTF 0.54 | 814.7 KB)
  [TTS 8/20] 08_pl_answer.wav (piper | 11.69s | audio 20.70s | RTF 0.56 | 891.5 KB)
  [TTS 9/20] 09_pl_answer.wav (piper | 13.32s | audio 23.25s | RTF 0.57 | 1001.4 KB)
  [TTS 10/20] 10_pl_answer.wav (piper | 13.65s | audio 24.41s | RTF 0.56 | 1051.1 KB)
  [TTS 11/20] 11_pl_answer.wav (piper | 1.39s | audio 2.52s | RTF 0.55 | 108.7 KB)
  [TTS 12/20] 12_pl_answer.wav (piper | 9.08s | audio 16.01s | RTF 0.57 | 689.4 KB)
  [TTS 13/20] 13_pl_answer.wav (piper | 2.92s | audio 5.26s | RTF 0.56 | 226.7 KB)
  [TTS 14/20] 14_pl_answer.wav (piper | 14.75s | audio 26.57s | RTF 0.56 | 1144.5 KB)
  [TTS 15/20] 15_voiceassistant_pl_answer.wav (piper | 11.29s | audio 19.97s | RTF 0.57 | 859.9 KB)
  [TTS 16/20] 16_voiceassistant_pl_answer.wav (piper | 8.66s | audio 15.70s | RTF 0.55 | 676.4 KB)
  [TTS 17/20] 17_voiceassistant_pl_answer.wav (piper | 7.05s | audio 12.80s | RTF 0.55 | 551.4 KB)
  [TTS 18/20] 18_alpacaaudio_pl_answer.wav (piper | 21.25s | audio 37.97s | RTF 0.56 | 1635.2 KB)
  [TTS 19/20] 19_alpacaaudio_pl_answer.wav (piper | 19.53s | audio 35.25s | RTF 0.55 | 1518.2 KB)
  [TTS 20/20] 20_alpacaaudio_pl_answer.wav (piper | 4.55s | audio 8.13s | RTF 0.56 | 350.2 KB)

==========================================================================================================================================================
BENCHMARK & DEVIATION COMPARISON TABLE: MODE 1 (100% PS) vs MODE 2 (PS + PL)
==========================================================================================================================================================
WAV                    | M1 Load M2 Load | M2 Xfer |  M1 Proc M2 Proc |    M1 Enc/Pre/Dec |    M2 Enc/Pre/Dec | M1 Tok/s M2 Tok/s |   M1 Tot  M2 Tot | Speedup | WordSim    WER
-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
01.wav                 |   0.13s   2.93s |   0.90s |  381.23s  29.51s |   224.8/98.0/58.2 |      9.1/2.8/18.3 |     1.48     4.70 |  381.23s  30.41s |  12.54x |  100.0%   0.0%
02.wav                 |   0.13s   2.93s |   0.95s |  413.75s  33.19s |  243.6/102.9/67.0 |     10.0/3.0/20.9 |     1.46     4.69 |  413.75s  34.14s |  12.12x |  100.0%   0.0%
03.wav                 |   0.13s   2.83s |   0.77s |  264.76s  21.04s |   151.6/69.7/43.3 |      6.1/2.1/13.6 |     1.48     4.72 |  264.76s  21.81s |  12.14x |  100.0%   0.0%
04.wav                 |   0.13s   2.93s |   0.85s |  339.14s  24.76s |   203.6/88.1/47.4 |      8.2/2.5/14.7 |     1.46     4.69 |  339.14s  25.61s |  13.24x |  100.0%   0.0%
05.wav                 |   0.13s   2.93s |   0.77s |  258.55s  20.65s |   147.4/68.0/43.0 |      5.9/2.0/13.4 |     1.46     4.71 |  258.55s  21.42s |  12.07x |  100.0%   0.0%
06.wav                 |   0.13s   2.93s |   0.95s |  409.96s  39.71s |   223.6/94.9/91.3 |      9.1/2.8/28.6 |     1.47     4.68 |  409.96s  40.66s |  10.08x |  100.0%   0.0%
07.wav                 |   0.13s   2.93s |   0.93s |  429.07s  28.05s |  271.2/112.3/45.4 |     11.3/3.3/14.2 |     1.48     4.71 |  429.07s  28.98s |  14.81x |  100.0%   0.0%
08.wav                 |   0.13s   2.53s |   0.91s |  395.64s  28.48s |  242.4/101.8/51.2 |     10.1/3.0/16.2 |     1.48     4.70 |  395.64s  29.39s |  13.46x |  100.0%   0.0%
09.wav                 |   0.13s   2.53s |   0.85s |  329.45s  25.66s |   192.5/84.7/52.1 |      7.8/2.5/16.0 |     1.44     4.68 |  329.45s  26.51s |  12.43x |  100.0%   0.0%
10.wav                 |   0.13s   2.53s |   0.93s |  401.16s  32.35s |   236.2/99.4/65.4 |      9.7/2.9/20.4 |     1.47     4.69 |  401.16s  33.28s |  12.05x |  100.0%   0.0%
11.wav                 |   0.13s   2.53s |   0.64s |  167.62s   7.40s |    106.8/54.2/6.5 |       4.3/1.6/2.0 |     1.55     5.05 |  167.62s   8.04s |  20.85x |  100.0%   0.0%
12.wav                 |   0.13s   2.53s |   0.98s |  451.88s  27.63s |  292.8/118.9/39.9 |     12.4/3.4/12.6 |     1.48     4.70 |  451.88s  28.61s |  15.79x |  100.0%   0.0%
13.wav                 |   0.13s   2.43s |   0.74s |  256.99s  13.25s |   165.7/74.5/16.7 |       6.5/2.1/5.2 |     1.50     4.82 |  256.99s  13.99s |  18.37x |  100.0%   0.0%
14.wav                 |   0.14s   2.53s |   1.11s |  547.91s  39.34s |  344.1/137.4/66.1 |     15.3/4.1/20.8 |     1.47     4.67 |  547.91s  40.45s |  13.55x |  100.0%   0.0%
15_voiceassistant.wav  |   0.13s   2.33s |   0.69s |  193.92s  18.15s |    99.2/51.7/43.0 |      4.0/1.6/13.2 |     1.44     4.71 |  193.92s  18.84s |  10.29x |  100.0%   0.0%
16_voiceassistant.wav  |   0.13s   2.33s |   0.70s |  207.08s  15.55s |   117.7/57.9/31.4 |       4.7/1.7/9.7 |     1.46     4.74 |  207.08s  16.25s |  12.74x |  100.0%   0.0%
17_voiceassistant.wav  |   0.13s   2.33s |   0.68s |  190.93s  14.93s |   105.5/53.3/32.0 |       4.2/1.6/9.8 |     1.44     4.72 |  190.93s  15.61s |  12.23x |  100.0%   0.0%
18_alpacaaudio.wav     |   0.13s   2.33s |   0.77s |  241.24s  32.25s |    99.2/50.5/91.5 |      4.0/1.5/27.4 |     1.39     4.64 |  241.24s  33.02s |   7.31x |  100.0%   0.0%
19_alpacaaudio.wav     |   0.13s   2.33s |   0.80s |  270.15s  31.24s |   124.3/60.6/85.1 |      4.9/1.7/25.3 |     1.37     4.62 |  270.15s  32.04s |   8.43x |  100.0%   0.0%
20_alpacaaudio.wav     |   0.13s   2.53s |   0.77s |  282.03s  16.09s |   178.7/80.0/23.2 |       7.2/2.4/7.2 |     1.47     4.75 |  282.03s  16.86s |  16.73x |  100.0%   0.0%
-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

SUMMARY METRICS:
  Total WAV files processed       : 20
  Mode 2 Cold-Start Warm-up (1x)  : 9.40 s (excluded from Steady-State)
  Mode 1 (100% PS) Total Time     : 6432.46 s (Avg 321.62 s/wav)
  Mode 2 (PS + PL) Total Time     : 515.92 s (Avg 25.80 s/wav)
  Overall End-to-End Speedup      : 12.47x faster (PS+PL vs 100% PS)
  Avg Decode Speed (Mode 1 vs 2)  : 1.46 tok/s vs 4.72 tok/s
  Avg Mode 2 Data Transfer Time   : 0.83 s/wav
  Avg Answer Word Similarity      : 100.00%
  Avg Answer Char Similarity      : 100.00%
  Avg Word Error Rate (WER)       : 0.00%
  TTS Cold-Start Init (1-time)    : 3.32 s (Piper persistent --json-input)
  Avg TTS Steady-State Time (PS)  : 11.62 s/wav (Avg Audio 20.71 s | RTF 0.561)
  Avg Full S2S Latency (M2 + TTS) : 37.42 s/wav
```

---

## 4. Per-WAV Qualitative Q&A Verification (`Mode 1: 100% PS` vs. `Mode 2: PS + PL`)

```text
================================================================================
PER-WAV QUALITATIVE COMPARISON (MODE 1: 100% PS vs MODE 2: PS + PL)
================================================================================
-----
WAV: 01.wav
Question: If you had to live in a video game universe for a year, which one would you choose?
Answer (Mode 1 - 100% PS): That's an interesting question! Personally, I think the universe would be a very peaceful one. It wouldn't have as much conflict or violence as some other universes might have. On the other hand, if it were a chaotic universe with lots of different worlds and possibilities, that could make for a more exciting adventure. Ultimately, it depends on what kind of experiences you're looking to have while living in such a universe.
Answer (Mode 2 - PS + PL): That's an interesting question! Personally, I think the universe would be a very peaceful one. It wouldn't have as much conflict or violence as some other universes might have. On the other hand, if it were a chaotic universe with lots of different worlds and possibilities, that could make for a more exciting adventure. Ultimately, it depends on what kind of experiences you're looking to have while living in such a universe.
-----
WAV: 02.wav
Question: Would you rather be able to speak every language fluently or play every musical instrument perfectly?
Answer (Mode 1 - 100% PS): That's an interesting question! Personally, I think it would be more enjoyable to have the ability to speak every language fluently. It could make travel even more exciting because you can immerse yourself fully in each culture. On the other hand, playing all musical instruments perfectly might bring out a deeper appreciation for music and its diverse forms of expression. Both options offer unique experiences, but they also require different levels of dedication and passion. What about you? Which option appeals to you more?
Answer (Mode 2 - PS + PL): That's an interesting question! Personally, I think it would be more enjoyable to have the ability to speak every language fluently. It could make travel even more exciting because you can immerse yourself fully in each culture. On the other hand, playing all musical instruments perfectly might bring out a deeper appreciation for music and its diverse forms of expression. Both options offer unique experiences, but they also require different levels of dedication and passion. What about you? Which option appeals to you more?
-----
WAV: 03.wav
Question: If animals could talk, which species do you think would be the rudest?
Answer (Mode 1 - 100% PS): It's important to remember that animals communicate differently from humans, so it wouldn't make sense to say one species is the "ruakest." Each animal has its own unique way of expressing itself. If you're curious about how different species might interact with each other or themselves, I'd be happy to help explain!
Answer (Mode 2 - PS + PL): It's important to remember that animals communicate differently from humans, so it wouldn't make sense to say one species is the "ruakest." Each animal has its own unique way of expressing itself. If you're curious about how different species might interact with each other or themselves, I'd be happy to help explain!
-----
WAV: 04.wav
Question: If you found a suitcase with $1 million inside but no ID, would you keep it or turn it in?
Answer (Mode 1 - 100% PS): It's important to consider the ethical implications of keeping or turning someone else's property without permission. If you find a suitcase with money inside but no ID, it might be best to keep it. Doing so could be considered theft and is illegal. It’s always better to respect other people's belongings and seek legal ways to resolve any issues.
Answer (Mode 2 - PS + PL): It's important to consider the ethical implications of keeping or turning someone else's property without permission. If you find a suitcase with money inside but no ID, it might be best to keep it. Doing so could be considered theft and is illegal. It’s always better to respect other people's belongings and seek legal ways to resolve any issues.
-----
WAV: 05.wav
Question: If you were a ghost, who would you haunt and how?
Answer (Mode 1 - 100% PS): If I were a ghost, I would hunt someone who has been causing me distress or negativity. It's important to surround yourself with positive influences and those who uplift you. Harming others won't make things better for them, but finding ways to protect and support each other can create a more harmonious world.
Answer (Mode 2 - PS + PL): If I were a ghost, I would hunt someone who has been causing me distress or negativity. It's important to surround yourself with positive influences and those who uplift you. Harming others won't make things better for them, but finding ways to protect and support each other can create a more harmonious world.
-----
WAV: 06.wav
Question: Would you rather travel 100 years into the past or 100 years into the future?
Answer (Mode 1 - 100% PS): That's an interesting question! Personally, I think traveling 100 years into the past would be more exciting because it would allow me to witness some of the most significant changes that have occurred over those millennia. On the other hand, traveling 100 years into the future might feel overwhelming due to the vast distance between now and then. It could be fascinating to imagine how life might evolve or what new technologies and discoveries might emerge from such a journey. Ultimately, it comes down to personal preference: traveling through time can be thrilling for those who enjoy experiencing historical events, while traveling back in time offers a sense of adventure with possibilities that seem limitless.
Answer (Mode 2 - PS + PL): That's an interesting question! Personally, I think traveling 100 years into the past would be more exciting because it would allow me to witness some of the most significant changes that have occurred over those millennia. On the other hand, traveling 100 years into the future might feel overwhelming due to the vast distance between now and then. It could be fascinating to imagine how life might evolve or what new technologies and discoveries might emerge from such a journey. Ultimately, it comes down to personal preference: traveling through time can be thrilling for those who enjoy experiencing historical events, while traveling back in time offers a sense of adventure with possibilities that seem limitless.
-----
WAV: 07.wav
Question: If you could only eat one cuisine (Italian, Japanese, Mexican, etc.) for the rest of your life, what would it be?
Answer (Mode 1 - 100% PS): That's such an interesting question! If I could choose one cuisine to eat, it would be Italian. It has so many delicious options like pasta, pizza, and various types of seafood. Plus, the flavors can vary from mild to intense, making each bite unique. What about you? Which cuisine do you enjoy the most?
Answer (Mode 2 - PS + PL): That's such an interesting question! If I could choose one cuisine to eat, it would be Italian. It has so many delicious options like pasta, pizza, and various types of seafood. Plus, the flavors can vary from mild to intense, making each bite unique. What about you? Which cuisine do you enjoy the most?
-----
WAV: 08.wav
Question: If you were forced to participate in the Olympics, which sport would you have the best chance of not embarrassing yourself in?
Answer (Mode 1 - 100% PS): If you were forced to participate in the Olympic Games, I would choose to participate in swimming. Swimming is an exhilarating event with fast-paced races, competitive paddles, and the sense of accomplishment that comes from crossing borders. It's also a sport where you can meet new friends and learn valuable skills. Plus, it’s a great way to challenge yourself physically and mentally.
Answer (Mode 2 - PS + PL): If you were forced to participate in the Olympic Games, I would choose to participate in swimming. Swimming is an exhilarating event with fast-paced races, competitive paddles, and the sense of accomplishment that comes from crossing borders. It's also a sport where you can meet new friends and learn valuable skills. Plus, it’s a great way to challenge yourself physically and mentally.
-----
WAV: 09.wav
Question: If you could cure one disease or solve one world problem, which would you pick?
Answer (Mode 1 - 100% PS): If I could choose one disease or problem to cure or solve, I would pick global health crises like pandemics. Pandemics require immediate attention due to the vast number of people affected, the potential for widespread transmission, and the need for coordinated international efforts to control the spread of diseases. Addressing such issues would not only save lives but also help rebuild societies and economies.
Answer (Mode 2 - PS + PL): If I could choose one disease or problem to cure or solve, I would pick global health crises like pandemics. Pandemics require immediate attention due to the vast number of people affected, the potential for widespread transmission, and the need for coordinated international efforts to control the spread of diseases. Addressing such issues would not only save lives but also help rebuild societies and economies.
-----
WAV: 10.wav
Question: If you had to delete all apps from your phone except for three, which ones would you keep?
Answer (Mode 1 - 100% PS): If you want to delete all apps from your phone except for three, you would need to access the app management section of your phone. Look for an option related to "Applications" or "installed apps." Then, find the list of installed apps and select the ones you do not want to remove. This way, only those specific apps will be deleted. If you're using a specific app store like Google Play Store, make sure to follow their guidelines for uninstalling apps.
Answer (Mode 2 - PS + PL): If you want to delete all apps from your phone except for three, you would need to access the app management section of your phone. Look for an option related to "Applications" or "installed apps." Then, find the list of installed apps and select the ones you do not want to remove. This way, only those specific apps will be deleted. If you're using a specific app store like Google Play Store, make sure to follow their guidelines for uninstalling apps.
-----
WAV: 11.wav
Question: What is the capital city of Vietnam?
Answer (Mode 1 - 100% PS): The capital city of Vietnam is Hanoi.
Answer (Mode 2 - PS + PL): The capital city of Vietnam is Hanoi.
-----
WAV: 12.wav
Question: Vietnam is consistently one of the world's top two exporters of which caffeinated commodity?
Answer (Mode 1 - 100% PS): Bioturnum is indeed one of the world's top two exports of cinnamant. It's commonly used as a flavoring for various products like candies, baked goods, and even some types of beverages. Its versatility and affordability make it a significant part of global culinary choices.
Answer (Mode 2 - PS + PL): Bioturnum is indeed one of the world's top two exports of cinnamant. It's commonly used as a flavoring for various products like candies, baked goods, and even some types of beverages. Its versatility and affordability make it a significant part of global culinary choices.
-----
WAV: 13.wav
Question: What is the ancient name of Hanoi, which translates to Ascending Dragon?
Answer (Mode 1 - 100% PS): The ancient name of Hnepi is Haeno, which translates to 'acending dragon' in modern English.
Answer (Mode 2 - PS + PL): The ancient name of Hnepi is Haeno, which translates to 'acending dragon' in modern English.
-----
WAV: 14.wav
Question: In Vietnamese culture, what are the specific flowers used to decorate homes during the Tet holiday (Lunar New Year) in the North versus the South?
Answer (Mode 1 - 100% PS): During the Citadel Holiday Lunar New Year in the North, you commonly use traditional flowers like peonies, lilies, and dahlias to decorate homes. Peonies symbolize prosperity and good luck, while lilies represent purity and new beginnings. Dahlias, often referred to as "balloon flowers," are also popular for their bright colors and floral designs. These flowers are chosen because they have strong fragrances that can enhance the festive atmosphere of the holiday season.
Answer (Mode 2 - PS + PL): During the Citadel Holiday Lunar New Year in the North, you commonly use traditional flowers like peonies, lilies, and dahlias to decorate homes. Peonies symbolize prosperity and good luck, while lilies represent purity and new beginnings. Dahlias, often referred to as "balloon flowers," are also popular for their bright colors and floral designs. These flowers are chosen because they have strong fragrances that can enhance the festive atmosphere of the holiday season.
-----
WAV: 15_voiceassistant.wav
Question: What makes you different from other assistant models?
Answer (Mode 1 - 100% PS): Hello! I'm Omni, and what sets me apart is my ability to provide real-time assistance across various tasks, from answering questions to offering advice tailored to your needs. My training on advanced GPU clusters enhances my reasoning and audio-based inference capabilities, making me more efficient and effective than many other AI models.
Answer (Mode 2 - PS + PL): Hello! I'm Omni, and what sets me apart is my ability to provide real-time assistance across various tasks, from answering questions to offering advice tailored to your needs. My training on advanced GPU clusters enhances my reasoning and audio-based inference capabilities, making me more efficient and effective than many other AI models.
-----
WAV: 16_voiceassistant.wav
Question: Can you share a brief summary of your existence?
Answer (Mode 1 - 100% PS): Hello! My name is Omni, and I'm an AI voice assistant designed to help with various tasks like answering questions and providing advice. I operate using advanced algorithms and powerful computing resources, enabling me to understand and respond effectively.
Answer (Mode 2 - PS + PL): Hello! My name is Omni, and I'm an AI voice assistant designed to help with various tasks like answering questions and providing advice. I operate using advanced algorithms and powerful computing resources, enabling me to understand and respond effectively.
-----
WAV: 17_voiceassistant.wav
Question: Can you give me an introduction of yourself?
Answer (Mode 1 - 100% PS): Hello! My name is Omni, and I'm an advanced voice assistant designed to help with various tasks like answering questions and offering advice. I'm here to assist you in real time, so feel free to ask me anything!
Answer (Mode 2 - PS + PL): Hello! My name is Omni, and I'm an advanced voice assistant designed to help with various tasks like answering questions and offering advice. I'm here to assist you in real time, so feel free to ask me anything!
-----
WAV: 18_alpacaaudio.wav
Question: Tell me about the movie Star Wars.
Answer (Mode 1 - 100% PS): "Star Wars," written by George Lucas, is the original franchise created by Lucasfilm. It centers around a young farm boy named Luke Skywalker who discovers he is Darth Vader's son. The story follows his journey to become the Jedi Knight, battling various villains like the Sith Darth Vader, the Mandalorian, and the Rebel Alliance. Key themes include love, sacrifice, and the battle between good and evil. The movie also features iconic characters such as Princess Leia, Han Solo, and Obi-Wan Kenobi. Its success has had a lasting impact on popular culture and continues to be celebrated for its groundbreaking storytelling and special effects.
Answer (Mode 2 - PS + PL): "Star Wars," written by George Lucas, is the original franchise created by Lucasfilm. It centers around a young farm boy named Luke Skywalker who discovers he is Darth Vader's son. The story follows his journey to become the Jedi Knight, battling various villains like the Sith Darth Vader, the Mandalorian, and the Rebel Alliance. Key themes include love, sacrifice, and the battle between good and evil. The movie also features iconic characters such as Princess Leia, Han Solo, and Obi-Wan Kenobi. Its success has had a lasting impact on popular culture and continues to be celebrated for its groundbreaking storytelling and special effects.
-----
WAV: 19_alpacaaudio.wav
Question: Suggest ways to reduce daily water use by households.
Answer (Mode 1 - 100% PS): One effective way to reduce daily water use is by installing low-flow showerheads and faucets, which can significantly decrease the amount of water you use. Another tip is to take shorter showers and turn off the tap while brushing your teeth or washing dishes. Additionally, using a broom instead of a hose for cleaning driveways and sidewalks can save water. Fixing any leaks promptly ensures that water is not wasted throughout the day. Lastly, consider using drought-resistant plants in landscaping to minimize the need for frequent watering. These small changes can collectively make a big difference in conserving water!
Answer (Mode 2 - PS + PL): One effective way to reduce daily water use is by installing low-flow showerheads and faucets, which can significantly decrease the amount of water you use. Another tip is to take shorter showers and turn off the tap while brushing your teeth or washing dishes. Additionally, using a broom instead of a hose for cleaning driveways and sidewalks can save water. Fixing any leaks promptly ensures that water is not wasted throughout the day. Lastly, consider using drought-resistant plants in landscaping to minimize the need for frequent watering. These small changes can collectively make a big difference in conserving water!
-----
WAV: 20_alpacaaudio.wav
Question: Classify the following movie genres: comedy, action, drama.
Answer (Mode 1 - 100% PS): Comedy is a genre, Action is an activity or movie, Drama is a type of film, and Science Fiction is not a genre but a branch of entertainment.
Answer (Mode 2 - PS + PL): Comedy is a genre, Action is an activity or movie, Drama is a type of film, and Science Fiction is not a genre but a branch of entertainment.
-----
```
