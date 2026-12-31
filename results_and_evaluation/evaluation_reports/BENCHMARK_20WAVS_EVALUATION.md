# Mode 1 (100% PS) vs. Mode 2 (PS + PL Hybrid Dual-Engine Accelerator) Benchmark Results on Xilinx Kria KR260 (`Level 3A v3.1 @ 250 MHz`)

* **Target Platform:** Xilinx Kria KR260 Robotics Starter Kit (Zynq UltraScale+ MPSoC `XCK26-SFVC784-2LV-C`)
* **Processing System (PS):** Quad-Core ARM Cortex-A53 @ 1.33 GHz (4 threads, ARMv8 NEON SIMD)
* **Programmable Logic (PL):**
  * **Baseline (`PL v6`, `0x0006_0001` @ `200 MHz`):** `16×16` Output-Stationary INT8 GEMM (`102.4 GOPS` peak, `320 DSP`, `3.652 W` on-chip).
  * **Previous Milestone (`PL Level 3`, `0x0009_0001` @ `250 MHz`):** Hybrid Dual-Engine (`16×16` OS INT8 GEMM `128.0 GOPS` + `64-MAC` Streaming GEMV over `4×HP0..HP3` `512-bit`, `34,721 LUT = 29.65%`, `385 DSP = 30.85%`, `104.5 BRAM = 72.57%`, `20 URAM = 31.25%`, `WNS = +0.003 ns`, `4.328 W` Vivado on-chip).
  * **Official Hardened Release (`PL Level 3A v3.1`, `0x0009_0002` @ `250 MHz`):** Identical bit-exact compute datapath hardened for full AMBA AXI4-Lite compliance (`B`/`R` back-pressure, 4-lane `WSTRB`, `BUSY` write/start protection, 12-bit non-aliasing address decode), S2MM DMA error propagation (`SLVERR`/`DECERR`/`INTERR` on both GEMM and GEMV64), URAM `OREG` pipelining, and `interconnect_aresetn` cleanup (`34,657 LUT = 29.59%`, `53,769 FF = 22.95%`, `385 DSP = 30.85%`, `104.5 BRAM = 72.57%`, `20 URAM = 31.25%`, `WNS = +0.026 ns`, `4.444 W` on-chip, `0` warnings at `write_bitstream`, `77/77` Vivado `xsim` tests PASS).
* **Model:** `tranquangchung/qwen2-audio-dialogue` (32-layer Whisper-large Audio Encoder + Audio Projector + 24-layer Qwen2-0.5B LLM, quantized to **INT8 P1.5**)
* **Runtime Optimizations (`SW v3.1`):** Persistent `--serve` CMA daemon (`0.00 s` weight reload after init), `madvise(MADV_DONTNEED)` page-cache reclamation, `--max-m 256` (`-82%` Encoder PL launches), Ping-Pong dual-slot CMA double buffering (`dyn[2]`), single-pass 3-digit outlier fallback, NEON `quant_kv_row`, `4×HP` striped weight sharing (`0 MB` extra CMA), Level 3B zero-RTL Encoder Attention offload (`Q×K^T`, `P×V`), and hardened `v3.1` daemon/driver checks (`HW_VERSION` validation, `DONE_UTTERANCE` enforcement, pre-flight FPGA + page-cache drop).
* **TTS Engine (Speech-to-Speech):** Persistent Piper Neural TTS (`en_US-lessac-medium.onnx`, `--json-input`, `22,050 Hz` 16-bit mono PCM output in [`../tts_output_wavs/`](../tts_output_wavs/))
* **Dataset:** **20 `.wav` files** (`16 kHz`, mono) — 14 in-domain queries (`01.wav`–`14.wav`) and 6 unseen Out-of-Distribution (OOD) queries (`15_voiceassistant.wav`–`20_alpacaaudio.wav`)
* **Generation Config:** `max_new_tokens = 200`, `threads = 4`, Greedy Decoding (`do_sample = False`)

---

## 1. End-to-End Hardware/Software Evolution Across 20 WAVs (`PL v6 → Level 1 → Level 2 → Level 3A v3.1 @ 250 MHz`)

Across all **20 spoken queries (`1,451` generated tokens)**, upgrading the FPGA architecture from single-engine `PL v6` (`200 MHz`) to the hardened **Hybrid Dual-Engine `Level 3A v3.1` (`0x0009_0002 @ 250 MHz`)** cuts total end-to-end LLM inference from **`6,424.05 s` (`107.1 min`)** on 4-core ARM Cortex-A53 down to **`212.48 s` (`3.54 min`, `10.62 s/wav`)** — achieving **`30.23x` average speedup** (**`37.15x` peak** on `11.wav`), **`20.06 tok/s` average / `21.85 tok/s` peak decode throughput** (verified at `20.01 tok/s` / `213.08 s` in the independent INA260 Phase B repeat), and **`100.00%` Bit-True output agreement (`0.00%` WER, `0` token mismatches across 6 independent runs)**.

| Metric (Full 20 WAVs Measured on KR260) | Baseline `SW v2.1 + PL v6` (`200 MHz`) | `Level 1` (`0x0007_0001`, `200 MHz`) | `Level 2 Opt 2B` (`0x0008_0001`, `200 MHz`) | `Level 3` (`0x0009_0001`, `250 MHz`) | **`Level 3A v3.1` (`0x0009_0002`, `250 MHz`) ★** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mode 1 (`100% PS`) Total / Avg** | `6,435.94 s` (`321.80 s`) | `6,463.94 s` (`323.20 s`) | `6,511.87 s` (`325.59 s`) | `6,429.65 s` (`321.48 s`) | **`6,424.05 s` (`321.20 s`)** |
| **Audio Encoder (`Mode 2`, 20 WAVs)** | `150.69 s` (`25.02x`) | `141.23 s` (`26.80x`) | `141.74 s` (`26.57x`) | `103.76 s` (`36.24x`) | **`101.38 s` (`37.13x`)** |
| **LLM Prefill (`Mode 2`, 20 WAVs)** | `48.20 s` (`34.45x`) | `46.53 s` (`35.76x`) | `46.78 s` (`35.46x`) | `35.02 s` (`47.37x`) | **`35.00 s` (`47.33x`)** |
| **LLM Decode (`Mode 2`, `1,451` tokens)** | `308.94 s` (`3.25x`) | `275.16 s` (`3.67x`) | `91.04 s` (`11.91x`) | `77.01 s` (`13.08x`) | **`73.19 s` (`13.67x`)** |
| **Total `Mode 2` Inference (`total_s`)** | `510.73 s` (`25.54 s`) | `465.82 s` (`23.29 s`) | `281.95 s` (`14.10 s`) | `218.71 s` (`10.94 s`) | **`212.48 s` (`10.62 s/wav`)** |
| **End-to-End Speedup (Avg / Peak)** | `12.60x` / `22.06x` | `13.88x` / `23.82x` | `23.10x` / `29.02x` | `29.40x` / `37.08x` | **`30.23x` / `37.15x` (`11.wav`)** |
| **Group Speedup (`Orig 14` / `OOD 6`)** | `13.23x` / `10.72x` | `14.51x` / `11.98x` | `23.62x` / `21.48x` | `30.04x` / `27.27x` | **`31.14x` / `27.31x`** (`19.61 tok/s` OOD) |
| **Decode Throughput Avg / Peak (`tok/s`)** | `4.72` / `5.05` | `5.31` / `5.68` | `17.67` / `20.17` | `19.24` / `21.88` | **`20.06` / `21.85 tok/s`** |
| **PS↔PL Data Transfer (`M2 Xfer`)** | `8.48 s` (`0.42 s/wav`) | `9.27 s` (`0.46 s/wav`) | `6.69 s` (`0.33 s/wav`) | `4.22 s` (`0.21 s/wav`) | **`3.51 s` (`0.18 s/wav`, `1.7%`)** |
| **Piper TTS Steady-State (20 WAVs)** | `235.46 s` (`RTF 0.562`) | `231.61 s` (`RTF 0.559`) | `256.24 s` (`RTF 0.561`) | `232.77 s` (`RTF 0.563`) | **`233.45 s` (`11.67 s`, `RTF 0.562`)** |
| **Full S2S (`M2 + TTS`) Avg / Fastest** | `37.31 s` / `8.87 s` | `34.87 s` / `8.22 s` | `26.91 s` / `7.22 s` | `22.57 s` / `5.85 s` | **`22.30 s/wav` / `5.92 s` (`11.wav`)** |
| **FPGA Utilization (`LUT / DSP / BRAM / URAM`)** | `19.4% / 25.6% / 66.3% / 12.5%` | `20.6% / 25.6% / 70.5% / 12.5%` | `29.4% / 36.0% / 72.6% / 31.3%` | `29.65% / 30.85% / 72.57% / 31.25%` | **`29.59% / 30.85% / 72.57% / 31.25%`** |
| **Vivado On-Chip Power / Timing `WNS`** | `3.65 W` | `3.86 W` | `4.09 W` | `4.33 W` (`+0.003 ns`) | **`4.444 W` (`WNS = +0.026 ns`, `4.51–4.92 tok/J`)** |
| **Bit-True Match (`WordSim / WER`)** | `100.0% / 0.0%` | `100.0% / 0.0%` | `100.0% / 0.0%` | `100.00% / 0.00%` | **`100.00% / 0.00%` (`1,451` tok, 6-way)** |

> **Hardware Performance & Microbenchmark Verification (`Level 3A v3.1`, `0x0009_0002 @ 250 MHz`):**
> * **Layer-by-Layer & Corner Validation:** `run_all_functions.py` passes **`41/41` GEMM layers bit-exact** (`0` mismatches; peak **`126.16 GOPS` = `98.56%`** of `128.0 GOPS` on `L00/fc2`; estimated prefill/encoder `18,257.76 ms` and decode `178.95 ms/tok` vs. v3.0 `178.97 ms/tok` — zero regression). `gemm_test --sweep` passes **`6/6`** (`512³ = 73.30 GOPS`, `142.67x`) and `npu_run_case` edge tests pass **`10/10`** (up to `94.23 GOPS` / `204.76x`).
> * **Zero Compute Overhead from v3.1 Hardening:** Across all 20 WAVs, measured PL compute time is **`120.94 s`** (`56.9%` of Mode 2) vs. v3.0's `120.93 s` (`+0.008%`), while ARM PS compute time drops from `93.56 s → 88.03 s` (`41.4%`) and PS↔PL Xfer drops to **`3.51 s` (`0.18 s/wav`, `1.7%`)**.
> * **Independent Repeat Confirmation:** Phase B of the IEEE INA260 power suite on the same `0x0009_0002` bitstream confirmed **`213.08 s` (`10.65 s/wav`)** and **`20.01 tok/s`** (`18.41–21.81 tok/s`).

### Publication-Ready Figures (300 DPI PNG & Vector PDF)
* **Figure 1 — End-to-End Inference Latency & Speedup Across 20 WAVs:** [PNG](figures/fig1_e2e_speedup_20wavs.png) | [PDF](figures/fig1_e2e_speedup_20wavs.pdf)
* **Figure 2 — Phase-by-Phase Speedup (`Encoder` / `Prefill` / `Decode`) & Mode 2 Time Breakdown:** [PNG](figures/fig2_phase_and_runtime_breakdown.png) | [PDF](figures/fig2_phase_and_runtime_breakdown.pdf)
* **Figure 4 — Measured GEMM Throughput (GOPS) & Roofline Analysis:** [PNG](figures/fig4_roofline_and_gemm_gops.png) | [PDF](figures/fig4_roofline_and_gemm_gops.pdf)
* **Figure 5 — FPGA Resource Utilization (`XCK26`) & Level 3 On-Chip Power Breakdown:** [PNG](figures/fig5_fpga_resource_and_power.png) | [PDF](figures/fig5_fpga_resource_and_power.pdf)
* **Figure 6 — Measured `TI INA260` SOM Power, `ZynqMP AMS` Die Thermal & `Streaming S2S TTFA` Ablation:** [PNG](figures/fig6_ina260_power_ttfa.png) | [PDF](figures/fig6_ina260_power_ttfa.pdf)

---

## 2. Per-WAV Performance & Speech-to-Speech Breakdown (`Level 3A v3.1 @ 250 MHz`)

| Audio Query | Tokens | `Mode 1` Total (`s`) | `Mode 2` Enc / Pre / Dec (`s`) | `Mode 2` Xfer (`s`) | `Mode 2` Decode (`tok/s`) | `Mode 2` Total (`s`) | Speedup (`M1/M2`) | Piper TTS (`RTF`) | Full S2S (`M2+TTS`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01.wav` | 86 | `391.18` | `6.00 / 1.97 / 4.27` | `0.21` | `20.14` | `12.45` | **`31.42x`** | `12.90 s` (`0.56`) | `25.35 s` |
| `02.wav` | 98 | `413.01` | `6.62 / 2.13 / 4.96` | `0.24` | `19.76` | `13.90` | **`29.71x`** | `17.16 s` (`0.57`) | `31.06 s` |
| `03.wav` | 64 | `264.58` | `3.89 / 1.47 / 3.13` | `0.14` | `20.46` | `8.60` | **`30.77x`** | `9.58 s` (`0.56`) | `18.18 s` |
| `04.wav` | 69 | `338.91` | `5.39 / 1.79 / 3.50` | `0.18` | `19.74` | `10.80` | **`31.38x`** | `10.97 s` (`0.56`) | `21.77 s` |
| `05.wav` | 63 | `258.86` | `3.80 / 1.40 / 3.11` | `0.14` | `20.27` | `8.41` | **`30.78x`** | `9.34 s` (`0.57`) | `17.75 s` |
| `06.wav` | 134 | `409.52` | `5.98 / 1.93 / 6.63` | `0.25` | `20.21` | `14.70` | **`27.86x`** | `23.09 s` (`0.56`) | `37.79 s` |
| `07.wav` | 67 | `428.54` | `7.39 / 2.30 / 3.31` | `0.21` | `20.25` | `13.19` | **`32.49x`** | `10.45 s` (`0.56`) | `23.64 s` |
| `08.wav` | 76 | `394.95` | `6.61 / 2.11 / 3.75` | `0.21` | `20.28` | `12.64` | **`31.25x`** | `11.79 s` (`0.56`) | `24.43 s` |
| `09.wav` | 75 | `329.15` | `5.10 / 1.76 / 3.81` | `0.18` | `19.70` | `10.80` | **`30.48x`** | `13.42 s` (`0.57`) | `24.22 s` |
| `10.wav` | 96 | `400.52` | `6.33 / 2.07 / 4.77` | `0.22` | `20.12` | `13.33` | **`30.05x`** | `13.71 s` (`0.56`) | `27.04 s` |
| **`11.wav`** | **10** | **`163.45`** | **`2.74 / 1.13 / 0.46`** | **`0.07`** | **`21.85`** | **`4.40`** | **`37.15x`** | **`1.52 s` (`0.58`)** | **`5.92 s`** |
| `12.wav` | 59 | `451.42` | `8.21 / 2.46 / 2.92` | `0.22` | `20.21` | `13.85` | **`32.59x`** | `9.16 s` (`0.56`) | `23.01 s` |
| `13.wav` | 25 | `256.89` | `4.23 / 1.50 / 1.20` | `0.12` | `20.83` | `7.05` | **`36.44x`** | `2.99 s` (`0.56`) | `10.04 s` |
| `14.wav` | 97 | `547.78` | `9.94 / 2.90 / 4.93` | `0.29` | `19.66` | `18.00` | **`30.43x`** | `15.05 s` (`0.56`) | `33.05 s` |
| `15_voiceassistant.wav` | 62 | `192.60` | `2.64 / 1.24 / 3.12` | `0.12` | `19.86` | `7.07` | **`27.24x`** | `11.12 s` (`0.55`) | `18.19 s` |
| `16_voiceassistant.wav` | 46 | `204.76` | `3.10 / 1.43 / 2.25` | `0.11` | `20.44` | `6.87` | **`29.80x`** | `8.68 s` (`0.55`) | `15.55 s` |
| `17_voiceassistant.wav` | 46 | `187.23` | `2.64 / 1.15 / 2.31` | `0.10` | `19.93` | `6.19` | **`30.25x`** | `7.03 s` (`0.56`) | `13.22 s` |
| `18_alpacaaudio.wav` | 127 | `240.72` | `2.64 / 1.14 / 6.74` | `0.19` | `18.84` | `10.59` | **`22.73x`** | `21.22 s` (`0.56`) | `31.81 s` |
| `19_alpacaaudio.wav` | 117 | `268.00` | `3.19 / 1.38 / 6.34` | `0.19` | `18.46` | `11.01` | **`24.34x`** | `19.58 s` (`0.56`) | `30.59 s` |
| `20_alpacaaudio.wav` | 34 | `281.98` | `4.95 / 1.85 / 1.69` | `0.15` | `20.11` | `8.63` | **`32.67x`** | `4.68 s` (`0.56`) | `13.31 s` |
| **Total / Average** | **1,451** | **`6,424.05`** | **`101.38 / 35.00 / 73.19`** | **`0.18`** | **`20.06`** | **`212.48`** | **`30.23x`** | **`11.67 s` (`0.562`)** | **`22.30 s/wav`** |

---

## 3. IEEE Board-Level Power (`TI INA260`), Die Thermal (`ZynqMP AMS`) & Streaming S2S `TTFA` Evaluation

Using [`benchmark_ieee_power_ttfa.py`](../../kr260_runtime/scripts/benchmark_ieee_power_ttfa.py) and [`measure_power_ina260.py`](../../kr260_runtime/scripts/measure_power_ina260.py), we directly measured **5V SOM board-level power** via the on-board **Texas Instruments `INA260`** PMBus sensor (`/dev/i2c-1 @ 0x40`, `MfgID = 0x5449`, `DieID = 0x2270`, sampled at `10 Hz`: `9,734` samples in the Pinned suite and `7,210` samples in the Unpinned suite) alongside **ZynqMP `AMS` PS/PL die temperatures** and **Streaming Speech-to-Speech Time-to-First-Audio (`TTFA`)** across all 20 WAVs (100% Bit-True across every run).

### 3.1 Measured 5V SOM Power & ZynqMP Die Thermal Profile (`Level 3A v3.1 @ 250 MHz`)

> **Raw vs. Active-Filtered Transparency Note:** In Phase B (`213.08 s` total inference, `20.01 tok/s`), `14/20` WAVs had `< 0.5 s` host gap while `08.wav` experienced a `17.24 s` post-decode OS I/O flush pause (`4.0 W`). Both **active-filtered** and **raw integrated** power/energy values are reported below.

| Operating Phase (`Level 3A v3.1 @ 250 MHz`) | Active-Filtered Power | Raw Integrated Power | Dynamic ΔP (vs. Idle) | `P95` / Peak Power | Energy (20 WAVs) | Max `PS` / `PL` Die Temp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Idle Baseline** (`10.0 s`, PL loaded) | **`3.831 W`** *(±0.032 W)* | `3.831 W` | `0.000 W` | `3.85 W` / `4.11 W` | `38.30 J` | `25.52°C` / `23.14°C` |
| **Vivado Post-Route On-Chip** *(reference)* | *`4.444 W`* *(XCK26 die only)* | — | — | — | *Chip eff: `4.51–4.92 tok/J`* | *Est. `Tj = 35.3°C`* |
| **Mode 2 — Audio Encoder** (`104.3 s`) | **`5.138 W`** *(±0.354 W)* | `5.138 W` | **`+1.307 W`** | `5.98 W` / `6.27 W` | `536.13 J` | `28.85°C` / `25.12°C` |
| **Mode 2 — LLM Prefill** (`34.4 s`) | **`5.145 W`** *(±0.244 W)* | `5.145 W` | **`+1.314 W`** | `5.63 W` / `6.12 W` | `177.04 J` | `28.33°C` / `25.14°C` |
| **Mode 2 — LLM Decode** (`64-MAC GEMV 4×HP`) | **`6.39 W`** *(samples `>= 4.8 W`)*<br>**`6.27 W`** *(14 clean WAVs)* | `5.732 W` *(incl. I/O pause)* | **`+2.44 to +2.56 W`** | `6.90 W` / **`6.99 W`** | `566.39 J` *(raw)* | **`29.19°C` / `25.31°C`** |
| **Mode 2 — Full 20-WAV Active (`213.08 s`)** | **`5.569 W`** (`59.33 J/wav`) | `5.384 W` (`64.42 J/wav`) | **`+1.738 W`** | `6.80 W` / `6.99 W` | **`1,186.7 J`** *(clean)* / `1,288.4 J` *(raw)* | `29.19°C` / `25.31°C` |
| **Streaming S2S (`Pinned 2T+2T`, `659.8 s`)** | **`4.887 W`** *(±0.645 W)* | `4.887 W` | **`+1.056 W`** | `6.54 W` / **`7.26 W`** | **`3,220.79 J`** (`161.0 J/wav`) | `28.52°C` / `24.99°C` |
| **Streaming S2S (`Unpinned 4T+2T`, `675.0 s`)** | **`5.020 W`** *(±0.611 W)* | `5.020 W` | **`+1.191 W`** | `6.53 W` / `7.17 W` | **`3,385.92 J`** (`169.3 J/wav`) | `29.24°C` / `24.91°C` |

* **Measured Board-Level Energy Efficiency (Phase B Decode @ `20.01 tok/s` avg / `19.78 tok/s` weighted):**
  * **Full 5V SOM (`6.27–6.39 W`, incl. DDR4 + PMIC + Linux):** **`3.13–3.19 tok/s/W`** (**`313–319 mJ/token`**). The `~1.9 W` delta above Vivado's `4.444 W` die-only estimate matches DDR4-2133 active read power at `~13.3 GB/s` plus PMIC conversion losses.
  * **Incremental Dynamic Power (`ΔP = +2.44 to +2.56 W` above Idle):** **`7.82–8.21 tok/s/W`** (**`122–128 mJ/token`**).
* **Thermal Validation:** Measured `ZynqMP AMS` die temperatures peaked at **`29.24°C` (PS)** and **`25.31°C` (PL)** over continuous 20-WAV inference — well below Vivado's `Tj = 35.3°C` prediction (`ΔT` under load only `+2–3°C`).

### 3.2 Streaming Speech-to-Speech (`TTFA`) Scheduling Ablation (`Sequential` vs. `Unpinned 4T+2T` vs. `Pinned 2T+2T`)

Streaming S2S overlaps PL LLM sentence generation (`--stream-text`) with PS Piper TTS synthesis (`--json-input`) so audio playback begins immediately after the first sentence boundary instead of waiting for the entire response.

| S2S Execution Mode (20 WAVs, 100% Bit-True) | Avg `TTFT` | **Avg `TTFA` (All 20 WAVs)** | **`TTFA` Multi-Sentence (`17/20`)** | **`TTFA` Long `>= 90` tok (`6/20`)** | Total Wall / WAV | Concurrent Decode | TTS `RTF` | Board Power |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sequential Baseline (`4T LLM → 4T Piper`)** | `6.8 s` | `22.30 s` *(baseline)* | `24.50 s` *(baseline)* | `31.89 s` *(baseline)* | **`22.30 s`** | **`20.06 tok/s`** | **`0.562`** | `5.57 W` (M2) |
| **Streaming Unpinned (`4T LLM + 2T Piper`)** | **`7.02 s`** | **`14.51 s` (`-34.9%`, `1.54x`)** | **`15.19 s` (`-38.0%`, `1.61x`)** | **`15.47 s` (`-51.5%`, `2.06x`)** | `33.75 s` | `5.21 tok/s` *(min `2.44`)* | `1.158` | `5.02 W` |
| **Streaming Pinned (`2T LLM + 2T Piper`)** | `8.47 s` | **`15.82 s` (`-29.0%`, `1.41x`)** | **`16.20 s` (`-33.9%`, `1.51x`)** | **`16.58 s` (`-48.0%`, `1.92x`)** | **`32.99 s`** | **`10.50 tok/s`** *(min `7.19`)* | **`1.106`** | **`4.89 W`** |

* **Latency vs. Throughput Tradeoff on Quad-Core Cortex-A53:**
  1. **Substantial `TTFA` Reduction on Multi-Sentence Responses:** Streaming cuts average `TTFA` by **`29.0%–34.9%`** overall vs. canonical Sequential (`-60.5%` to `-73.2%` vs. self sequential-equivalent) and by **`48.0%–51.5%` (`1.92x–2.06x`)** on long answers (`>= 90` tokens) — reaching **`-71.2%` (`3.47x`)** on `06.wav` (`37.79 s → 10.89 s` Unpinned / `12.34 s` Pinned) and **`-62.5%` / `-63.1%`** on `18_alpacaaudio.wav` (`31.81 s → 11.93 s / 11.74 s`).
  2. **Effect of CPU Core Pinning (`--pin-cores`):** Pinning `LLM` to cores `0,1` and `Piper` to cores `2,3` eliminates thread-pool barrier contention, **doubling concurrent decode throughput (`5.21 → 10.50 tok/s`, min `2.44 → 7.19 tok/s`)**, cutting total streaming wall time (`33.75 → 32.99 s`), lowering `TTS RTF` (`1.158 → 1.106`), and saving board energy (`3,385.9 → 3,220.8 J`), trading only `+1.31 s` average `TTFA` (`14.51 → 15.82 s`).
  3. **DDR4 & L2 Cache Contention:** Because the PL `4×HP` GEMV64 engine saturates `DDR4-2133` (`~13.3 GB/s`), running Piper ONNX concurrently increases `TTS RTF` from `0.562` to `1.106–1.158`. Consequently, the runtime exposes two well-defined operating modes: **Interactive Streaming Mode** (minimum `TTFA`, `14.51–15.82 s`) and **Batch Sequential Mode** (minimum total latency `22.30 s/wav` and lowest total energy).

---

## 4. Per-WAV Qualitative Q&A Verification (`Mode 1: 100% PS` vs. `Mode 2: PS + PL`)

Across all four hardware milestones (`PL v6`, `Level 1`, `Level 2`, and `Level 3 @ 250 MHz`), `Mode 2 (PS + PL)` reproduces **`1,451 / 1,451` tokens identically (`100.00%` WordSim, `100.00%` CharSim, `0.00%` WER)** against `Mode 1 (100% PS)`:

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
