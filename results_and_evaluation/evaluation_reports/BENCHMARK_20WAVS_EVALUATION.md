# Mode 1 (100% PS) vs. Mode 2 (PS + PL Hybrid Dual-Engine Accelerator) Benchmark Results on Xilinx Kria KR260 (`Level 3 @ 250 MHz`)

* **Target Platform:** Xilinx Kria KR260 Robotics Starter Kit (Zynq UltraScale+ MPSoC `XCK26-SFVC784-2LV-C`)
* **Processing System (PS):** Quad-Core ARM Cortex-A53 @ 1.33 GHz (4 threads, ARMv8 NEON SIMD)
* **Programmable Logic (PL):**
  * **Baseline (`PL v6`, `0x0006_0001` @ `200 MHz`):** `16×16` Output-Stationary INT8 GEMM (`102.4 GOPS` peak, `320 DSP`, `3.652 W` on-chip).
  * **Official Benchmarked Milestone (`PL Level 3`, `0x0009_0001` @ `250 MHz`):** **Hybrid Dual-Engine** (`16×16` OS INT8 GEMM `128.0 GOPS` + `64-MAC` Streaming GEMV over `4×HP0..HP3` `512-bit`, `34,721 LUT = 29.65%`, `385 DSP = 30.85%`, `104.5 BRAM = 72.57%`, `20 URAM = 31.25%`, `WNS = +0.003 ns`, `4.328 W` Vivado post-route on-chip power).
  * **Hardened RTL Release (`PL Level 3A v3.1`, `0x0009_0002` @ `250 MHz`):** Identical bit-exact compute datapath hardened for full AMBA AXI4-Lite compliance (`B`/`R` back-pressure, 4-lane `WSTRB`, `BUSY` write/start protection, 12-bit non-aliasing address decode), S2MM DMA error propagation (`SLVERR`/`DECERR`/`INTERR` on both GEMM and GEMV64), URAM `OREG` pipelining, and `interconnect_aresetn` cleanup (`34,657 LUT = 29.59%`, `385 DSP = 30.85%`, `104.5 BRAM = 72.57%`, `20 URAM = 31.25%`, `WNS = +0.026 ns`, `4.444 W` on-chip, `0` warnings at `write_bitstream`, `77/77` Vivado `xsim` tests PASS).
* **Model:** `tranquangchung/qwen2-audio-dialogue` (32-layer Whisper-large Audio Encoder + Audio Projector + 24-layer Qwen2-0.5B LLM, quantized to **INT8 P1.5**)
* **Runtime Optimizations (`SW v3.1`):** Persistent `--serve` CMA daemon (`0.00 s` weight reload after init), `madvise(MADV_DONTNEED)` page-cache reclamation (`19/20` WAVs with `enc_dyn = 0.00 s`), `--max-m 256` (`-82%` Encoder PL launches), Ping-Pong dual-slot CMA double buffering (`dyn[2]`), single-pass 3-digit outlier fallback, NEON `quant_kv_row`, `4×HP` striped weight sharing (`0 MB` extra CMA), and Level 3B zero-RTL Encoder Attention offload (`Q×K^T`, `P×V`).
* **TTS Engine (Speech-to-Speech):** Persistent Piper Neural TTS (`en_US-lessac-medium.onnx`, `--json-input`, `22,050 Hz` 16-bit mono PCM output in [`../tts_output_wavs/`](../tts_output_wavs/))
* **Dataset:** **20 `.wav` files** (`16 kHz`, mono) — 14 in-domain queries (`01.wav`–`14.wav`) and 6 unseen Out-of-Distribution (OOD) queries (`15_voiceassistant.wav`–`20_alpacaaudio.wav`)
* **Generation Config:** `max_new_tokens = 200`, `threads = 4`, Greedy Decoding (`do_sample = False`)

---

## 1. End-to-End Hardware/Software Evolution Across 20 WAVs (`PL v6 → Level 1 → Level 2 → Level 3 @ 250 MHz`)

Across all **20 spoken queries (`1,451` generated tokens)**, upgrading the FPGA architecture from single-engine `PL v6` (`200 MHz`) to the **Hybrid Dual-Engine `Level 3` (`250 MHz`)** reduces total end-to-end LLM inference time from **`6,429.65 s` (`107.2 min`)** on 4-core ARM Cortex-A53 down to **`218.71 s` (`3.65 min`, `10.94 s/wav`)** — achieving **`29.40x` average speedup** (**`37.08x` peak** on `11.wav`), **`19.24 tok/s` average / `21.88 tok/s` peak decode throughput**, and **`100.00%` Bit-True output agreement (`0.00%` WER, `0` token mismatches)**.

| Metric (Full 20 WAVs Measured on KR260) | Baseline `SW v2.1 + PL v6` (`200 MHz`) | `Level 1` (`0x0007_0001`, `200 MHz`) | `Level 2 Opt 2B` (`0x0008_0001`, `200 MHz`) | **`Level 3` (`0x0009_0001`, `250 MHz`) ★** | `Level 3` vs. `PL v6` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mode 1 (`100% PS`) Total / Avg** | `6,435.94 s` (`321.80 s`) | `6,463.94 s` (`323.20 s`) | `6,511.87 s` (`325.59 s`) | **`6,429.65 s` (`321.48 s`)** | 4-core ARM A53 reference |
| **Audio Encoder (`Mode 2`, 20 WAVs)** | `150.69 s` (`25.02x`) | `141.23 s` (`26.80x`) | `141.74 s` (`26.57x`) | **`103.76 s` (`36.24x`)** | **`-31.1%` (`-46.93 s`)** |
| **LLM Prefill (`Mode 2`, 20 WAVs)** | `48.20 s` (`34.45x`) | `46.53 s` (`35.76x`) | `46.78 s` (`35.46x`) | **`35.02 s` (`47.37x`)** | **`-27.3%` (`-13.18 s`)** |
| **LLM Decode (`Mode 2`, `1,451` tokens)** | `308.94 s` (`3.25x`) | `275.16 s` (`3.67x`) | `91.04 s` (`11.91x`) | **`77.01 s` (`13.08x`)** | **`4.01x` faster (`-75.1%`)** |
| **Total `Mode 2` Inference (`total_s`)** | `510.73 s` (`25.54 s`) | `465.82 s` (`23.29 s`) | `281.95 s` (`14.10 s`) | **`218.71 s` (`10.94 s/wav`)** | **`2.34x` faster (`-57.2%`)** |
| **End-to-End Speedup (Avg / Peak)** | `12.60x` / `22.06x` | `13.88x` / `23.82x` | `23.10x` / `29.02x` | **`29.40x` / `37.08x` (`11.wav`)** | **`+16.80x` avg / `+15.02x` peak** |
| **Group Speedup (`Orig 14` / `OOD 6`)** | `13.23x` / `10.72x` | `14.51x` / `11.98x` | `23.62x` / `21.48x` | **`30.04x` / `27.27x`** | Consistent on unseen OOD (`19.53 tok/s`) |
| **Decode Throughput Avg / Peak (`tok/s`)** | `4.72` / `5.05` | `5.31` / `5.68` | `17.67` / `20.17` | **`19.24` / `21.88 tok/s`** | **`4.08x` avg / `4.33x` peak** |
| **PS↔PL Data Transfer (`M2 Xfer`)** | `8.48 s` (`0.42 s/wav`) | `9.27 s` (`0.46 s/wav`) | `6.69 s` (`0.33 s/wav`) | **`4.22 s` (`0.21 s/wav`, `1.9%`)** | **`-50.2%`** (`19/20` `enc_dyn = 0`) |
| **Piper TTS Steady-State (20 WAVs)** | `235.46 s` (`RTF 0.562`) | `231.61 s` (`RTF 0.559`) | `256.24 s` (`RTF 0.561`) | **`232.77 s` (`11.64 s`, `RTF 0.563`)** | 20/20 `.wav` (`413.47 s` total audio) |
| **Full S2S (`M2 + TTS`) Avg / Fastest** | `37.31 s` / `8.87 s` | `34.87 s` / `8.22 s` | `26.91 s` / `7.22 s` | **`22.57 s/wav` / `5.85 s` (`11.wav`)** | **`-39.5%` conversational latency** |
| **FPGA Utilization (`LUT / DSP / BRAM / URAM`)** | `19.4% / 25.6% / 66.3% / 12.5%` | `20.6% / 25.6% / 70.5% / 12.5%` | `29.4% / 36.0% / 72.6% / 31.3%` | **`29.65% / 30.85% / 72.57% / 31.25%`** | Compact `< 30%` LUT, `385` DSP |
| **Vivado On-Chip Power / Efficiency** | `3.65 W` (`1.29 tok/J`) | `3.86 W` (`1.37 tok/J`) | `4.09 W` (`4.32 tok/J`) | **`4.33 W` (`4.45` avg / `5.06` peak `tok/J`)** | **`3.45x` chip energy efficiency** |
| **Bit-True Match (`WordSim / WER`)** | `100.0% / 0.0%` | `100.0% / 0.0%` | `100.0% / 0.0%` | **`100.00% / 0.00%` (`1,451` tok)** | **100% Bit-Exact on 20/20 WAVs** |

> **Hardware Performance Counters & Microbenchmark Verification (`Level 3 @ 250 MHz`):**
> * On-board hardware performance counters across `152,751` PL launches confirm **`~13.3 GB/s`** sustained DDR4 read bandwidth (`wait_gbuf = 16.46%`, `core_run = 83.04%`, `busy = 40.37 ms/tok`), confirming that the `64-MAC GEMV 4×HP @ 250 MHz` engine saturates the practical DDR4-2133 bandwidth ceiling of Kria KR260 under `W8A8`.
> * Layer-by-layer validation (`run_all_functions.py`) passes **`41/41` GEMM layers bit-exact** with a peak measured throughput of **`126.16 GOPS` (`98.6%` of the `128.0 GOPS` theoretical peak)** on `L00/fc2`, while `gemm_test --sweep` passes `6/6` sizes (`512³ = 73.30 GOPS`, **`142.71x`** compute speedup over single-core PS).
> * An independent Pure Mode 2 repeat run during the IEEE power suite confirmed **`218.13 s` (`10.91 s/wav`)** and **`19.45 tok/s` (`4.49 tok/J` chip-only)**.

### Publication-Ready Figures (300 DPI PNG & Vector PDF)
* **Figure 1 — End-to-End Inference Latency & Speedup Across 20 WAVs:** [PNG](figures/fig1_e2e_speedup_20wavs.png) | [PDF](figures/fig1_e2e_speedup_20wavs.pdf)
* **Figure 2 — Phase-by-Phase Speedup (`Encoder` / `Prefill` / `Decode`) & Mode 2 Time Breakdown:** [PNG](figures/fig2_phase_and_runtime_breakdown.png) | [PDF](figures/fig2_phase_and_runtime_breakdown.pdf)
* **Figure 4 — Measured GEMM Throughput (GOPS) & Roofline Analysis:** [PNG](figures/fig4_roofline_and_gemm_gops.png) | [PDF](figures/fig4_roofline_and_gemm_gops.pdf)
* **Figure 5 — FPGA Resource Utilization (`XCK26`) & Level 3 On-Chip Power Breakdown:** [PNG](figures/fig5_fpga_resource_and_power.png) | [PDF](figures/fig5_fpga_resource_and_power.pdf)
* **Figure 6 — Measured `TI INA260` SOM Power, `ZynqMP AMS` Die Thermal & `Streaming S2S TTFA` Ablation:** [PNG](figures/fig6_ina260_power_ttfa.png) | [PDF](figures/fig6_ina260_power_ttfa.pdf)

---

## 2. Per-WAV Performance & Speech-to-Speech Breakdown (`Level 3 @ 250 MHz`)

| Audio Query | Tokens | `Mode 1` Total (`s`) | `Mode 2` Enc / Pre / Dec (`s`) | `Mode 2` Xfer (`s`) | `Mode 2` Decode (`tok/s`) | `Mode 2` Total (`s`) | Speedup (`M1/M2`) | Piper TTS (`RTF`) | Full S2S (`M2+TTS`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01.wav` | 86 | `391.21` | `7.70 / 1.99 / 4.49` | `0.97` | `19.15` | `14.36` | **`27.24x`** | `12.84 s` (`0.57`) | `27.20 s` |
| `02.wav` | 98 | `413.94` | `7.32 / 2.13 / 5.89` | `0.22` | `16.65` | `15.53` | **`26.65x`** | `16.35 s` (`0.56`) | `31.88 s` |
| `03.wav` | 64 | `265.11` | `3.88 / 1.45 / 3.28` | `0.14` | `19.51` | `8.73` | **`30.37x`** | `9.78 s` (`0.57`) | `18.51 s` |
| `04.wav` | 69 | `338.91` | `5.37 / 1.78 / 3.61` | `0.18` | `19.10` | `10.92` | **`31.04x`** | `10.86 s` (`0.55`) | `21.78 s` |
| `05.wav` | 63 | `258.44` | `3.80 / 1.38 / 3.22` | `0.13` | `19.58` | `8.52` | **`30.33x`** | `9.33 s` (`0.56`) | `17.85 s` |
| `06.wav` | 134 | `409.72` | `5.96 / 1.92 / 7.15` | `0.25` | `18.74` | `15.21` | **`26.94x`** | `23.19 s` (`0.57`) | `38.40 s` |
| `07.wav` | 67 | `428.68` | `7.36 / 2.29 / 3.37` | `0.20` | `19.91` | `13.23` | **`32.40x`** | `10.41 s` (`0.55`) | `23.64 s` |
| `08.wav` | 76 | `395.51` | `6.61 / 2.10 / 3.94` | `0.20` | `19.31` | `12.83` | **`30.83x`** | `11.84 s` (`0.57`) | `24.67 s` |
| `09.wav` | 75 | `329.40` | `5.09 / 1.76 / 4.36` | `0.17` | `17.21` | `11.36` | **`29.00x`** | `13.31 s` (`0.57`) | `24.67 s` |
| `10.wav` | 96 | `401.99` | `6.32 / 2.06 / 5.23` | `0.23` | `18.34` | `13.79` | **`29.15x`** | `13.77 s` (`0.56`) | `27.56 s` |
| **`11.wav`** | **10** | **`163.54`** | **`2.75 / 1.12 / 0.46`** | **`0.07`** | **`21.88`** | **`4.41`** | **`37.08x`** | **`1.44 s` (`0.56`)** | **`5.85 s`** |
| `12.wav` | 59 | `451.93` | `8.22 / 2.46 / 3.33` | `0.22` | `17.71` | `14.23` | **`31.76x`** | `8.96 s` (`0.56`) | `23.19 s` |
| `13.wav` | 25 | `256.96` | `4.21 / 1.51 / 1.20` | `0.12` | `20.90` | `7.04` | **`36.50x`** | `2.95 s` (`0.55`) | `9.99 s` |
| `14.wav` | 97 | `548.74` | `10.00 / 2.89 / 4.95` | `0.30` | `19.58` | `18.10` | **`30.32x`** | `15.19 s` (`0.57`) | `33.29 s` |
| `15_voiceassistant.wav` | 62 | `193.08` | `2.63 / 1.24 / 3.13` | `0.12` | `19.80` | `7.08` | **`27.27x`** | `11.19 s` (`0.57`) | `18.27 s` |
| `16_voiceassistant.wav` | 46 | `202.98` | `3.10 / 1.44 / 2.26` | `0.11` | `20.35` | `6.89` | **`29.46x`** | `8.70 s` (`0.55`) | `15.59 s` |
| `17_voiceassistant.wav` | 46 | `186.90` | `2.65 / 1.16 / 2.31` | `0.10` | `19.93` | `6.20` | **`30.15x`** | `7.12 s` (`0.56`) | `13.32 s` |
| `18_alpacaaudio.wav` | 127 | `241.75` | `2.65 / 1.13 / 6.74` | `0.17` | `18.83` | `10.60` | **`22.81x`** | `21.02 s` (`0.56`) | `31.62 s` |
| `19_alpacaaudio.wav` | 117 | `268.99` | `3.19 / 1.38 / 6.39` | `0.19` | `18.30` | `11.06` | **`24.32x`** | `19.70 s` (`0.55`) | `30.76 s` |
| `20_alpacaaudio.wav` | 34 | `281.87` | `4.95 / 1.83 / 1.70` | `0.15` | `19.95` | `8.62` | **`32.70x`** | `4.81 s` (`0.60`) | `13.43 s` |
| **Total / Average** | **1,451** | **`6,429.65`** | **`103.76 / 35.02 / 77.01`** | **`0.21`** | **`19.24`** | **`218.71`** | **`29.40x`** | **`11.64 s` (`0.563`)** | **`22.57 s/wav`** |

---

## 3. IEEE Board-Level Power (`TI INA260`), Die Thermal (`ZynqMP AMS`) & Streaming S2S `TTFA` Evaluation

Using [`benchmark_ieee_power_ttfa.py`](../../kr260_runtime/scripts/benchmark_ieee_power_ttfa.py) and [`measure_power_ina260.py`](../../kr260_runtime/scripts/measure_power_ina260.py), we directly measured **5V SOM board-level power** via the on-board **Texas Instruments `INA260`** PMBus sensor (`/dev/i2c-1 @ 0x40`, `MfgID = 0x5449`, `DieID = 0x2270`, sampled at `10 Hz` over `1,100 s` = `11,002` samples) alongside **ZynqMP `AMS` PS/PL die temperatures** and **Streaming Speech-to-Speech Time-to-First-Audio (`TTFA`)** across all 20 WAVs (100% Bit-True across every run).

### 3.1 Measured 5V SOM Power & ZynqMP Die Thermal Profile (`Level 3 @ 250 MHz`)

> **Raw Time-Series Transparency Note:** On `15/20` WAVs in Phase B, `wall_s - infer_s` is only `0.01–0.07 s`. On `3/20` WAVs (`03.wav`, `08.wav`, `10.wav`), background OS I/O latency inserted `74.33 s` total idle padding (`4.03 W`) after Decode finished normally (`19.52–19.78 tok/s`). Both **active-filtered** and **raw integrated** values are reported below.

| Operating Phase (`Level 3 @ 250 MHz`) | Active-Filtered Power | Raw Integrated Power | Dynamic ΔP (vs. Idle) | Peak Power | Max `PS` / `PL` Die Temp | Technical Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Idle Baseline** (`10.0 s`, PL loaded) | **`3.907 W`** *(±0.030 W)* | `3.907 W` | `0.000 W` | `4.17 W` | `33.01°C` / `30.34°C` | SOM 5V rail (`5.03 V / 0.78 A`) |
| **Vivado Post-Route On-Chip** *(reference)* | *`4.328 W`* *(XCK26 die only)* | — | — | — | *Est. `Tj = 35.0°C`* | Chip-only efficiency: `4.45 tok/J` |
| **Mode 2 — Audio Encoder** (`113.3 s`) | **`5.184 W`** *(±0.367 W)* | `5.184 W` | **`+1.277 W`** | `6.43 W` | `35.27°C` / `32.19°C` | `16×16` OS GEMM + PL Attn + NEON |
| **Mode 2 — LLM Prefill** (`34.4 s`) | **`5.194 W`** *(±0.230 W)* | `5.194 W` | **`+1.288 W`** | `6.09 W` | `34.88°C` / `32.06°C` | `16×16` OS GEMM (`b_striped=1`) |
| **Mode 2 — LLM Decode** (`64-MAC GEMV 4×HP`) | **`6.32 W`** *(15 clean WAVs)*<br>**`6.51 W`** *(samples `>= 4.8 W`)* | `5.208 W` *(incl. 74.3 s idle)* | **`+2.42 to +2.60 W`** | **`7.07 W`** | `35.53°C` / `32.10°C` | Highest draw due to `4×HP` DDR4 saturation (`~13.3 GB/s`) + 4×A53 |
| **Mode 2 — Full 20-WAV Average (`19.23 tok/s`)** | **`5.58 W`** (`63.17 J/wav`, `1,263.4 J` total) | `5.197 W` (`78.91 J/wav`, `1,578.3 J`) | **`+1.677 W`** | `7.07 W` | `35.53°C` / `32.19°C` | Clean 15-WAV subset: `5.56 W`, `62.73 J/wav` |
| **Streaming S2S (`Pinned 2T+2T`, `695.8 s`)** | **`4.951 W`** (`172.3 J/wav`, `3,446.5 J` total) | `4.951 W` | **`+1.044 W`** | **`7.46 W`** | **`36.04°C` / `32.20°C`** | Peak `7.46 W` when PL Decode and Piper TTS overlap |

* **Measured Board-Level Energy Efficiency (Decode @ `19.23 tok/s`):**
  * **Full 5V SOM (`6.32–6.51 W`, incl. DDR4 + PMIC + Linux):** **`2.95–3.04 tok/s/W`** (**`329–339 mJ/token`**). The `~2.0 W` delta above Vivado's `4.328 W` die-only estimate matches DDR4-2133 active read power at `~13.3 GB/s` plus PMIC conversion losses.
  * **Incremental Dynamic Power (`ΔP = +2.42 to +2.60 W` above Idle):** **`7.39–7.96 tok/s/W`** (**`126–135 mJ/token`**).
* **Thermal Validation:** Measured `ZynqMP AMS` die temperatures peaked at **`36.04°C` (PS)** and **`32.20°C` (PL)** over `18.3` minutes of continuous load — closely matching Vivado's `Tj = 35.0°C` prediction (`ΔT` under load only `+2–3°C`).

### 3.2 Streaming Speech-to-Speech (`TTFA`) Scheduling Ablation (`Sequential` vs. `Unpinned 4T+2T` vs. `Pinned 2T+2T`)

Streaming S2S overlaps PL LLM sentence generation (`--stream-text`) with PS Piper TTS synthesis (`--json-input`) so audio playback begins immediately after the first sentence boundary instead of waiting for the entire response.

| S2S Execution Mode (20 WAVs, 100% Bit-True) | Avg `TTFT` | **Avg `TTFA` (All 20 WAVs)** | **`TTFA` Multi-Sentence (`17/20`)** | **`TTFA` Long `>= 90` tok (`6/20`)** | Total Wall / WAV | Concurrent Decode | TTS `RTF` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sequential Baseline (`4T LLM → 4T Piper`)** | `7.0 s` | `22.57 s` *(baseline)* | `24.84 s` *(baseline)* | `32.25 s` *(baseline)* | **`22.57 s`** | **`19.43 tok/s`** | **`0.563`** |
| **Streaming Unpinned (`4T LLM + 2T Piper`)** | **`7.09 s`** | **`14.82 s` (`-34.3%`, `1.52x`)** | **`15.35 s` (`-38.2%`, `1.62x`)** | **`15.43 s` (`-52.2%`, `2.09x`)** | `33.56 s` | `4.95 tok/s` *(min `2.67`)* | `1.109` |
| **Streaming Pinned (`2T LLM + 2T Piper`)** | `8.59 s` | **`16.57 s` (`-26.6%`, `1.36x`)** | **`16.98 s` (`-31.6%`, `1.46x`)** | **`16.84 s` (`-47.8%`, `1.92x`)** | `34.84 s` | **`10.57 tok/s`** *(min `6.88`)* | `1.186` |

* **Latency vs. Throughput Tradeoff on Quad-Core Cortex-A53:**
  1. **Substantial `TTFA` Reduction on Multi-Sentence Responses:** Streaming cuts average `TTFA` by **`26.6%–34.3%`** overall and by **`47.8%–52.2%` (`1.92x–2.09x`)** on long answers (`>= 90` tokens) — reaching **`-71.7%` (`3.53x`)** on `06.wav` (`38.40 s → 10.89 s` Unpinned / `12.60 s` Pinned) and **`-61%` to `-64%`** on `18_alpacaaudio.wav` (`31.62 s → 11.42 s / 12.31 s`). On 3 single-sentence responses (`11`, `13`, `20.wav`), Sequential is faster since there is no second sentence to overlap.
  2. **Effect of CPU Core Pinning (`--pin-cores`):** Pinning `LLM` to cores `0,1` and `Piper` to cores `2,3` eliminates OpenMP/thread-pool contention and more than doubles concurrent decode throughput (**`4.95 → 10.57 tok/s`**, min `2.67 → 6.88 tok/s`), at a `+1.50 s` `TTFT` trade-off (`7.09 → 8.59 s`) during Audio Encoder execution.
  3. **DDR4 & L2 Cache Contention:** Because the PL `4×HP` GEMV64 engine saturates `DDR4-2133` (`~13.3 GB/s`), running Piper ONNX concurrently increases `TTS RTF` from `0.563` to `1.109–1.186`. Consequently, the runtime exposes two well-defined operating modes: **Interactive Streaming Mode** (minimum `TTFA`, `-34%` to `-72%`) and **Batch Sequential Mode** (minimum total latency `22.57 s/wav` and lowest total energy).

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
