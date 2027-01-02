# KR260 localK results on 20 WAVs

The 2026-12-31 run used the localK image (HW_VERSION `0x00090003`), 4 CPU threads and up to 200 new tokens per query. The comparison uses the 250 MHz v3.1 reference (`0x00090002`) from [the evaluation at 02e5ca3](https://github.com/VuDaiDuong-325/qwen2-audio-fpga-accelerator/blob/02e5ca3d156f6df779f4aae2dce8743a3b3fc1bf/results_and_evaluation/evaluation_reports/BENCHMARK_20WAVS_EVALUATION.md). The two builds were measured in separate sessions. These numbers do not isolate the cost of MM2S status handling.

## Full inference run

| Metric | v3.1 reference | localK |
| --- | ---: | ---: |
| PS INT8 total | 6,424.05 s | 6,435.58 s |
| PS + PL INT8 total | 212.48 s | 214.62 s |
| Speedup over each run's PS | 30.23x | 29.99x |
| Mean decode rate | 20.06 tokens/s | 19.93 tokens/s |
| Matching PS and PS + PL token IDs | 1,451/1,451 | 1,451/1,451 |

The localK verifier reported a match including EOS for all 20 inputs against the archived Level 3 token IDs. This checks INT8 execution consistency. Answer quality against ground truth and FP32 agreement need separate evaluation.

Inference time includes log-mel, encoder, prefill and decode. It excludes the 8.89 s CMA initialization, 12.26 s warm-up and Piper TTS. The total rose by 2.14 s (+1.01%). File `07.wav` contributed 0.95 s, while its measured decode rate stayed at 20.25 tokens/s. The progress timer exceeded inference time by 9.01 s on `04.wav` and 19.12 s on `06.wav`. Those gaps are outside the totals below.

| WAV | Tokens | Reference (s) | localK (s) | Delta (s) | Ref. tokens/s | localK tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `01.wav` | 86 | 12.45 | 12.56 | +0.11 | 20.14 | 19.82 |
| `02.wav` | 98 | 13.90 | 13.87 | -0.03 | 19.76 | 19.92 |
| `03.wav` | 64 | 8.60 | 8.59 | -0.01 | 20.46 | 20.46 |
| `04.wav` | 69 | 10.80 | 10.79 | -0.01 | 19.74 | 19.91 |
| `05.wav` | 63 | 8.41 | 8.42 | +0.01 | 20.27 | 20.25 |
| `06.wav` | 134 | 14.70 | 14.73 | +0.03 | 20.21 | 20.19 |
| `07.wav` | 67 | 13.19 | 14.14 | +0.95 | 20.25 | 20.25 |
| `08.wav` | 76 | 12.64 | 12.69 | +0.05 | 20.28 | 20.09 |
| `09.wav` | 75 | 10.80 | 10.90 | +0.10 | 19.70 | 19.42 |
| `10.wav` | 96 | 13.33 | 13.48 | +0.15 | 20.12 | 19.90 |
| `11.wav` | 10 | 4.40 | 4.43 | +0.03 | 21.85 | 21.85 |
| `12.wav` | 59 | 13.85 | 13.82 | -0.03 | 20.21 | 20.22 |
| `13.wav` | 25 | 7.05 | 7.11 | +0.06 | 20.83 | 20.83 |
| `14.wav` | 97 | 18.00 | 18.20 | +0.20 | 19.66 | 19.44 |
| `15_voiceassistant.wav` | 62 | 7.07 | 7.16 | +0.09 | 19.86 | 19.52 |
| `16_voiceassistant.wav` | 46 | 6.87 | 6.91 | +0.04 | 20.44 | 20.42 |
| `17_voiceassistant.wav` | 46 | 6.19 | 6.23 | +0.04 | 19.93 | 19.91 |
| `18_alpacaaudio.wav` | 127 | 10.59 | 10.75 | +0.16 | 18.84 | 18.44 |
| `19_alpacaaudio.wav` | 117 | 11.01 | 11.12 | +0.11 | 18.46 | 18.23 |
| `20_alpacaaudio.wav` | 34 | 8.63 | 8.72 | +0.09 | 20.11 | 19.43 |

## Independent INA260 run (Phase B)

| Metric | v3.1 reference | localK |
| --- | ---: | ---: |
| PS + PL inference | 213.08 s | 213.27 s |
| Mean decode rate | 20.01 tokens/s | 19.97 tokens/s |
| Idle SOM power | 3.831 W | 3.707 W |
| Raw active SOM power | 5.384 W | 5.434 W |
| Raw active energy | 1,288.4 J | 1,196.625 J |

The inference difference was 0.19 s (+0.09%). The observed raw energy difference (-7.12%) includes unequal host waits. The reference recorded a 17.24 s pause on `08.wav`. The largest localK wall-to-inference gap in Phase B was 2.206 s on `03.wav`. Compare matched time windows before attributing any energy change to the FPGA. This run did not measure streaming TTFA.

## Provenance

- The board transcript identifies suite `02e5ca3`. It does not prove which source revision produced the measured runtime binary. A fresh build of the current source needs its own validation.
- Firmware SHA-256 `b6395392923e9a794cbe91582f911d34be65b3d979976716cd513f32f325fa8b`
- Runtime binary SHA-256 `e937ecac01be41fefd10fdb7939a744a011e18b3a15959b274a4f89cb8376b5b`
- These values were transcribed from the benchmark output. Raw board logs, model files, waveforms and firmware images are excluded.
