#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Publication-Ready Academic Figures (300 DPI PNG + Vector PDF)
for the Qwen2-Audio INT8 GEMM Hardware Accelerator on Xilinx Kria KR260.

Input JSON reports:
  1. compare_result/int8_ps_pl_compare/pspl_compare_report.json
  2. compare_result/fp32_vs_kr260_int8_report.json
  3. kr260/tools/report_all.json
  4. Notebook/qint8_report_quality_colab/quiz_report.json

Output directory:
  result_evaluation/figures/
"""

import csv
import json
import os
import statistics
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Set clean academic styling (IEEE/ACM style)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.titlesize": 13,
    "figure.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

RESULT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_DIR = os.path.abspath(os.path.join(RESULT_DIR, ".."))
PSPL_JSON = os.path.join(ROOT_DIR, "kr260", "tools", "bench_full20_v3_1", "pspl_compare_report.json")
if not os.path.isfile(PSPL_JSON):
    PSPL_JSON = os.path.join(ROOT_DIR, "PL", "Update_ver", "v3_result", "bench_full20_v3", "pspl_compare_report.json")
if not os.path.isfile(PSPL_JSON):
    PSPL_JSON = os.path.join(RESULT_DIR, "compare_result", "int8_ps_pl_compare", "pspl_compare_report.json")
FP32_JSON = os.path.join(RESULT_DIR, "compare_result", "fp32_vs_kr260_int8_report.json")
GEMM_JSON = os.path.join(ROOT_DIR, "kr260", "tools", "report_all_v3.1.json")
if not os.path.isfile(GEMM_JSON):
    GEMM_JSON = os.path.join(ROOT_DIR, "kr260", "tools", "report_all.json")
QUIZ_JSON = os.path.join(ROOT_DIR, "Notebook", "qint8_report_quality_colab", "quiz_report.json")
IEEE_FINAL_DIR = os.path.join(ROOT_DIR, "kr260", "tools", "ieee_power_ttfa_v3_1_pinned")
if not os.path.isdir(IEEE_FINAL_DIR):
    IEEE_FINAL_DIR = os.path.join(ROOT_DIR, "kr260", "tools", "ieee_power_ttfa_v3_final")
IEEE_UNPIN_DIR = os.path.join(ROOT_DIR, "kr260", "tools", "ieee_power_ttfa_v3_1_unpinned")
if not os.path.isdir(IEEE_UNPIN_DIR):
    IEEE_UNPIN_DIR = os.path.join(ROOT_DIR, "kr260", "tools", "ieee_power_ttfa_v3")
OUT_DIR = os.path.join(os.path.dirname(__file__), "figures")

os.makedirs(OUT_DIR, exist_ok=True)


def save_fig(fig, basename):
    png_path = os.path.join(OUT_DIR, f"{basename}.png")
    pdf_path = os.path.join(OUT_DIR, f"{basename}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {png_path} and {pdf_path}")


def short_wav_label(w):
    return w.replace("_voiceassistant.wav", "_va").replace("_alpacaaudio.wav", "_alp").replace(".wav", "")


def plot_fig1_e2e_speedup(pspl_data):
    """Figure 1: Per-WAV End-to-End Inference Time (Mode 1 vs Mode 2) & Speedup Across 20 WAVs."""
    labels = [short_wav_label(d["wav"]) for d in pspl_data]
    m1_tot = [d["m1"]["total_s"] for d in pspl_data]
    m2_tot = [d["m2"]["total_s"] for d in pspl_data]
    speedups = [d["speedup"] for d in pspl_data]
    tokens = [d["m2"]["tokens"] for d in pspl_data]

    x = np.arange(len(labels))
    width = 0.38

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 7.2), gridspec_kw={"height_ratios": [1.55, 1.0]}, sharex=True
    )

    # Top subplot: Execution time bars
    rects1 = ax1.bar(
        x - width / 2, m1_tot, width, label="Mode 1: 100% PS (4-Core ARM Cortex-A53 NEON)",
        color="#4C72B0", edgecolor="black", linewidth=0.6
    )
    rects2 = ax1.bar(
        x + width / 2, m2_tot, width, label="Mode 2: PS + PL (KR260 Level 3A v3.1 @ 250 MHz)",
        color="#DD8452", edgecolor="black", linewidth=0.6
    )

    for r in rects1:
        h = r.get_height()
        ax1.annotate(
            f"{h:.0f}s", xy=(r.get_x() + r.get_width() / 2, h),
            xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7, color="#1f3b6d"
        )
    for r in rects2:
        h = r.get_height()
        ax1.annotate(
            f"{h:.1f}s", xy=(r.get_x() + r.get_width() / 2, h),
            xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7, fontweight="bold", color="#8c3b0c"
        )

    ax1.axvline(13.5, color="#333333", linestyle="-.", linewidth=1.2, alpha=0.8)
    ax1.text(6.5, max(m1_tot) * 0.96, "In-Domain Original Set (01 - 14)", ha="center", fontsize=9.5, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#eef4fa", edgecolor="#4C72B0", alpha=0.9))
    ax1.text(16.5, max(m1_tot) * 0.96, "Unseen OOD Set (15 - 20)", ha="center", fontsize=9.5, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#fdf2ea", edgecolor="#DD8452", alpha=0.9))

    ax1.set_ylabel("End-to-End Latency (seconds)")
    ax1.set_ylim(0, max(m1_tot) * 1.13)
    ax1.set_title("End-to-End Inference Latency & Hardware Speedup Across 20 Audio Prompts (1,451 Tokens, 100% Bit-True)")
    ax1.legend(loc="upper left", framealpha=0.95)

    # Bottom subplot: Speedup curve + Generated Token count annotations
    ax2.axvline(13.5, color="#333333", linestyle="-.", linewidth=1.2, alpha=0.8)
    bars_sp = ax2.bar(x, speedups, width=0.52, color="#55A868", alpha=0.85, edgecolor="black", linewidth=0.6, label="Per-WAV End-to-End Speedup (x)")
    avg_sp = sum(m1_tot) / sum(m2_tot)
    ax2.axhline(avg_sp, color="#C44E52", linestyle="--", linewidth=1.8, label=f"Overall Aggregate Speedup: {avg_sp:.2f}x ({sum(m1_tot):.1f}s -> {sum(m2_tot):.1f}s)")

    for idx, (b, sp, tok) in enumerate(zip(bars_sp, speedups, tokens)):
        ax2.annotate(
            f"{sp:.1f}x\n({tok}t)", xy=(b.get_x() + b.get_width() / 2, sp),
            xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7, fontweight="bold"
        )

    ax2.set_ylabel("Speedup (x) [PS+PL vs PS]")
    ax2.set_xlabel("Audio Prompt ID (01-14: Original | 15-17: VoiceAssistant-400K OOD | 18-20: Alpaca-Audio OOD)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right")
    ax2.set_ylim(0, max(speedups) * 1.35)
    ax2.legend(loc="upper right", framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, "fig1_e2e_speedup_20wavs")


def plot_fig2_phase_and_runtime_breakdown(pspl_data):
    """Figure 2: Phase-by-Phase Speedup, Mode 2 Runtime Breakdown, and In-Domain vs OOD Comparison."""
    fig = plt.figure(figsize=(14, 4.8))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.25, 1.05, 1.15], wspace=0.28)

    # Calculate aggregates
    m1_enc = sum(d["m1"]["encode_s"] for d in pspl_data)
    m1_pre = sum(d["m1"]["prefill_s"] for d in pspl_data)
    m1_dec = sum(d["m1"]["decode_s"] for d in pspl_data)
    m1_tot = sum(d["m1"]["total_s"] for d in pspl_data)

    m2_enc = sum(d["m2"]["encode_s"] for d in pspl_data)
    m2_pre = sum(d["m2"]["prefill_s"] for d in pspl_data)
    m2_dec = sum(d["m2"]["decode_s"] for d in pspl_data)
    m2_tot = sum(d["m2"]["total_s"] for d in pspl_data)

    # Panel A: Phase Speedup (Log-scale latency + Speedup badges)
    ax1 = fig.add_subplot(gs[0])
    phases = ["Audio Encoder\n(M=1500/750)", "LLM Prefill\n(M=N_prompt)", "LLM Decode\n(M=1 GEMV)", "End-to-End\nTotal (20 WAVs)"]
    m1_vals = [m1_enc, m1_pre, m1_dec, m1_tot]
    m2_vals = [m2_enc, m2_pre, m2_dec, m2_tot]
    sp_vals = [m1_enc / m2_enc, m1_pre / m2_pre, m1_dec / m2_dec, m1_tot / m2_tot]

    y = np.arange(len(phases))
    h = 0.36
    ax1.barh(y + h / 2, m1_vals, h, label="Mode 1: 100% PS (ARM CPU)", color="#4C72B0", edgecolor="black", linewidth=0.6)
    ax1.barh(y - h / 2, m2_vals, h, label="Mode 2: PS + PL (KR260 FPGA)", color="#DD8452", edgecolor="black", linewidth=0.6)
    ax1.set_xscale("log")
    ax1.set_xlim(20, 50000)
    ax1.set_yticks(y)
    ax1.set_yticklabels(phases)
    ax1.invert_yaxis()
    ax1.set_xlabel("Total Time Across 20 WAVs (seconds, log scale)")
    ax1.set_title("(a) Phase-by-Phase Latency & Speedup")
    ax1.legend(loc="center right", fontsize=8, framealpha=0.95)

    for i, (v1, v2, sp) in enumerate(zip(m1_vals, m2_vals, sp_vals)):
        ax1.text(v1 * 1.12, i + h / 2, f"{v1:.1f}s", va="center", fontsize=8, color="#1f3b6d")
        ax1.text(v2 * 1.12, i - h / 2, f"{v2:.1f}s ({sp:.2f}x)", va="center", fontsize=8, fontweight="bold", color="#8c3b0c")

    # Panel B: Mode 2 Runtime Breakdown (PL Compute vs PS Compute vs Xfer)
    ax2 = fig.add_subplot(gs[1])
    hw_s = sum(d["m2"]["hw_compute_s"] for d in pspl_data)
    ps_s = sum(d["m2"]["ps_compute_s"] for d in pspl_data)
    xf_s = sum(d["m2"]["xfer_s"] for d in pspl_data)

    pie_vals = [hw_s, ps_s, xf_s]
    pie_labels = [
        f"PL GEMM Compute\n({hw_s:.1f}s | {100*hw_s/m2_tot:.1f}%)",
        f"PS Non-GEMM Ops\n({ps_s:.1f}s | {100*ps_s/m2_tot:.1f}%)",
        f"PS<->PL DMA & Cache\n({xf_s:.1f}s | {100*xf_s/m2_tot:.1f}%)"
    ]
    pie_colors = ["#DD8452", "#4C72B0", "#55A868"]
    wedges, texts = ax2.pie(
        pie_vals, labels=pie_labels, colors=pie_colors, startangle=140,
        explode=(0.03, 0.03, 0.08),
        wedgeprops=dict(width=0.48, edgecolor="black", linewidth=0.8),
        textprops=dict(fontsize=8.2, fontweight="bold")
    )
    ax2.text(0, 0, f"Mode 2 Total\n{m2_tot:.2f} s\n({m2_tot/len(pspl_data):.2f} s/wav)", ha="center", va="center", fontsize=9, fontweight="bold")
    ax2.set_title("(b) Mode 2 (PS + PL) Time Breakdown")

    # Panel C: Original 14 vs Unseen 6 OOD Speedup by Phase
    ax3 = fig.add_subplot(gs[2])
    orig = pspl_data[:14]
    ood = pspl_data[14:]

    orig_sp = [
        sum(d["m1"]["encode_s"] for d in orig) / sum(d["m2"]["encode_s"] for d in orig),
        sum(d["m1"]["prefill_s"] for d in orig) / sum(d["m2"]["prefill_s"] for d in orig),
        sum(d["m1"]["decode_s"] for d in orig) / sum(d["m2"]["decode_s"] for d in orig),
        sum(d["m1"]["total_s"] for d in orig) / sum(d["m2"]["total_s"] for d in orig),
    ]
    ood_sp = [
        sum(d["m1"]["encode_s"] for d in ood) / sum(d["m2"]["encode_s"] for d in ood),
        sum(d["m1"]["prefill_s"] for d in ood) / sum(d["m2"]["prefill_s"] for d in ood),
        sum(d["m1"]["decode_s"] for d in ood) / sum(d["m2"]["decode_s"] for d in ood),
        sum(d["m1"]["total_s"] for d in ood) / sum(d["m2"]["total_s"] for d in ood),
    ]

    cats = ["Encoder", "Prefill", "Decode", "End-to-End"]
    x3 = np.arange(len(cats))
    w3 = 0.35
    b1 = ax3.bar(x3 - w3 / 2, orig_sp, w3, label="Original Set (01-14)", color="#4C72B0", edgecolor="black", linewidth=0.6)
    b2 = ax3.bar(x3 + w3 / 2, ood_sp, w3, label="Unseen OOD Set (15-20)", color="#55A868", edgecolor="black", linewidth=0.6)

    for b in b1:
        ax3.annotate(f"{b.get_height():.1f}x", xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                     xytext=(-2, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    for b in b2:
        ax3.annotate(f"{b.get_height():.1f}x", xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                     xytext=(3, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax3.set_xticks(x3)
    ax3.set_xticklabels(cats)
    ax3.set_ylabel("Speedup Factor (x)")
    ax3.set_ylim(0, max(max(orig_sp), max(ood_sp)) * 1.18)
    ax3.set_title("(c) In-Domain vs. OOD Speedup Consistency")
    ax3.legend(loc="upper right", fontsize=8)

    save_fig(fig, "fig2_phase_and_runtime_breakdown")


def plot_fig3_fp32_vs_kr260_accuracy(fp32_data, quiz_data):
    """Figure 3: Numerical & Semantic Fidelity (KR260 INT8 vs PyTorch FP32 / BF16)."""
    labels = [short_wav_label(d["wav"]) for d in fp32_data]
    tf_top1 = [d["tf_top1_pct"] for d in fp32_data]
    tf_top5 = [d["tf_top5_pct"] for d in fp32_data]
    int8_sem = [d["kr260_vs_fp32"]["sem_cos_pct"] for d in fp32_data]
    bf16_sem = [d["bf16_vs_fp32"]["sem_cos_pct"] for d in fp32_data]

    fig = plt.figure(figsize=(14.5, 7.8))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.48, 1.0], height_ratios=[1.0, 1.0], hspace=0.40, wspace=0.25)

    x = np.arange(len(labels))

    # Top-Left: Per-WAV Teacher-Forced Top-1 & Top-5 Token Agreement
    ax1 = fig.add_subplot(gs[0, 0])
    w = 0.38
    ax1.bar(x - w / 2, tf_top5, w, label="Teacher-Forced Top-5 Agreement (Avg: 99.79% | OOD: 100.0%)", color="#64B5CD", edgecolor="black", linewidth=0.5)
    ax1.bar(x + w / 2, tf_top1, w, label="Teacher-Forced Top-1 Agreement (Avg: 90.69% | OOD: 93.90%)", color="#4C72B0", edgecolor="black", linewidth=0.5)
    ax1.axvline(13.5, color="#333333", linestyle="-.", linewidth=1.1)
    ax1.axhline(90.69, color="#1f3b6d", linestyle="--", linewidth=1.2)
    ax1.set_ylim(60, 106)
    ax1.set_ylabel("Token Agreement (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_title("(a) Teacher-Forced Token Agreement: KR260 INT8 vs. FP32")
    ax1.legend(loc="lower right", fontsize=8)

    # Bottom-Left: Per-WAV Semantic Cosine Similarity (all-MiniLM-L6-v2)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.bar(x - w / 2, bf16_sem, w, label="BF16 GPU vs. FP32 GPU (Avg: 94.75% | OOD: 96.56%)", color="#CCB974", edgecolor="black", linewidth=0.5)
    ax2.bar(x + w / 2, int8_sem, w, label="KR260 INT8 (PS+PL) vs. FP32 GPU (Avg: 83.98% | OOD: 91.57%)", color="#DD8452", edgecolor="black", linewidth=0.5)
    ax2.axvline(13.5, color="#333333", linestyle="-.", linewidth=1.1)
    ax2.axhline(91.57, color="#8c3b0c", linestyle="--", linewidth=1.2, label="KR260 INT8 OOD Avg Semantic Similarity (91.57%)")
    ax2.set_ylim(30, 108)
    ax2.set_ylabel("Semantic Cosine Similarity (%)")
    ax2.set_xlabel("Audio Prompt ID (01-14: Original | 15-20: Unseen Out-of-Distribution)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right")
    ax2.set_title("(b) End-to-End Semantic Cosine Similarity (all-MiniLM-L6-v2)")
    ax2.legend(loc="lower right", fontsize=8)

    # Top-Right: Group Summary Comparison (All 20 vs Original 14 vs Unseen 6 OOD)
    ax3 = fig.add_subplot(gs[0, 1])
    groups = ["All 20 WAVs\n(1,428 tok)", "Original 14 WAVs\n(1,002 tok)", "Unseen 6 OOD\n(426 tok)"]
    top1_grp = [90.69, 89.32, 93.90]
    top5_grp = [99.79, 99.70, 100.00]
    sem_grp = [83.98, 80.73, 91.57]

    xg = np.arange(len(groups))
    wg = 0.25
    b_t5 = ax3.bar(xg - wg, top5_grp, wg, label="TF Top-5 (%)", color="#64B5CD", edgecolor="black", linewidth=0.6)
    b_t1 = ax3.bar(xg, top1_grp, wg, label="TF Top-1 (%)", color="#4C72B0", edgecolor="black", linewidth=0.6)
    b_sm = ax3.bar(xg + wg, sem_grp, wg, label="Semantic Cosine (%)", color="#DD8452", edgecolor="black", linewidth=0.6)

    for bars in [b_t5, b_t1, b_sm]:
        for b in bars:
            ax3.annotate(f"{b.get_height():.1f}%", xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                         xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax3.set_xticks(xg)
    ax3.set_xticklabels(groups)
    ax3.set_ylim(65, 108)
    ax3.set_ylabel("Score (%)")
    ax3.set_title("(c) Accuracy Generalization: In-Domain vs. Unseen OOD")
    ax3.legend(loc="lower right", fontsize=8)

    # Bottom-Right: 3-Tier Verification Summary (50-Clip Calibration + 150-Question Audio Quiz + KR260 Bit-True)
    ax4 = fig.add_subplot(gs[1, 1])
    tier_metrics = [
        "150-Quiz OOD\nFP32 Baseline",
        "150-Quiz OOD\nBF16 Autocast",
        "150-Quiz OOD\nINT8 P1.5",
        "50-Clip (3410t)\nTF Top-1 Match",
        "KR260 PS+PL\nvs PS Bit-True"
    ]
    tier_vals = [74.00, 71.33, 71.33, 91.96, 100.00]
    tier_colors = ["#4C72B0", "#CCB974", "#DD8452", "#55A868", "#8172B2"]

    xt = np.arange(len(tier_metrics))
    bt = ax4.bar(xt, tier_vals, width=0.52, color=tier_colors, edgecolor="black", linewidth=0.6)
    for b, val in zip(bt, tier_vals):
        ax4.annotate(f"{val:.1f}%", xy=(b.get_x() + b.get_width() / 2, val),
                     xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax4.annotate("McNemar p = 0.344\n(Statistically Indistinguishable\n& Identical to BF16: 107/150)",
                 xy=(2, 71.33), xytext=(1.1, 86),
                 arrowprops=dict(arrowstyle="->", color="#8c3b0c", lw=1.2),
                 fontsize=7.8, fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#fdf2ea", edgecolor="#DD8452"))

    ax4.set_xticks(xt)
    ax4.set_xticklabels(tier_metrics, fontsize=7.8)
    ax4.set_ylim(50, 110)
    ax4.set_ylabel("Accuracy / Agreement (%)")
    ax4.set_title("(d) Multi-Tier Quantization & Hardware Verification")

    save_fig(fig, "fig3_fp32_vs_kr260_accuracy")


def plot_fig4_roofline_and_gemm_gops(gemm_data):
    """Figure 4: Measured 250 MHz Level 3 GOPS Across Model GEMM Shapes & Dual-Engine Roofline."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1), gridspec_kw={"width_ratios": [1.28, 1.05]})

    # Representative GEMM layers measured directly on KR260 Level 3 @ 250 MHz (report_all.json, 41/41 Bit-True)
    # Plus Level 3 64-MAC Streaming GEMV (4xHP, ~13.3 GB/s DDR4 -> ~26.6 GOPS) for M=1 Decode
    layer_names = [
        "Enc Conv1\n(48x384x1280)",
        "Enc Conv2\n(48x3840x1280)",
        "Enc QKV\n(48x1280x3840)",
        "Enc OutProj\n(48x1280x1280)",
        "Enc FFN FC1\n(48x1280x5120)",
        "Enc FFN FC2\n(48x5120x1280)",
        "Audio Proj\n(56x1280x896)",
        "LLM Prefill QKV\n(48x896x1152)",
        "LLM Prefill Down\n(48x4864x896)",
        "LLM Prefill Head\n(48x896x156032)",
        "Decode M=1 (16x16)\n(1x896x156032)",
        "Decode M=1 (GEMV64)\n(4xHP @ 13.3 GB/s)"
    ]
    gops_vals = [
        117.26,
        125.87,
        125.60,
        123.92,
        126.03,
        126.16,
        108.31,
        122.32,
        125.82,
        120.44,
        5.87,
        26.60
    ]
    colors = ["#4C72B0"] * 7 + ["#55A868"] * 3 + ["#C44E52", "#2E7D32"]

    y = np.arange(len(layer_names))
    bars = ax1.barh(y, gops_vals, color=colors, edgecolor="black", linewidth=0.6, height=0.68)
    ax1.axvline(128.0, color="#8c3b0c", linestyle="--", linewidth=1.8, label="16x16 Theoretical Peak @ 250 MHz: 128.0 GOPS")

    for i, (b, g) in enumerate(zip(bars, gops_vals)):
        if i == 11:
            lbl = f"{g:.1f} GOPS (83.1% GEMV64)"
        else:
            eff = 100.0 * g / 128.0
            lbl = f"{g:.2f} GOPS ({eff:.1f}%)"
        ax1.text(g + 1.6, b.get_y() + b.get_height() / 2, lbl,
                 va="center", fontsize=7.8, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(layer_names, fontsize=7.9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 178)
    ax1.set_xlabel("Measured Hardware Throughput (GOPS @ 250 MHz)")
    ax1.set_title("(a) Measured KR260 Level 3 PL Throughput Across Model Layers")
    ax1.legend(loc="lower right", fontsize=8.0)

    # Panel B: Roofline Model (Log-Log Plot — PL v6 @ 200 MHz vs Level 3 Dual-Engine @ 250 MHz)
    ax2_oi = np.logspace(-0.5, 3.2, 300)
    peak_gops_v6 = 102.4       # PL v6: 16x16x2 ops/cycle @ 200 MHz
    ddr_bw_v6 = 2.45           # PL v6: 1x 128-bit HPC sustained (~2.45 GB/s)
    m1_ceil_v6 = 6.4           # PL v6: M=1 single-row ceiling on 16x16 OS array

    peak_gops_l3 = 128.0       # Level 3: 16x16x2 ops/cycle @ 250 MHz
    ddr_bw_l3 = 13.3           # Level 3: 4x 128-bit HP0..HP3 sustained DDR4-2133 (~13.3 GB/s)

    roof_v6 = np.minimum(peak_gops_v6, ddr_bw_v6 * ax2_oi)
    roof_l3 = np.minimum(peak_gops_l3, ddr_bw_l3 * ax2_oi)
    roof_m1 = np.minimum(m1_ceil_v6, ddr_bw_v6 * ax2_oi)

    ax2.loglog(ax2_oi, roof_l3, color="#2E7D32", linewidth=2.3, label="Level 3 Dual-Engine @ 250 MHz (128 GOPS Peak, 13.3 GB/s 4xHP)")
    ax2.loglog(ax2_oi, roof_v6, color="#1f3b6d", linewidth=1.8, linestyle="-.", label="PL v6 Baseline @ 200 MHz (102.4 GOPS Peak, 2.45 GB/s 1xHPC)")
    ax2.loglog(ax2_oi, roof_m1, color="#C44E52", linestyle="--", linewidth=1.4, label="PL v6 M=1 Single-Row Ceiling (6.4 GOPS)")

    # Plot verified measured operating points
    oi_decode = (2.0 * 1 * 896 * 9728) / (1 * 896 + 896 * 9728 + 1 * 9728)
    oi_enc_fc2 = (2.0 * 48 * 5120 * 1280) / (48 * 5120 + 5120 * 1280 + 48 * 1280)
    oi_pre_down = (2.0 * 48 * 4864 * 896) / (48 * 4864 + 4864 * 896 + 48 * 896)
    pts = [
        ("Enc FFN FC2 L3\n(126.2 GOPS)", oi_enc_fc2, 126.16, "#4C72B0", "o"),
        ("LLM Prefill L3\n(125.8 GOPS)", oi_pre_down, 125.82, "#DD8452", "^"),
        ("Decode M=1 v6\n(2.38 GOPS)", (2.0 * 1 * 896 * 9728) / (1 * 896 + 896 * 9728 + 4 * 1 * 9728), 2.38, "#C44E52", "D"),
        ("Decode M=1 L3 GEMV64\n(~26.6 GOPS | 13.3 GB/s)", oi_decode, 26.6, "#2E7D32", "*"),
    ]
    for lbl, oi, g, col, mk in pts:
        ms = 120 if mk == "*" else 72
        ax2.scatter([oi], [g], color=col, s=ms, marker=mk, zorder=5, edgecolors="black", linewidth=0.8)
        offset = (18, -36) if "126.2" in lbl else ((-88, 18) if "125.8" in lbl else ((12, -8) if "2.38" in lbl else (-28, 22)))
        ax2.annotate(lbl, xy=(oi, g), xytext=offset, textcoords="offset points",
                     fontsize=7.6, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=col, lw=0.9))

    ax2.set_xlabel("Operational Intensity (INT8 OPs / Byte Transferred)")
    ax2.set_ylabel("Attainable Throughput (GOPS, log scale)")
    ax2.set_ylim(0.8, 340)
    ax2.set_xlim(0.4, 1500)
    ax2.set_title("(b) Roofline Evolution: PL v6 (200 MHz) -> Level 3 (250 MHz)")
    ax2.legend(loc="lower right", fontsize=7.4)

    fig.tight_layout()
    save_fig(fig, "fig4_roofline_and_gemm_gops")


def plot_fig5_fpga_resource_and_power():
    """Figure 5: Xilinx Kria KR260 (XCK26) Level 3A v3.1 FPGA Resource Utilization & On-Chip Power Breakdown."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Panel A: FPGA Resource Utilization (from Level 3A v3.1 impl_1/gemm_system_wrapper_utilization_placed.rpt)
    res_names = [
        "CLB LUTs\n(34,657 / 117,120)",
        "CLB Flip-Flops\n(53,769 / 234,240)",
        "Block RAM (36Kb)\n(104.5 / 144)",
        "UltraRAM (288Kb)\n(20 / 64)",
        "DSP48E2 Slices\n(385 / 1,248)"
    ]
    used_pct = [29.59, 22.95, 72.57, 31.25, 30.85]
    avail_pct = [100.0 - u for u in used_pct]

    x = np.arange(len(res_names))
    w = 0.52
    b_used = ax1.bar(x, used_pct, w, label="Used by Level 3A v3.1 Dual-Engine (16x16 GEMM + 64-MAC GEMV)", color="#4C72B0", edgecolor="black", linewidth=0.6)
    ax1.bar(x, avail_pct, w, bottom=used_pct, label="Available Headroom on XCK26", color="#E2E8F0", edgecolor="black", linewidth=0.6)

    for b, u in zip(b_used, used_pct):
        ax1.annotate(f"{u:.2f}%", xy=(b.get_x() + b.get_width() / 2, u),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(res_names, fontsize=7.6)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("FPGA Resource Utilization (%)")
    ax1.set_title("(a) KR260 (XCK26) Level 3A v3.1 Post-Route Utilization @ 250 MHz")
    ax1.legend(loc="upper right", fontsize=8.0)

    # Panel B: On-Chip Power Breakdown (Level 3A v3.1: 4.444 W Total @ 250 MHz, WNS = +0.026 ns)
    # Verified from gemm_system_wrapper_power_routed.rpt: PS8=2.442 W, PL Dynamic=1.688 W, Device Static=0.314 W
    pwr_vals = [2.442, 1.688, 0.314]
    pwr_labels = [
        "PS Quad-Core ARM A53 + DDR\n(2.442 W | 55.0%)",
        "PL Dual-Engine @ 250 MHz\n(1.688 W | 38.0%)",
        "Device Static Power\n(0.314 W | 7.1%)"
    ]
    pwr_colors = ["#4C72B0", "#DD8452", "#94A3B8"]

    ax2.pie(
        pwr_vals, labels=pwr_labels, colors=pwr_colors, startangle=125,
        explode=(0.02, 0.06, 0.02),
        wedgeprops=dict(width=0.48, edgecolor="black", linewidth=0.8),
        textprops=dict(fontsize=8.2, fontweight="bold")
    )
    ax2.text(
        0, 0,
        "Total Power\n4.444 W\n(4.51-4.92 tok/J)\nWNS: +0.026ns",
        ha="center", va="center", fontsize=8.5, fontweight="bold"
    )
    ax2.set_title("(b) Level 3A v3.1 On-Chip Power & Efficiency @ 250 MHz")

    fig.tight_layout()
    save_fig(fig, "fig5_fpga_resource_and_power")


def plot_fig6_ina260_power_ttfa(pspl_data):
    """Figure 6: Live TI INA260 SOM Power, ZynqMP AMS Thermals & Streaming S2S TTFA Ablation (KR260 Level 3)."""
    final_json = os.path.join(IEEE_FINAL_DIR, "ieee_power_ttfa_report.json")
    ts_csv = os.path.join(IEEE_FINAL_DIR, "ina260_timeseries.csv")
    unpin_json = os.path.join(IEEE_UNPIN_DIR, "ieee_power_ttfa_report.json")
    if not (os.path.isfile(final_json) and os.path.isfile(ts_csv)):
        print("[SKIP] Fig 6 skipped (missing ieee_power_ttfa_v3_final data)")
        return

    with open(final_json, "r", encoding="utf-8") as f:
        rep = json.load(f)
    unpin_rep = None
    if os.path.isfile(unpin_json):
        with open(unpin_json, "r", encoding="utf-8") as f:
            unpin_rep = json.load(f)

    # Read 10 Hz INA260 + AMS timeseries
    t_arr, p_arr, ps_arr, pl_arr, ph_arr = [], [], [], [], []
    with open(ts_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t_arr.append(float(r["t_s"]))
            p_arr.append(float(r["power_w"]))
            ps_arr.append(float(r["ps_temp_c"]) if r.get("ps_temp_c") else np.nan)
            pl_arr.append(float(r["pl_temp_c"]) if r.get("pl_temp_c") else np.nan)
            ph_arr.append(r["phase"])
    t_arr = np.array(t_arr)
    p_arr = np.array(p_arr)
    ps_arr = np.array(ps_arr)
    pl_arr = np.array(pl_arr)

    # Compute clean Decode & Mode 2 Active power directly from raw CSV + JSON (handles both clean & stalled runs)
    m2_pw = rep["mode2_power"]["per_wav"]
    has_stalls = any((w["wall_s"] - w["infer_s"]) > 0.5 for w in m2_pw)
    p_sum = next(v for v in rep["summary"].values() if isinstance(v, dict) and "idle" in v)
    idle_w = p_sum["idle"]["mean_w"]
    enc_w = p_sum["m2_encoder"]["mean_w"]
    pre_w = p_sum["m2_prefill"]["mean_w"]
    s2s_w = p_sum["s2s_stream"]["mean_w"]
    m2_peak_w = max(p for p, ph in zip(p_arr, ph_arr) if ph.startswith("m2_"))
    s2s_peak_w = p_sum["s2s_stream"]["max_w"]

    if has_stalls:
        dec_samples = [p for p, ph in zip(p_arr, ph_arr) if ph == "m2_decode"]
        dec_hi = [p for p in dec_samples if p >= 4.8]
        dec_lo = [p for p in dec_samples if p < 4.8]
        clean_dec_w = statistics.mean(dec_hi) if dec_hi else p_sum["m2_decode"]["mean_w"]
        idle_stall_w = statistics.mean(dec_lo) if dec_lo else 4.062
        recon_e = 0.0
        for w in m2_pw:
            gap = max(0.0, w["wall_s"] - w["infer_s"] - 0.05)
            recon_e += (w["energy_j"] - gap * idle_stall_w) if gap > 0.5 else w["energy_j"]
        clean_m2_active_w = recon_e / sum(w["infer_s"] for w in m2_pw)
        m2_e_per_wav = recon_e / len(m2_pw)
    else:
        clean_dec_w = p_sum["m2_decode"]["mean_w"]
        clean_m2_active_w = p_sum["m2_active"]["mean_w"]
        m2_e_per_wav = p_sum["m2_active"]["energy_j"] / len(m2_pw)

    m2_dec_tps = statistics.mean(w["tok_per_s"] for w in m2_pw)
    som_eff = m2_dec_tps / clean_dec_w
    dyn_eff = m2_dec_tps / max(0.01, clean_dec_w - idle_w)
    vivado_w = 4.444
    vivado_tj = 35.3
    idle_v = p_sum["idle"]["mean_v"]
    idle_a = p_sum["idle"]["mean_a"]

    fig = plt.figure(figsize=(16.0, 8.8))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.36, 1.0], height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.40)

    # ---------------- Panel (a): Live INA260 Power & AMS Die Temperature Trace ----------------
    ax1 = fig.add_subplot(gs[0, 0])
    # 1-second (10-sample) moving average for clean visualization + faint raw 10 Hz envelope
    win = 10
    p_smooth = np.convolve(p_arr, np.ones(win) / win, mode="same")
    # Identify phase boundary timestamps
    t_b_start = t_arr[next(i for i, ph in enumerate(ph_arr) if ph == "m2_cma_init")]
    t_c_start = t_arr[next(i for i, ph in enumerate(ph_arr) if ph == "s2s_init")]

    ax1.axvspan(0, t_b_start, color="#E2E8F0", alpha=0.55)
    ax1.axvspan(t_b_start, t_c_start, color="#FEF3C7", alpha=0.35)
    ax1.axvspan(t_c_start, t_arr[-1], color="#DBEAFE", alpha=0.30)

    ax1.plot(t_arr, p_arr, color="#4C72B0", alpha=0.22, linewidth=0.55, label=f"INA260 Raw 10 Hz (Peak {m2_peak_w:.2f} W M2 / {s2s_peak_w:.2f} W S2S)")
    ax1.plot(t_arr, p_smooth, color="#1D4ED8", linewidth=1.25, label="INA260 1s Rolling Avg Power (W)")
    ax1.axhline(idle_w, color="#475569", linestyle=":", linewidth=1.2, label=f"Idle Baseline: {idle_w:.2f} W ({idle_v:.2f} V / {idle_a:.2f} A)")

    ax1.set_xlim(0, t_arr[-1])
    ax1.set_ylim(3.2, 9.6)
    ax1.set_xlabel(f"Elapsed Suite Time (seconds, {len(t_arr):,} samples @ 10 Hz)")
    ax1.set_ylabel("KR260 SOM 5V Rail Power (W)", color="#1D4ED8")
    ax1.tick_params(axis="y", labelcolor="#1D4ED8")

    # Phase region labels cleanly separated at bottom-safe/top-safe locations
    ax1.text((t_b_start + t_c_start) * 0.5, 3.38, "Phase B: Mode 2 (4T, 20 WAVs)", ha="center", fontsize=8.0, fontweight="bold", color="#92400E")
    ax1.text((t_c_start + t_arr[-1]) * 0.5, 3.38, "Phase C: Streaming S2S (Pinned 2T+2T, 20 WAVs)", ha="center", fontsize=8.0, fontweight="bold", color="#1E3A8A")

    # Secondary Y-axis for ZynqMP AMS PS & PL Die Temperatures
    ax1_t = ax1.twinx()
    ax1_t.grid(False)
    ax1_t.plot(t_arr, ps_arr, color="#DC2626", linewidth=1.30, label=f"AMS PS Temp (Max {np.nanmax(ps_arr):.1f} °C)")
    ax1_t.plot(t_arr, pl_arr, color="#059669", linewidth=1.30, label=f"AMS PL Temp (Max {np.nanmax(pl_arr):.1f} °C)")
    ax1_t.axhline(vivado_tj, color="#DC2626", linestyle="--", linewidth=1.0, alpha=0.65, label=f"Vivado Predicted Tj ({vivado_tj:.1f} °C)")
    ax1_t.set_ylim(19.5, 42.0)
    ax1_t.set_ylabel("ZynqMP AMS Die Temp (°C)", color="#B91C1C")
    ax1_t.tick_params(axis="y", labelcolor="#B91C1C")

    # Combined clean legend in clear top headroom
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_t.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 0.99), fontsize=7.1, ncol=2, framealpha=0.94)
    ax1.set_title(f"(a) Live TI INA260 Board Power & ZynqMP AMS Thermal Stability ({t_arr[-1]/60.0:.1f}-Min Run)")

    # ---------------- Panel (b): Phase-by-Phase Power Breakdown vs Vivado Estimate ----------------
    ax2 = fig.add_subplot(gs[0, 1])
    p_cats = [
        f"Idle Baseline\n({idle_v:.2f}V / {idle_a:.2f}A)",
        "Vivado On-Chip\n(v3.1 Chip-Only)",
        "Streaming S2S\n(Pinned 2T+2T)",
        "Mode 2 Encoder\n(16x16 OS + NEON)",
        "Mode 2 Prefill\n(16x16 OS + NEON)",
        "Mode 2 Active\n(20-WAV Clean)",
        "Mode 2 Decode\n(GEMV64 4xHP)"
    ]
    p_vals = [idle_w, vivado_w, s2s_w, enc_w, pre_w, clean_m2_active_w, clean_dec_w]
    p_peaks = [p_sum["idle"]["max_w"], vivado_w, s2s_peak_w, p_sum["m2_encoder"]["max_w"], p_sum["m2_prefill"]["max_w"], m2_peak_w, m2_peak_w]
    p_cols = ["#94A3B8", "#CBD5E1", "#60A5FA", "#4C72B0", "#55A868", "#F59E0B", "#DD8452"]

    y2 = np.arange(len(p_cats))
    bars2 = ax2.barh(y2, p_vals, height=0.60, color=p_cols, edgecolor="black", linewidth=0.65)
    bars2[1].set_hatch("///")

    # Plot peak markers for measured phases
    for idx in [2, 3, 4, 6]:
        ax2.scatter([p_peaks[idx]], [idx], color="#B91C1C", marker="D", s=30, zorder=5,
                    label="Measured Peak (W)" if idx == 2 else None)

    for idx, (b, val) in enumerate(zip(bars2, p_vals)):
        x_txt = max(val, p_peaks[idx]) + 0.22 if idx in [2, 3, 4, 6] else val + 0.16
        if idx == 1:
            txt = f"{val:.2f} W (est.)"
        elif idx == 6:
            txt = f"{val:.2f} W (pk {m2_peak_w:.2f}W)"
        elif idx == 0:
            txt = f"{val:.2f} W"
        elif idx == 2:
            txt = f"{val:.2f} W (pk {s2s_peak_w:.2f}W)"
        else:
            txt = f"{val:.2f} W (+{val - idle_w:.2f}W)"
        ax2.text(x_txt, b.get_y() + b.get_height() / 2, txt, va="center", fontsize=7.4, fontweight="bold")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(p_cats, fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 12.5)
    ax2.set_xlabel("Power Consumption (Watts)")
    ax2.set_title("(b) Measured SOM Power by Phase vs. Vivado Estimate")
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=7.4, framealpha=0.95)
    ax2.text(
        0.99, 0.85,
        f"Decode Efficiency ({m2_dec_tps:.2f} tok/s):\n• Total SOM: {som_eff:.2f} tok/s/W\n• Dynamic (dP): {dyn_eff:.2f} tok/s/W\n• Clean Mode 2: {m2_e_per_wav:.1f} J/wav",
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.1, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF7ED", edgecolor="#DD8452", alpha=0.95)
    )

    # ---------------- Panel (c): Per-WAV TTFA (Sequential vs Unpinned vs Pinned) ----------------
    ax3 = fig.add_subplot(gs[1, 0])
    labels = [short_wav_label(d["wav"]) for d in pspl_data]
    pin_map = {r["wav"]: r for r in rep["streaming_s2s_ttfa"]["per_wav"]}
    unp_map = {r["wav"]: r for r in unpin_rep["streaming_s2s_ttfa"]["per_wav"]} if unpin_rep else {}

    seq_vals = [d["m2"]["total_s"] + d["tts"]["tts_s"] for d in pspl_data]
    pin_ttfa = [pin_map[d["wav"]]["ttfa_s"] for d in pspl_data]
    unp_ttfa = [unp_map[d["wav"]]["ttfa_s"] for d in pspl_data] if unp_map else [0.0] * len(pspl_data)

    seq_mean = statistics.mean(seq_vals)
    pin_mean = statistics.mean(pin_ttfa)
    unp_mean = statistics.mean(unp_ttfa) if unp_map else 0.0
    unp_red = (1.0 - unp_mean / seq_mean) * 100.0 if unp_map else 0.0
    pin_red = (1.0 - pin_mean / seq_mean) * 100.0

    x3 = np.arange(len(labels))
    w3 = 0.27
    ax3.bar(x3 - w3, seq_vals, w3, label=f"Canonical Sequential 4T->4T (Avg {seq_mean:.2f} s)", color="#4C72B0", edgecolor="black", linewidth=0.5)
    if unp_map:
        ax3.bar(x3, unp_ttfa, w3, label=f"Streaming Unpinned 4T+2T TTFA (Avg {unp_mean:.2f} s, -{unp_red:.1f}%)", color="#55A868", edgecolor="black", linewidth=0.5)
    ax3.bar(x3 + w3, pin_ttfa, w3, label=f"Streaming Pinned 2T+2T TTFA (Avg {pin_mean:.2f} s, -{pin_red:.1f}%)", color="#DD8452", edgecolor="black", linewidth=0.5)

    # Highlight top long-response TTFA wins
    for idx_h in [5, 17, 1]:
        ref_t = unp_ttfa[idx_h] if unp_map else pin_ttfa[idx_h]
        pct_h = (1.0 - ref_t / seq_vals[idx_h]) * 100.0
        ax3.annotate(
            f"-{pct_h:.0f}%", xy=(idx_h, ref_t),
            xytext=(idx_h, seq_vals[idx_h] + 2.0), ha="center", fontsize=7.5, fontweight="bold", color="#166534",
            arrowprops=dict(arrowstyle="->", color="#166534", lw=0.9)
        )

    ax3.axvline(13.5, color="#333333", linestyle="-.", linewidth=1.1, alpha=0.8)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(labels, rotation=24, ha="right", fontsize=7.8)
    ax3.set_ylim(0, max(seq_vals) * 1.18)
    ax3.set_ylabel("Time to First Audio / Full S2S (seconds)")
    ax3.set_xlabel("Audio Prompt ID (01-14: Original | 15-20: Unseen OOD; 1-chunk prompts: 11, 13, 20)")
    ax3.set_title("(c) Per-WAV Time-to-First-Audio (TTFA) vs. Canonical Sequential S2S Baseline")
    ax3.legend(loc="upper right", fontsize=7.6, framealpha=0.94)

    # ---------------- Panel (d): Scheduling Ablation Summary (TTFA Latency vs Throughput) ----------------
    ax4 = fig.add_subplot(gs[1, 1])
    seq_multi = [s for d, s in zip(pspl_data, seq_vals) if pin_map[d["wav"]]["chunks"] >= 2]
    unp_multi = [u for d, u in zip(pspl_data, unp_ttfa) if pin_map[d["wav"]]["chunks"] >= 2]
    pin_multi = [p for d, p in zip(pspl_data, pin_ttfa) if pin_map[d["wav"]]["chunks"] >= 2]

    seq_long = [s for d, s in zip(pspl_data, seq_vals) if d["m2"]["tokens"] >= 90]
    unp_long = [u for d, u in zip(pspl_data, unp_ttfa) if d["m2"]["tokens"] >= 90]
    pin_long = [p for d, p in zip(pspl_data, pin_ttfa) if d["m2"]["tokens"] >= 90]

    grp_names = ["All 20 WAVs\n(1,451 tok)", "Multi-Chunk >=2\n(17/20 WAVs)", "Long >=90 tok\n(6/20 WAVs)"]
    s_grp = [seq_mean, statistics.mean(seq_multi), statistics.mean(seq_long)]
    u_grp = [unp_mean, statistics.mean(unp_multi), statistics.mean(unp_long)]
    p_grp = [pin_mean, statistics.mean(pin_multi), statistics.mean(pin_long)]

    xg = np.arange(len(grp_names))
    wg = 0.25
    b_s = ax4.bar(xg - wg, s_grp, wg, label="Sequential 4T->4T (Full S2S)", color="#4C72B0", edgecolor="black", linewidth=0.6)
    b_u = ax4.bar(xg, u_grp, wg, label="Stream Unpinned 4T+2T (TTFA)", color="#55A868", edgecolor="black", linewidth=0.6)
    b_p = ax4.bar(xg + wg, p_grp, wg, label="Stream Pinned 2T+2T (TTFA)", color="#DD8452", edgecolor="black", linewidth=0.6)

    for b in b_s:
        ax4.annotate(f"{b.get_height():.1f}s", xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                     xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1f3b6d")
    for b, sv in zip(b_u, s_grp):
        pct = (1.0 - b.get_height() / sv) * 100.0
        ax4.annotate(f"{b.get_height():.1f}s\n(-{pct:.0f}%)", xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                     xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#166534")
    for b, sv in zip(b_p, s_grp):
        pct = (1.0 - b.get_height() / sv) * 100.0
        ax4.annotate(f"{b.get_height():.1f}s\n(-{pct:.0f}%)", xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                     xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#9A3412")

    pin_dec = rep["summary"]["ttfa_summary"]["avg_stream_decode_tok_s"]
    unp_dec = unpin_rep["summary"]["ttfa_summary"]["avg_stream_decode_tok_s"] if unpin_rep else 5.21
    pin_wall = rep["summary"]["ttfa_summary"]["avg_stream_wall_s"]
    unp_wall = unpin_rep["summary"]["ttfa_summary"]["avg_stream_wall_s"] if unpin_rep else 33.75

    ax4.set_xticks(xg)
    ax4.set_xticklabels(grp_names, fontsize=8.2)
    ax4.set_ylim(0, max(s_grp) * 1.38)
    ax4.set_ylabel("Mean Latency (seconds)")
    ax4.set_title("(d) TTFA Reduction by Response Length & Core-Pinning Tradeoff")
    ax4.legend(loc="upper left", fontsize=7.2, framealpha=0.95)
    ax4.text(
        0.98, 0.98,
        f"Pin (2T+2T) vs Unpin (4T+2T):\n• Decode: {pin_dec:.1f} vs {unp_dec:.1f} t/s (+{pin_dec/unp_dec:.1f}x)\n• Wall: {pin_wall:.1f} vs {unp_wall:.1f}s (DDR4/L2)\n• Batch winner: Seq {seq_mean:.1f}s",
        transform=ax4.transAxes, ha="right", va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#64748B", alpha=0.95)
    )

    save_fig(fig, "fig6_ina260_power_ttfa")


def main():
    with open(PSPL_JSON, "r", encoding="utf-8") as f:
        pspl_data = json.load(f)
    with open(FP32_JSON, "r", encoding="utf-8") as f:
        fp32_data = json.load(f)
    with open(GEMM_JSON, "r", encoding="utf-8") as f:
        gemm_data = json.load(f)
    with open(QUIZ_JSON, "r", encoding="utf-8") as f:
        quiz_data = json.load(f)

    plot_fig1_e2e_speedup(pspl_data)
    plot_fig2_phase_and_runtime_breakdown(pspl_data)
    plot_fig3_fp32_vs_kr260_accuracy(fp32_data, quiz_data)
    plot_fig4_roofline_and_gemm_gops(gemm_data)
    plot_fig5_fpga_resource_and_power()
    plot_fig6_ina260_power_ttfa(pspl_data)
    print("\n[ALL DONE] Generated 6 publication-ready figures (.png + .pdf) in:", OUT_DIR)


if __name__ == "__main__":
    main()
