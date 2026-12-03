#!/usr/bin/env python3
"""Generate publication-quality vector figures (PDF + 300 DPI PNG) from local A100 CSVs.

Usage (runs locally on CPU without a GPU):
    python3 scripts/plot_figures.py
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "results" / "benchmarks"
PROF = ROOT / "results" / "profiling"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Top-tier systems venue (ASPLOS / MICRO / MLSys / IEEEtran) typography & layout
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 10.8,
    "axes.labelsize": 10.8,
    "axes.titlesize": 11.0,
    "legend.fontsize": 9.5,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "axes.linewidth": 0.85,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.25,
    "grid.linewidth": 0.55,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Unified Morandi 4-hue publication palette matching Fig. 1 & Fig. 2 SVGs
C = {
    "navy": "#2C5E8A",      # FP16 Deep Slate Blue
    "teal": "#2A7B72",      # INT8 Muted Pine Teal
    "amber": "#B87333",     # CUDA / Triton Warm Ochre Amber
    "brick": "#A65E58",     # Harmonized Muted Terracotta (Eager FP16)
    "plum": "#6B4E84",      # Static Arena / Switchable Dusty Plum
    "slate": "#5A7D9A",     # Soft Intermediate Slate Blue
    "charcoal": "#222222",  # Typography dark charcoal
    "muted": "#5C6670",     # Eager Mixed / secondary annotations
    "light_bg": "#F9FAFB",
    "fp16_bg": "#EDF3F8",
    "int8_bg": "#EAF4F2",
    "arena_bg": "#F5F1F8",
    "kernel_bg": "#FCF6EE",
}

BASELINE_STYLE = {
    "PyTorch_Eager_FP16": (C["brick"], "o", "-", "PyTorch Eager (FP16)"),
    "PyTorch_Eager_Mixed": (C["muted"], "v", ":", "PyTorch Eager (Mixed)"),
    "Triton_Fused_cuBLAS_Mixed": (C["amber"], "^", "--", "Triton Fused + Mixed"),
    "Cpp_Static_FP16": (C["navy"], "s", "-", "C++ Static FP16"),
    "Cpp_Static_INT8": (C["teal"], "D", "-", "C++ Static INT8"),
    "Cpp_Runtime_Switchable": (C["plum"], "P", "-", "DualMoE (Switchable)"),
}

STRATEGY_STYLE = {
    "Static_FP16": (C["navy"], "o", "-", "Static FP16"),
    "Static_INT8": (C["teal"], "D", "--", "Static INT8"),
    "Mini_DynaMoE_Runtime_Switchable": (C["plum"], "s", "-", "DualMoE (Switchable)"),
    "Static_Calibration_A": (C["brick"], "^", ":", "Static Calibration (A)"),
    "DynaMo_Synthesized_Baseline": (C["amber"], "v", "-.", "Static Joint-Sig. Baseline"),
    "Mini_DynaMoE_Full_Runtime": (C["plum"], "s", "-", "DualMoE Full Runtime"),
}


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig: plt.Figure, stem: str) -> None:
    for suffix in ("pdf", "png"):
        path = FIG / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.close(fig)
    print(f"[plot] {stem}.pdf / .png")


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    fc: str,
    ec: str,
    title_size: float = 7.2,
    sub_size: float = 6.2,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.0,
        zorder=3,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.72,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=C["charcoal"],
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=C["muted"],
            linespacing=1.22,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=C["charcoal"],
            zorder=4,
        )


def _arrow(
    ax: plt.Axes,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    color: str = C["charcoal"],
    rad: float = 0.0,
    ls: str = "-",
) -> None:
    arrow = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=1.0,
        linestyle=ls,
        zorder=5,
    )
    ax.add_patch(arrow)


def fig0_system_architecture() -> None:
    """Multi-panel System Architecture: Pipeline + 8-Stream Timeline + 256B Arena (A100-SXM4-80GB)."""
    fig, ax = plt.subplots(figsize=(9.6, 4.45))
    ax.set_xlim(0.0, 13.0)
    ax.set_ylim(0.0, 6.05)
    ax.axis("off")

    ax.text(
        6.50, 5.84,
        "NVIDIA A100-SXM4-80GB, sm_80 — 0.92 ms E2E, 16.57x vs. PyTorch Eager",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["charcoal"],
    )

    panel_a = FancyBboxPatch(
        (0.08, 2.02), 12.84, 3.55,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor="#FCFCFD", edgecolor="#CFD8E3", linewidth=0.9, zorder=0,
    )
    ax.add_patch(panel_a)
    ax.text(
        0.26, 5.36, "(a) End-to-End Pipeline & 8-Stream Fork-Join Tensor Core Execution",
        ha="left", va="center", fontsize=7.6, fontweight="bold", color=C["navy"], zorder=2,
    )

    _box(
        ax, 0.24, 2.96, 1.32, 1.56,
        "Input", "X [N, H]\nLogits [N, E]\nFP16 / FP32",
        C["light_bg"], C["slate"], title_size=7.4, sub_size=6.0,
    )
    _box(
        ax, 1.84, 2.96, 2.04, 1.56,
        "K1: Router+Scan", "Warp Shuffle Top-K\nHillis-Steele Prefix\n0.23 ms (244.5x)",
        C["kernel_bg"], C["amber"], title_size=7.1, sub_size=5.9,
    )
    _box(
        ax, 4.16, 2.96, 2.12, 1.56,
        "K2: Quant+Perm", "Single-Pass Reg Cache\nfloat4 / int4 (16B)\n-89.8% DRAM Traffic",
        C["kernel_bg"], C["amber"], title_size=7.1, sub_size=5.9,
    )

    tl_x, tl_y, tl_w, tl_h = 6.60, 2.24, 3.68, 2.92
    tl_frame = FancyBboxPatch(
        (tl_x, tl_y), tl_w, tl_h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#FFFFFF", edgecolor=C["slate"], linewidth=1.0, zorder=2,
    )
    ax.add_patch(tl_frame)
    ax.text(
        tl_x + tl_w / 2, tl_y + tl_h - 0.22,
        "8-Stream Fork-Join cuBLAS (Non-Blocking)",
        ha="center", va="center", fontsize=6.4, fontweight="bold", color=C["charcoal"], zorder=4,
    )

    fork_x = tl_x + 0.62
    join_x = tl_x + tl_w - 0.34
    ax.plot([fork_x, fork_x], [tl_y + 0.34, tl_y + tl_h - 0.44], color=C["plum"], ls="--", lw=0.95, zorder=3)
    ax.plot([join_x, join_x], [tl_y + 0.34, tl_y + tl_h - 0.44], color=C["plum"], ls="--", lw=0.95, zorder=3)
    ax.text(fork_x, tl_y + 0.17, "fork_event", ha="center", va="center", fontsize=5.6, color=C["plum"], fontweight="bold")
    ax.text(join_x, tl_y + 0.17, "done_evt", ha="center", va="center", fontsize=5.6, color=C["plum"], fontweight="bold")

    stream_rows = [
        ("S0", C["navy"], C["fp16_bg"], 0.04, 1.05, "E0 FP16", 1.15, 0.92, "Down"),
        ("S1", C["teal"], C["int8_bg"], 0.04, 0.78, "E0 INT8", 0.88, 0.82, "Down"),
        ("S2", C["navy"], C["fp16_bg"], 0.08, 0.96, "E1 FP16", 1.10, 0.84, "Down"),
        ("S3", C["teal"], C["int8_bg"], 0.08, 0.76, "E1 INT8", 0.90, 0.82, "Down"),
        ("S4", C["navy"], C["fp16_bg"], 0.12, 0.88, "E2 FP16", 1.06, 0.78, "Down"),
        ("S5", C["teal"], C["int8_bg"], 0.12, 0.74, "E2 INT8", 0.92, 0.82, "Down"),
        ("S6", C["navy"], C["fp16_bg"], 0.16, 0.92, "E3 FP16", 1.14, 0.80, "Down"),
        ("S7", C["teal"], C["int8_bg"], 0.16, 0.76, "E3 INT8", 0.98, 0.82, "Down"),
    ]
    row_top = tl_y + tl_h - 0.56
    row_step = 0.255
    for idx, (sname, ec, fc, o1, w1, l1, o2, w2, l2) in enumerate(stream_rows):
        ry = row_top - idx * row_step
        ax.text(tl_x + 0.28, ry, sname, ha="center", va="center", fontsize=5.6, color=C["muted"], fontweight="bold")
        for ox, bw, blbl in ((o1, w1, l1), (o2, w2, l2)):
            rect = FancyBboxPatch(
                (fork_x + ox, ry - 0.095), bw, 0.19,
                boxstyle="round,pad=0.01,rounding_size=0.03",
                facecolor=fc, edgecolor=ec, linewidth=0.7, zorder=4,
            )
            ax.add_patch(rect)
            ax.text(fork_x + ox + bw / 2, ry, blbl, ha="center", va="center", fontsize=4.9, color=C["charcoal"], zorder=5)

    _box(
        ax, 10.56, 2.96, 2.20, 1.56,
        "K3: Unperm+Deq", "Lock-Free Gather\nfloat acc[8] -> float4\n1,146.6 GB/s (NCU)",
        C["kernel_bg"], C["amber"], title_size=7.1, sub_size=5.9,
    )

    _arrow(ax, (1.56, 3.74), (1.84, 3.74))
    _arrow(ax, (3.88, 3.74), (4.16, 3.74))
    _arrow(ax, (6.28, 3.96), (6.60, 4.18), color=C["navy"])
    _arrow(ax, (6.28, 3.52), (6.60, 3.30), color=C["teal"])
    _arrow(ax, (10.28, 4.18), (10.56, 3.96), color=C["navy"])
    _arrow(ax, (10.28, 3.30), (10.56, 3.52), color=C["teal"])

    panel_b = FancyBboxPatch(
        (0.08, 0.12), 12.84, 1.62,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=C["arena_bg"], edgecolor=C["plum"], linewidth=1.05, linestyle="--", zorder=1,
    )
    ax.add_patch(panel_b)
    ax.text(
        0.26, 1.50,
        "(b) 256B-Aligned Static Arena (Single cudaMalloc, 30 Slices, 0 B Peak Runtime Alloc)",
        ha="left", va="center", fontsize=7.4, fontweight="bold", color=C["plum"], zorder=2,
    )

    segs = [
        (0.30, 2.35, "FP16 Weights (3 Slices)\nw_gate / w_up / w_down", C["fp16_bg"], C["navy"]),
        (2.73, 2.15, "INT8 Weights (3 Slices)\nW8A8 Contiguous", C["int8_bg"], C["teal"]),
        (4.96, 1.55, "FP32 Scales\n(3 Slices)", "#FFF7E6", C["amber"]),
        (6.59, 2.05, "FP16 Workspace (5 Slices)\nIn / Gate / Up / Out / Final", C["fp16_bg"], C["navy"]),
        (8.72, 2.25, "INT8/INT32 Pool (7 Slices)\nIn / Scales / I32 / Act", C["int8_bg"], C["teal"]),
        (11.05, 1.65, "Router Meta\n(9 Slices)", "#FFFFFF", C["muted"]),
    ]
    tick_labels = ["Base (0x0)", "+off1", "+off2", "+off3", "+off4", "+off5"]
    for (sx, sw, slbl, sfc, sec), tlbl in zip(segs, tick_labels):
        _box(ax, sx, 0.44, sw, 0.82, slbl, "", sfc, sec, title_size=5.2)
        ax.text(sx, 0.27, tlbl, ha="left", va="center", fontsize=4.8, color=C["plum"])
    ax.text(12.70, 0.27, "Total (Aligned)", ha="right", va="center", fontsize=4.8, color=C["plum"])

    _arrow(ax, (5.22, 2.96), (5.22, 1.74), color=C["plum"], ls="--")
    _arrow(ax, (8.44, 1.74), (8.44, 2.24), color=C["plum"], ls="--")
    _arrow(ax, (11.66, 1.74), (11.66, 2.96), color=C["plum"], ls="--")

    save(fig, "fig0_system_architecture")


def fig_kernel_anatomy() -> None:
    """Two-panel GPU microarchitecture dataflow anatomy for Kernel 2 & Kernel 3 (A100 sm_80)."""
    fig, ax = plt.subplots(figsize=(9.6, 3.85))
    ax.set_xlim(0.0, 13.0)
    ax.set_ylim(0.0, 5.20)
    ax.axis("off")

    ax.text(
        6.50, 4.98,
        "GPU Microarchitecture Dataflow of Hand-Written Fused Memory-Bound Kernels (A100 sm_80)",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["charcoal"],
    )

    p_left = FancyBboxPatch(
        (0.08, 0.14), 6.26, 4.58,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor="#FCFDFE", edgecolor=C["navy"], linewidth=1.0, zorder=0,
    )
    ax.add_patch(p_left)
    ax.text(
        0.26, 4.48,
        "(a) Kernel 2: Single-Pass Register-Cached Quant + Permute",
        ha="left", va="center", fontsize=6.8, fontweight="bold", color=C["navy"], zorder=2,
    )

    _box(ax, 0.30, 3.38, 1.56, 0.82, "Global DRAM", "X [N, H] (FP16)\n1x Read Only", C["light_bg"], C["slate"], title_size=6.8, sub_size=5.7)
    _box(ax, 2.38, 3.38, 1.88, 0.82, "SM Register File", "float4 registers[VECS]\n(16 FP16 / thread)", C["kernel_bg"], C["amber"], title_size=6.7, sub_size=5.6)
    _box(ax, 4.56, 3.38, 1.56, 0.82, "Warp Shuffle", "SHFL.BFLY x5\n+ 8-warp Smem", C["arena_bg"], C["plum"], title_size=6.7, sub_size=5.6)

    _box(ax, 0.30, 1.74, 2.70, 0.96, "In-Register Quantization", "s_t = max(|x|) / 127.0\nalignas(16) int8_t packed[16]", "#FFF9EF", C["amber"], title_size=6.7, sub_size=5.7)
    _box(ax, 3.42, 1.74, 2.70, 0.96, "Dual-Pool Coalesced Store", "INT8 -> STG.E.128 (int4)\nFP16 -> STG.E.128 (float4)", C["int8_bg"], C["teal"], title_size=6.7, sub_size=5.7)

    _box(
        ax, 0.30, 0.34, 5.82, 0.96,
        "Hardware Counter Verification (Nsight Compute, A100-SXM4-80GB)",
        "DRAM Traffic: 90.64 MB -> 9.22 MB (-89.83% vs. Eager)\n"
        "Speedup: 17.57x vs. Eager, 3.04x vs. Triton  |  Saturation BW: 790.57 GB/s (50.96% mem)",
        C["fp16_bg"], C["navy"], title_size=6.4, sub_size=5.1,
    )

    _arrow(ax, (1.86, 3.79), (2.38, 3.79), color=C["navy"])
    ax.text(2.12, 4.04, "LDG.128", ha="center", va="center", fontsize=4.8, color=C["navy"], fontweight="bold")
    _arrow(ax, (4.26, 3.79), (4.56, 3.79), color=C["plum"])
    _arrow(ax, (5.34, 3.38), (1.65, 2.70), color=C["plum"], rad=-0.12)
    _arrow(ax, (3.32, 3.38), (1.65, 2.70), color=C["amber"])
    _arrow(ax, (3.00, 2.22), (3.42, 2.22), color=C["teal"])
    _arrow(ax, (4.77, 1.74), (4.77, 1.30), color=C["navy"], ls="--")

    p_right = FancyBboxPatch(
        (6.66, 0.14), 6.26, 4.58,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor="#FCFDFE", edgecolor=C["teal"], linewidth=1.0, zorder=0,
    )
    ax.add_patch(p_right)
    ax.text(
        6.84, 4.48,
        "(b) Kernel 3: Lock-Free Inverse Gather Unpermute + Dequant",
        ha="left", va="center", fontsize=6.8, fontweight="bold", color=C["teal"], zorder=2,
    )

    _box(ax, 6.88, 3.40, 1.76, 0.80, "FP16 Pool", "1x float4 load\n(LDG.E.128)", C["fp16_bg"], C["navy"], title_size=6.7, sub_size=5.6)
    _box(ax, 8.88, 3.40, 1.84, 0.80, "INT32 Acc Pool", "2x int4 loads\n(8x int32_t)", C["int8_bg"], C["teal"], title_size=6.7, sub_size=5.6)
    _box(ax, 10.96, 3.40, 1.74, 0.80, "Dual Scales", "s_t + 2x float4\nweight_scales", "#FFF7E6", C["amber"], title_size=6.7, sub_size=5.6)

    _box(
        ax, 6.88, 1.74, 3.42, 0.96,
        "Lock-Free SM Register Accumulator",
        "1 CTA / Token-Channel Tile  (Zero atomicAdd!)\nfloat acc[8] += gate_w * dequant(raw, s_t, s_w)",
        C["kernel_bg"], C["amber"], title_size=6.7, sub_size=5.6,
    )
    _box(
        ax, 10.62, 1.74, 2.08, 0.96,
        "Output [N, H]",
        "Pack FP32 -> FP16\n1x STG.E.128 (float4)",
        C["light_bg"], C["slate"], title_size=6.7, sub_size=5.6,
    )

    _box(
        ax, 6.88, 0.34, 5.82, 0.96,
        "Hardware Counter & SASS Verification (A100 sm_80, 184 Insts)",
        "Effective Bandwidth: 1,146.59 GB/s (56.23% Peak, 56.31% NCU Mem)\n"
        "SASS: 5xLDG.128, 1xSTG.128, 8xI2F, 8xFFMA, 16xFMUL, 12xF2FP  |  4.03x Eager, 3.08x Triton",
        C["int8_bg"], C["teal"], title_size=6.3, sub_size=4.9,
    )

    _arrow(ax, (7.76, 3.40), (8.20, 2.70), color=C["navy"])
    _arrow(ax, (9.80, 3.40), (8.90, 2.70), color=C["teal"])
    _arrow(ax, (11.83, 3.40), (9.60, 2.70), color=C["amber"])
    _arrow(ax, (10.30, 2.22), (10.62, 2.22), color=C["teal"])
    _arrow(ax, (11.66, 1.74), (11.66, 1.30), color=C["teal"], ls="--")

    save(fig, "fig_kernel_anatomy")


def fig1() -> None:
    rows = read_csv(BENCH / "exp1_e2e_scaling.csv")
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.92))
    for baseline, (color, marker, ls, label) in BASELINE_STYLE.items():
        subset = [r for r in rows if r["baseline"] == baseline]
        if not subset:
            continue
        ns = [int(r["N"]) for r in subset]
        p50 = [float(r["p50_ms"]) for r in subset]
        thr = [float(r["throughput_tokens_per_sec"]) / 1e3 for r in subset]
        axes[0].plot(ns, p50, marker=marker, ms=3.8, lw=1.35, ls=ls, color=color, label=label)
        axes[1].plot(ns, thr, marker=marker, ms=3.8, lw=1.35, ls=ls, color=color, label=label)

    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 64, 256, 1024])
        ax.get_xaxis().set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)}"))
        ax.set_xlabel("Batch Size $N$ (tokens)")

    axes[0].set_ylabel("Median $p_{50}$ (ms)")
    axes[0].set_title("(a) E2E Latency Scaling")
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.18, 16.0)

    axes[1].set_ylabel("Throughput ($\\times 10^3$ tok/s)")
    axes[1].set_title("(b) E2E Throughput")
    axes[1].set_yscale("log")
    axes[1].set_ylim(1.8, 3000.0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=2,
        frameon=False, bbox_to_anchor=(0.5, 1.34), columnspacing=0.8, handlelength=1.7, fontsize=9.2,
    )
    fig.tight_layout()
    save(fig, "fig1_e2e_latency_throughput")


def fig2() -> None:
    rows = read_csv(PROF / "ncu_metrics_summary.csv")
    phases = [
        ("eager_quant", "Eager Q.", C["brick"]),
        ("triton_quant", "Triton Q.", C["amber"]),
        ("cuda_quant", "CUDA Q.", C["navy"]),
        ("cuda_quant_sat", "CUDA Q-Sat.", C["plum"]),
        ("triton_unpermute", "Triton Unp.", C["slate"]),
        ("cuda_unpermute", "CUDA Unp.", C["teal"]),
    ]
    totals = {r["phase"]: r for r in rows if r["kernel"] == "PHASE_TOTAL"}
    active = [(k, lbl, col) for k, lbl, col in phases if k in totals]

    x = np.arange(len(active))
    short_labels = [lbl for _, lbl, _ in active]
    colors = [col for _, _, col in active]
    dram_mb = [float(totals[k]["dram_total_bytes"]) / 1e6 for k, _, _ in active]
    bw = [float(totals[k]["effective_gbs"]) for k, _, _ in active]
    mem_pct = [float(totals[k]["memory_throughput_pct"]) for k, _, _ in active]

    fig, axes = plt.subplots(1, 2, figsize=(5.35, 2.22))

    bars0 = axes[0].bar(x, dram_mb, color=colors, width=0.58, edgecolor="white", linewidth=0.6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, fontsize=8.6, rotation=30, ha="right")
    axes[0].set_ylabel("DRAM Traffic (MB)")
    axes[0].set_title("(a) NCU DRAM Traffic")
    axes[0].set_ylim(0, max(dram_mb) * 1.24)
    for bar, value in zip(bars0, dram_mb):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.8,
            f"{value:.1f}",
            ha="center", va="bottom", fontsize=8.4, color=C["charcoal"],
        )
    axes[0].annotate(
        "-89.8%",
        xy=(2, dram_mb[2] + 9.0),
        xytext=(1.75, 70.0),
        ha="center",
        fontsize=9.2,
        fontweight="bold",
        color=C["navy"],
        arrowprops=dict(arrowstyle="->", color=C["navy"], lw=0.9),
    )

    bars1 = axes[1].bar(x, bw, color=colors, width=0.58, edgecolor="white", linewidth=0.6)
    axes[1].axhline(2039.04, color=C["muted"], ls=":", lw=0.95, label="A100 Peak (2,039 GB/s)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, fontsize=8.6, rotation=30, ha="right")
    axes[1].set_ylabel("Effective BW (GB/s)")
    axes[1].set_title("(b) Effective BW (NCU %)")
    axes[1].set_ylim(0, 2650)
    axes[1].legend(loc="upper left", frameon=False, fontsize=8.4)
    for bar, value, pct in zip(bars1, bw, mem_pct):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            value + 40,
            f"{value:.0f}\n{pct:.0f}%",
            ha="center", va="bottom", fontsize=8.2, color=C["charcoal"], linespacing=1.02,
        )

    fig.tight_layout(w_pad=1.6)
    save(fig, "fig2_ncu_dram_traffic_bandwidth")


def fig3() -> None:
    rows = read_csv(BENCH / "exp2_zipf_skew_tail_latency.csv")
    strategies = ["Static_FP16", "Static_INT8", "Mini_DynaMoE_Runtime_Switchable"]
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.92))
    for strategy in strategies:
        color, marker, ls, label = STRATEGY_STYLE[strategy]
        subset = [r for r in rows if r["strategy"] == strategy]
        xs = [float(r["zipf_s"]) for r in subset]
        p50 = [float(r["p50_ms"]) for r in subset]
        p99 = [float(r["p99_ms"]) for r in subset]
        axes[0].plot(xs, p50, marker=marker, ms=4.0, lw=1.35, ls=ls, color=color, label=label)
        axes[1].plot(xs, p99, marker=marker, ms=4.0, lw=1.35, ls=ls, color=color, label=label)

    for ax in axes:
        ax.set_xlabel("Zipf Routing Skew $s$")
        ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_ylim(0.65, 1.42)

    axes[0].set_ylabel("Median $p_{50}$ (ms)")
    axes[0].set_title("(a) Median Latency $p_{50}$")
    axes[1].set_ylabel("Tail $p_{99}$ (ms)")
    axes[1].set_title("(b) P99 Tail Latency $p_{99}$")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.18), columnspacing=0.8, fontsize=9.2)
    fig.tight_layout()

    skewed = {row["strategy"]: row for row in rows if float(row["zipf_s"]) == 2.0}
    switchable = skewed["Mini_DynaMoE_Runtime_Switchable"]
    static_int8 = skewed["Static_INT8"]
    switchable_cosine = float(switchable["cosine_sim"])
    static_cosine = float(static_int8["cosine_sim"])
    fig.text(
        0.5, -0.015,
        f"Cosine vs. FP16 at $s=2.0$  ·  DualMoE {switchable_cosine:.6f}  ·  "
        f"Static INT8 {static_cosine:.6f}",
        ha="center", va="center", fontsize=9.0, color=C["charcoal"],
    )
    save(fig, "fig3_zipf_skew_tail_latency")


def fig4() -> None:
    rows = read_csv(BENCH / "exp3_cross_dataset_adaptation.csv")
    datasets = ["A_wikitext", "B_c4", "C_coding_math"]
    strategies = [
        "Static_INT8",
        "Static_Calibration_A",
        "DynaMo_Synthesized_Baseline",
        "Mini_DynaMoE_Full_Runtime",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.95))
    width = 0.19
    x = np.arange(len(datasets))

    for i, strategy in enumerate(strategies):
        color, _, _, label = STRATEGY_STYLE[strategy]
        vals_cos = []
        vals_ms = []
        for dataset in datasets:
            row = next(r for r in rows if r["dataset"] == dataset and r["strategy"] == strategy)
            vals_cos.append(float(row["cosine_sim"]))
            vals_ms.append(float(row["p50_ms"]))
        axes[0].bar(
            x + (i - 1.5) * width, vals_cos, width,
            color=color, edgecolor="white", linewidth=0.5, label=label,
        )
        axes[1].bar(
            x + (i - 1.5) * width, vals_ms, width,
            color=color, edgecolor="white", linewidth=0.5, label=label,
        )

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(["Synth.\nDom. A", "Synth.\nDom. B", "Synth.\nDom. C"], fontsize=9.0)

    axes[0].axhline(0.9998, color=C["muted"], ls=":", lw=0.85)
    axes[0].set_ylabel("Cosine Sim. vs. FP16")
    axes[0].set_ylim(0.99945, 0.99990)
    axes[0].set_title("(a) Fidelity Under Shift")

    axes[1].set_ylabel("Median $p_{50}$ (ms)")
    axes[1].set_ylim(0.0, 0.58)
    axes[1].set_title("(b) E2E Runtime Latency")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.22), columnspacing=0.8, fontsize=9.2)
    fig.tight_layout()
    save(fig, "fig4_cross_dataset_adaptation")


def fig5() -> None:
    """NVIDIA A100-SXM4-80GB Dual-Roofline Trajectory with non-overlapping callouts."""
    rows = read_csv(BENCH / "exp4_roofline_points.csv")
    ai = np.logspace(-1.85, 4.25, 500)
    bw_tb_s = 2.03904  # 2,039.04 GB/s
    roof16 = np.minimum(312.0, bw_tb_s * ai)
    roofi8 = np.minimum(624.0, bw_tb_s * ai)

    fig, ax = plt.subplots(figsize=(4.9, 2.90))
    ax.plot(ai, roof16, color=C["navy"], lw=1.45, label="FP16 Roof (312 TFLOPS)")
    ax.plot(ai, roofi8, color=C["teal"], lw=1.45, ls="--", label="INT8 Roof (624 TOPS)")

    ax.axvline(312.0 / bw_tb_s, color=C["navy"], ls=":", lw=0.75, alpha=0.55)
    ax.axvline(624.0 / bw_tb_s, color=C["teal"], ls=":", lw=0.75, alpha=0.55)

    kind_colors = {
        "memory": C["amber"],
        "fp16": C["navy"],
        "mixed": C["plum"],
        "int8": C["teal"],
    }

    callout_map = {
        "PyTorch_Eager_Quant": ("PyTorch Eager Quant", (14, -2), "left", "center"),
        "Triton_Fused_Quant": ("Triton Quant", (22, -6), "left", "center"),
        "CUDA_Register_Quant": ("CUDA Reg-Cache Quant", (22, 8), "left", "center"),
        "Triton_Unpermute_Dequant": ("Triton Unperm.", (-12, -2), "right", "center"),
        "CUDA_Vector_Unpermute": ("CUDA Vec Unperm.", (-6, 22), "right", "bottom"),
        "Static_FP16_GEMM": ("cuBLAS FP16 (203.4)", (10, -28), "left", "top"),
        "DynaMo_Mixed_GEMM": ("DualMoE Mixed (159.1)", (-8, -42), "center", "top"),
        "W8A8_INT8_GEMM": ("cuBLAS INT8 (335.5)", (0, 16), "center", "bottom"),
    }

    for r in rows:
        name = r["point"]
        x = float(r["ai_flops_per_byte"])
        y = float(r["achieved_tflops"])
        color = kind_colors.get(r["kind"], C["charcoal"])
        ax.scatter(x, y, s=36, color=color, edgecolor="white", linewidth=0.65, zorder=6)
        disp, offset, ha, va = callout_map.get(name, (name, (6, 6), "left", "bottom"))
        ax.annotate(
            disp,
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.4,
            color=C["charcoal"],
            arrowprops=dict(
                arrowstyle="-",
                color=C["muted"],
                lw=0.65,
                shrinkA=1.5,
                shrinkB=3.0,
            ),
            zorder=7,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.008, 18000.0)
    ax.set_ylim(0.004, 4200.0)
    ax.set_xlabel("Arithmetic Intensity (FLOP / byte)")
    ax.set_ylabel("Throughput (TFLOPS / TOPS)")
    ax.set_title("A100-SXM4-80GB (sm_80) Dual-Precision Roofline")
    ax.legend(loc="upper left", frameon=False, fontsize=9.0)
    ax.grid(True, which="major", ls="--", alpha=0.28)
    ax.grid(True, which="minor", ls=":", alpha=0.14)
    fig.tight_layout()
    save(fig, "fig5_a100_roofline_trajectory")


def fig_multistream_dispatch() -> None:
    source = BENCH / "stage4_cpp_runtime_benchmark.csv"
    if not source.is_file():
        source = BENCH.parent / source.name
    rows = {row["workload"]: row for row in read_csv(source)}
    workloads = ["mixed", "all_int8"]
    x = np.arange(len(workloads))
    width = 0.22
    series = [
        ("cpp_multi_ms", "8-stream", C["plum"]),
        ("cpp_serial_ms", "single-stream", C["navy"]),
        ("pytorch_ms", "PyTorch", C["brick"]),
    ]

    fig, ax = plt.subplots(figsize=(4.5, 1.72))
    for offset, (key, label, color) in zip((-0.25, 0, 0.25), series):
        latency = [float(rows[workload][key]) for workload in workloads]
        bars = ax.bar(x + offset, latency, width=width, label=label, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=9.2, color=C["charcoal"])

    ax.set_xticks(x, ["Mixed precision", "All INT8"])
    ax.set_ylabel("Latency (ms)")
    ax.set_ylim(0, 3.8)
    ax.set_yticks([0, 1, 2, 3])
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
        frameon=False, fontsize=9.2,
    )
    fig.tight_layout()
    save(fig, "fig6_multistream_dispatch")


def main() -> None:
    # Keep SVG-rendered fig0_system_architecture.png & fig_kernel_anatomy.png intact;
    # run fig0_system_architecture() / fig_kernel_anatomy() explicitly if regenerating via matplotlib.
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig_multistream_dispatch()
    print(f"[plot] all figures -> {FIG}")


if __name__ == "__main__":
    main()
