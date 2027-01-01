#!/usr/bin/env python3
"""Programmatically generate publication-grade PNG charts from raw benchmark JSONs.

Every number plotted is read directly from results/v7x-8/<run>/*.json (zero hardcoding).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "v7x-8"
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
})


def load_json(run: str, fname: str) -> dict[str, Any] | list[Any] | None:
    p = RESULTS / run / fname
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def get_metric(run: str, fname: str, key: str) -> float | None:
    d = load_json(run, fname)
    if not isinstance(d, dict):
        return None
    if key == "tok_s":
        return float(d.get("output_tok_s", 0.0))
    if key == "tpot":
        return float((d.get("tpot_ms") or {}).get("mean", 0.0))
    if key == "ttft":
        return float((d.get("ttft_ms") or {}).get("p50", 0.0))
    if key == "per_user":
        if d.get("output_tok_s_per_user") is not None:
            return float(d["output_tok_s_per_user"])
        tpot = float((d.get("tpot_ms") or {}).get("mean", 0.0))
        return (1000.0 / tpot) if tpot > 0 else None
    return None


def chart_1_throughput_scaling() -> None:
    """1K/512 concurrency scaling across engines, precisions, and optimizations."""
    concs = [1, 64, 256, 512]
    fnames = [f"isl1k_osl512_c{c}.json" for c in concs]
    series = [
        ("vLLM BF16 (8x TP=2)", "vllm_bf16_8x_tp2_512k_fp8kv", "#64748b", "o", "--"),
        ("vLLM FP8 Base (def. bkv=32768)", "vllm_fp8_8x_tp2_512k_fp8kv", "#60a5fa", "s", ":"),
        ("vLLM FP8 Opt (bkv=1024)", "vllm_fp8_8x_tp2_512k_bkv1024", "#1d4ed8", "o", "-"),
        ("vLLM NVFP4 (bkv=1024)", "vllm_nvfp4_8x_tp2_512k_bkv1024", "#8b5cf6", "^", "-."),
        ("SGLang FP8 Base (ps=256)", "sglang_fp8_8x_tp2_512k", "#fca5a5", "x", ":"),
        ("SGLang FP8 Opt 1 (ps=512, small_m=1)", "sglang_fp8_opt1_8x_tp2_512k", "#f97316", "D", "--"),
        ("SGLang FP8 Opt 2 (ps=512, small_m=0)", "sglang_fp8_opt2_8x_tp2_512k", "#dc2626", "o", "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    x = np.arange(len(concs))

    for label, run, color, marker, ls in series:
        ys_tps = [get_metric(run, fn, "tok_s") for fn in fnames]
        ys_tpot = [get_metric(run, fn, "tpot") for fn in fnames]
        if any(v is None for v in ys_tps):
            continue
        lw = 2.4 if ("Opt 2" in label or "bkv=1024" in label and "FP8 Opt" in label) else 1.7
        ax1.plot(x, ys_tps, label=label, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=6.5)
        ax2.plot(x, ys_tpot, label=label, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=6.5)

    # Annotate key points
    v_peak = get_metric("vllm_fp8_8x_tp2_512k_bkv1024", "isl1k_osl512_c512.json", "tok_s")
    s_cliff = get_metric("sglang_fp8_8x_tp2_512k", "isl1k_osl512_c512.json", "tok_s")
    s_opt1 = get_metric("sglang_fp8_opt1_8x_tp2_512k", "isl1k_osl512_c512.json", "tok_s")
    if v_peak:
        ax1.annotate(f"vLLM peak\n{v_peak:,.0f} tok/s", xy=(3, v_peak), xytext=(2.05, v_peak - 2200),
                     fontsize=9, fontweight="bold", color="#1d4ed8",
                     arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.2))
    if s_cliff and s_opt1:
        ax1.annotate(f"SMEM cliff fixed\n{s_cliff:,.0f} -> {s_opt1:,.0f} ({s_opt1/s_cliff:.2f}x)",
                     xy=(3, s_cliff), xytext=(1.35, 1800), fontsize=8.6, fontweight="bold", color="#b91c1c",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#fca5a5", alpha=0.95),
                     arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.2))

    ax1.set_title("Aggregate Output Throughput (ISL=1K, OSL=512)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"c={c}" for c in concs])
    ax1.set_xlabel("Concurrent Requests (8x TP=2 across TPU v7x-8)")
    ax1.set_ylabel("Output Throughput (tok/s)")
    ax1.set_ylim(0, 34000)

    ax2.set_title("Mean Decode Latency (TPOT, ISL=1K, OSL=512)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"c={c}" for c in concs])
    ax2.set_xlabel("Concurrent Requests (8x TP=2 across TPU v7x-8)")
    ax2.set_ylabel("Mean TPOT (ms/tok) — lower is better")
    ax2.set_ylim(0, 88)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Muse-Glimmer-1.5-30B on TPU v7x-8: Autoregressive Throughput & Latency Scaling", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.11, 1, 0.94])
    plt.savefig(ASSETS / "v7x8_throughput_scaling.png", bbox_inches="tight")
    plt.close(fig)


def chart_2_long_context() -> None:
    """Long & ultra-long context (32K -> 512K -> 1M) true-cold TTFT p50 & TPOT comparison."""
    ctxs = ["32K", "64K", "128K", "256K", "512K", "768K", "1M"]
    fnames_tp2 = [
        "isl32k_osl1k_c1.json",
        "isl64k_osl256_c1.json",
        "isl128k_osl256_c1.json",
        "isl256k_osl256_c1.json",
        "isl512k_osl256_c1.json",
        None,
        None,
    ]
    # Use verified hit=0.0 *_cold.json files for Run 6 (2x TP=8)
    fnames_tp8_cold = [
        None,
        None,
        "isl128k_osl256_c1.json",
        "isl256k_osl256_c1_cold.json",
        "isl512k_osl256_c1_cold.json",
        "isl768k_osl256_c1_cold.json",
        "isl1m_osl256_c1_cold.json",
    ]
    runs = [
        ("vLLM FP8 8x TP=2 (bkv=1024)", "vllm_fp8_8x_tp2_512k_bkv1024", fnames_tp2, "#1d4ed8", "o", "-"),
        ("SGLang FP8 8x TP=2 (Opt 2, ps=512)", "sglang_fp8_opt2_8x_tp2_512k", fnames_tp2, "#dc2626", "s", "-"),
        ("vLLM FP8 2x TP=8 (1M cold, hit=0%)", "vllm_fp8_2x_tp8_1m_bkv1024", fnames_tp8_cold, "#059669", "^", "--"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3))
    x = np.arange(len(ctxs))

    for label, run, flist, color, marker, ls in runs:
        xs_valid, ttfts, tpots = [], [], []
        for idx, fn in enumerate(flist):
            if fn is None:
                continue
            tt = get_metric(run, fn, "ttft")
            tp = get_metric(run, fn, "tpot")
            if tt is not None and tp is not None and tt > 0:
                xs_valid.append(idx)
                ttfts.append(tt / 1000.0)
                tpots.append(tp)
        if xs_valid:
            ax1.plot(xs_valid, ttfts, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.2, markersize=7)
            ax2.plot(xs_valid, tpots, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.2, markersize=7)

    # Annotate 512K TTFT advantage & cold 1M reach
    s512 = get_metric("sglang_fp8_opt2_8x_tp2_512k", "isl512k_osl256_c1.json", "ttft")
    v512 = get_metric("vllm_fp8_8x_tp2_512k_bkv1024", "isl512k_osl256_c1.json", "ttft")
    t512 = get_metric("vllm_fp8_2x_tp8_1m_bkv1024", "isl512k_osl256_c1_cold.json", "ttft")
    t1m = get_metric("vllm_fp8_2x_tp8_1m_bkv1024", "isl1m_osl256_c1_cold.json", "ttft")
    if s512 and v512:
        ax1.annotate(f"SGLang 512K: {s512/1000:.1f}s\n({v512/s512:.2f}x faster vs vLLM TP=2)",
                     xy=(4, s512 / 1000.0), xytext=(0.15, 58), fontsize=8.4, fontweight="bold", color="#dc2626",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#fca5a5", alpha=0.95),
                     arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))
    if t512 and v512:
        ax1.annotate(f"TP=8 512K cold: {t512/1000:.1f}s\n({v512/t512:.2f}x vs vLLM TP=2)",
                     xy=(4, t512 / 1000.0), xytext=(1.4, 24), fontsize=8.3, fontweight="bold", color="#059669",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#6ee7b7", alpha=0.95),
                     arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2))
    if t1m:
        ax1.annotate(f"TP=8 1M cold\n{t1m/1000:.1f}s TTFT",
                     xy=(6, t1m / 1000.0), xytext=(4.55, 73), fontsize=8.5, fontweight="bold", color="#059669",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#6ee7b7", alpha=0.95),
                     arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2))

    ax1.set_title("Cold Single-User TTFT p50 (c=1, 32K -> 1M)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ctxs)
    ax1.set_xlabel("Input Context Length (tokens)")
    ax1.set_ylabel("TTFT p50 (seconds) — lower is better")
    ax1.set_ylim(0, 86)

    ax2.set_title("Single-User Decode Latency vs Context (c=1, 32K -> 1M)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ctxs)
    ax2.set_xlabel("Input Context Length (tokens)")
    ax2.set_ylabel("Mean TPOT (ms/tok) — lower is better")
    ax2.set_ylim(0, 16)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, fontsize=9.0, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Muse-Glimmer-1.5-30B Cold Long-Context Scaling on TPU v7x-8 (3:1 SWA-2048 + Full NoPE)", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.09, 1, 0.94])
    plt.savefig(ASSETS / "v7x8_long_context_scaling.png", bbox_inches="tight")
    plt.close(fig)


def chart_3_dflash2_speculative() -> None:
    """Natural-text DFlash-2 speculative decoding vs autoregressive baselines (matched per-user metric)."""
    v_nat = load_json("vllm_fp8_dflash2_k15_8x_tp2_128k_bkv1024", "natural_text_spec_bench.json")
    s_nat = load_json("sglang_fp8_dflash2_8x_tp2_128k", "natural_text_spec_bench.json")
    # Matched per-user decode speed (1000 / tpot_mean_ms) for left panel
    v_ar_c1_pu = get_metric("vllm_fp8_8x_tp2_512k_bkv1024", "isl1k_osl512_c1.json", "per_user") or 0.0
    s_ar_c1_pu = get_metric("sglang_fp8_opt2_8x_tp2_512k", "isl1k_osl512_c1.json", "per_user") or 0.0
    v_ar_c64 = get_metric("vllm_fp8_8x_tp2_512k_bkv1024", "isl1k_osl512_c64.json", "tok_s") or 0.0
    s_ar_c64 = get_metric("sglang_fp8_opt2_8x_tp2_512k", "isl1k_osl512_c64.json", "tok_s") or 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Per-user interactive decode speed (1000/TPOT) at c=1
    bars_l = [("vLLM FP8\nAutoreg.\n(1K/512)", v_ar_c1_pu, "#93c5fd"), ("SGLang FP8\nOpt 2 Autoreg.\n(1K/512)", s_ar_c1_pu, "#fca5a5")]
    if isinstance(v_nat, list) and v_nat:
        bars_l.append(("vLLM FP8\n+ DFlash-2\n(natural ~30/512)", float(v_nat[0]["per_user_tok_per_s"]), "#1d4ed8"))
    if isinstance(s_nat, list) and s_nat:
        bars_l.append(("SGLang FP8\n+ DFlash-2\n(natural ~30/512)", float(s_nat[0]["per_user_tok_per_s"]), "#dc2626"))

    xl = np.arange(len(bars_l))
    vals_l = [b[1] for b in bars_l]
    cols_l = [b[2] for b in bars_l]
    rects = ax1.bar(xl, vals_l, color=cols_l, width=0.56, edgecolor="#1e293b", linewidth=0.7)
    for rect, val in zip(rects, vals_l):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + max(vals_l) * 0.02, f"{val:.1f}\ntok/s/u",
                 ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax1.set_title("Single-User Decode Speed (c=1, 1000 / TPOT)")
    ax1.set_xticks(xl)
    ax1.set_xticklabels([b[0] for b in bars_l], fontsize=8.8)
    ax1.set_ylabel("Per-User Decode Speed (tok/s/user)")
    ax1.set_ylim(0, max(vals_l) * 1.24 if vals_l else 500)

    # Right: Aggregate throughput at c=64 (8 req/replica; note prompt-length difference)
    bars_r = [("vLLM FP8\nAutoreg. (c=64\n1K/512, n=192)", v_ar_c64, "#93c5fd"), ("SGLang FP8\nOpt 2 (c=64\n1K/512, n=192)", s_ar_c64, "#fca5a5")]
    if isinstance(v_nat, list) and len(v_nat) >= 3:
        bars_r.append(("vLLM FP8\n+ DFlash-2 (c=64\n~30/512, n=128)", float(v_nat[2]["output_tok_per_s"]), "#1d4ed8"))
    if isinstance(s_nat, list) and len(s_nat) >= 3:
        bars_r.append(("SGLang FP8\n+ DFlash-2 (c=64\n~30/512, n=128)", float(s_nat[2]["output_tok_per_s"]), "#dc2626"))

    xr = np.arange(len(bars_r))
    vals_r = [b[1] for b in bars_r]
    cols_r = [b[2] for b in bars_r]
    rects2 = ax2.bar(xr, vals_r, color=cols_r, width=0.56, edgecolor="#1e293b", linewidth=0.7)
    for rect, val in zip(rects2, vals_r):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + max(vals_r) * 0.02, f"{val:,.0f}\ntok/s",
                 ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax2.set_title("Multi-User Throughput (c=64, 8 req/replica)")
    ax2.set_xticks(xr)
    ax2.set_xticklabels([b[0] for b in bars_r], fontsize=8.5)
    ax2.set_ylabel("Aggregate Output Throughput (tok/s)")
    ax2.set_ylim(0, max(vals_r) * 1.24 if vals_r else 15000)

    fig.suptitle("Muse-Glimmer-1.5-30B + DFlash-2 Speculative Decoding on TPU v7x-8 (8x TP=2)", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(ASSETS / "v7x8_dflash2_speculative.png", bbox_inches="tight")
    plt.close(fig)


def chart_4_optimization_ladder() -> None:
    """End-to-end XProf-guided optimization ladder across vLLM and SGLang."""
    configs = [
        ("vLLM BF16\nBaseline", "vllm_bf16_8x_tp2_512k_fp8kv", "#94a3b8"),
        ("vLLM FP8\nBase\n(def. bkv=32K)", "vllm_fp8_8x_tp2_512k_fp8kv", "#60a5fa"),
        ("vLLM FP8\nOpt\n(bkv=1024)", "vllm_fp8_8x_tp2_512k_bkv1024", "#1d4ed8"),
        ("vLLM NVFP4\nOpt\n(bkv=1024)", "vllm_nvfp4_8x_tp2_512k_bkv1024", "#8b5cf6"),
        ("SGLang FP8\nBase\n(ps=256)", "sglang_fp8_8x_tp2_512k", "#fca5a5"),
        ("SGLang FP8\nOpt 1\n(ps=512)", "sglang_fp8_opt1_8x_tp2_512k", "#f97316"),
        ("SGLang FP8\nOpt 2\n(small_m=0)", "sglang_fp8_opt2_8x_tp2_512k", "#dc2626"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5))
    x = np.arange(len(configs))
    c512_vals = [get_metric(r, "isl1k_osl512_c512.json", "tok_s") or 0.0 for _, r, _ in configs]
    c1_tpots = [get_metric(r, "isl1k_osl512_c1.json", "tpot") or 0.0 for _, r, _ in configs]
    cols = [c for _, _, c in configs]
    lbls = [l for l, _, _ in configs]

    r1 = ax1.bar(x, c512_vals, color=cols, width=0.62, edgecolor="#1e293b", linewidth=0.7)
    for rect, val in zip(r1, c512_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 550, f"{val:,.0f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.set_title("Peak Throughput at 1K/512 c=512 (64 req/replica)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=8.3)
    ax1.set_ylabel("Aggregate Output Throughput (tok/s)")
    ax1.set_ylim(0, max(c512_vals) * 1.18)

    r2 = ax2.bar(x, c1_tpots, color=cols, width=0.62, edgecolor="#1e293b", linewidth=0.7)
    for rect, val in zip(r2, c1_tpots):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.22, f"{val:.2f}ms", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_title("Single-User Decode TPOT at 1K/512 c=1")
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbls, fontsize=8.3)
    ax2.set_ylabel("Mean TPOT (ms/tok) — lower is better")
    ax2.set_ylim(0, max(c1_tpots) * 1.2)

    fig.suptitle("Muse-Glimmer-1.5-30B XProf-Driven Optimization Progression (TPU v7x-8, 8x TP=2)", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(ASSETS / "v7x8_optimization_ladder.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    chart_1_throughput_scaling()
    chart_2_long_context()
    chart_3_dflash2_speculative()
    chart_4_optimization_ladder()
    print("Generated charts:")
    for p in sorted(ASSETS.glob("*.png")):
        print(f"  {p.name}: {p.stat().st_size:,} bytes")
