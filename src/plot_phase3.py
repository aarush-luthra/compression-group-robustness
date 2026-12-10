"""Phase 3 publication-quality plotting and Pareto analysis utilities."""
import argparse
import os
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = {
    "erm": "#1f77b4",
    "gdro": "#2ca02c",
    "l1": "#4c72b0",
    "random": "#8c8c8c",
    "taylor_pooled": "#9467bd",
    "taylor_erm": "#e377c2",
    "taylor_bal": "#ff7f0e",
    "taylor_minimax": "#d62728",
    "unstructured": "#55a868",
    "int8_random": "#17becf",
    "int8_balanced": "#0072b2",
    "dfr": "#c44e52",
}


def compute_pareto_frontier(
    df: pd.DataFrame, x_col: str = "size_mb", y_col: str = "wga_mean"
) -> pd.DataFrame:
    """Return non-dominated rows minimizing `x_col` and maximizing `y_col`."""
    if df.empty:
        return df.copy()
    ordered = df.sort_values([x_col, y_col], ascending=[True, False]).reset_index(drop=True)
    keep = []
    best_y = -float("inf")
    prev_x = None
    for idx, row in ordered.iterrows():
        x_val, y_val = float(row[x_col]), float(row[y_col])
        if prev_x is not None and np.isclose(x_val, prev_x) and y_val <= best_y:
            continue
        if y_val > best_y:
            keep.append(idx)
            best_y = y_val
            prev_x = x_val
    return ordered.loc[keep].reset_index(drop=True)


def aggregate_results(csv_path: str, split: str = "test") -> pd.DataFrame:
    """Aggregate per-seed metrics into mean and std per distinct model configuration."""
    df = pd.read_csv(csv_path)
    sub = df[df["split"] == split].copy()
    if sub.empty:
        raise ValueError(f"No {split} rows found in {csv_path}")

    for col in ["method", "compression", "recovery"]:
        sub[col] = sub[col].fillna("none").astype(str)
    sub["sparsity"] = pd.to_numeric(sub["sparsity"], errors="coerce").fillna(0.0)

    for col in ["size_gz_mb", "frac_removed"]:
        if col not in sub.columns:
            sub[col] = np.nan

    agg = sub.groupby(
        ["model", "method", "compression", "sparsity", "recovery"],
        as_index=False,
    ).agg(
        n_seeds=("seed", "nunique"),
        overall_mean=("overall", "mean"),
        overall_std=("overall", "std"),
        wga_mean=("wga", "mean"),
        wga_std=("wga", "std"),
        g0_mean=("g0", "mean"),
        g1_mean=("g1", "mean"),
        g2_mean=("g2", "mean"),
        g3_mean=("g3", "mean"),
        size_mb=("size_mb", "mean"),
        size_gz_mb=("size_gz_mb", "mean"),
        frac_removed=("frac_removed", "mean"),
        latency_ms=("latency_ms", "mean"),
    )
    agg["overall_std"] = agg["overall_std"].fillna(0.0)
    agg["wga_std"] = agg["wga_std"].fillna(0.0)
    return agg


def classify_family(row: pd.Series) -> str:
    """Classify a CSV row into a visual compression/recovery family."""
    comp = str(row["compression"])
    rec = str(row["recovery"])
    if rec == "dfr":
        return "DFR (last-layer retrained)"
    if comp == "int8_dynamic":
        return "INT8 Dynamic (PyTorch)"
    if "int8" in comp:
        return "INT8 Static (ORT)" if "structured" not in comp else "Structured + INT8"
    if comp.startswith("structured"):
        return "Structured Pruned"
    if "unstructured" in comp:
        return "Unstructured / Random"
    return "Uncompressed Baseline"


def _plot_pareto(agg: pd.DataFrame, out_path: str) -> str:
    family_styles = {
        "Uncompressed Baseline": ("o", "#111111", 95),
        "Unstructured / Random": ("s", "#7f7f7f", 55),
        "Structured Pruned": ("D", "#1f77b4", 60),
        "INT8 Dynamic (PyTorch)": ("P", "#8c564b", 75),
        "INT8 Static (ORT)": ("^", "#17becf", 80),
        "Structured + INT8": ("v", "#ff7f0e", 80),
        "DFR (last-layer retrained)": ("*", "#d62728", 130),
    }
    work = agg.copy()
    work["family"] = work.apply(classify_family, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    specs = [
        (axes[0], "size_mb", "Model Size (MB)"),
        (axes[1], "latency_ms", "CPU Latency (ms / image, 1 thread)"),
    ]
    for ax, xcol, xlabel in specs:
        for fam, (marker, color, size) in family_styles.items():
            sub = work[work["family"] == fam]
            if sub.empty:
                continue
            ax.errorbar(
                sub[xcol],
                sub["wga_mean"] * 100.0,
                yerr=sub["wga_std"] * 100.0,
                fmt=marker,
                color=color,
                markersize=np.sqrt(size),
                capsize=2.0,
                alpha=0.58,
                linestyle="none",
                label=fam,
                zorder=3,
            )

        frontier = compute_pareto_frontier(work, x_col=xcol, y_col="wga_mean")
        if not frontier.empty:
            ax.plot(
                frontier[xcol],
                frontier["wga_mean"] * 100.0,
                linestyle="--",
                linewidth=2.0,
                color="#b2182b",
                label="Pareto Frontier",
                zorder=4,
            )
            xmax = float(work[xcol].max()) or 1.0
            kept_annots = []
            dy_cycle = [12, -16, 22, -24, 10]
            for _, r in frontier.iloc[::-1].iterrows():
                px, py = float(r[xcol]), float(r["wga_mean"]) * 100.0
                too_close = any(
                    abs(px - kx) < 0.14 * xmax and abs(py - ky) < 18.0
                    for kx, ky in kept_annots
                )
                if too_close:
                    continue
                idx = len(kept_annots)
                kept_annots.append((px, py))
                near_right = px > 0.72 * xmax
                ha = "right" if near_right else "left"
                dx = -8 if near_right else 8
                dy = dy_cycle[idx % len(dy_cycle)]
                ax.annotate(
                    r["model"],
                    (px, py),
                    textcoords="offset points",
                    xytext=(dx, dy),
                    ha=ha,
                    fontsize=7.2,
                    color="#111111",
                    arrowprops=dict(arrowstyle="-", color="#777777", lw=0.7),
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#bbbbbb", alpha=0.92),
                    zorder=5,
                )

        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Test Worst-Group Accuracy (%)", fontsize=10)
        ax.set_ylim(-5, 105)
        ax.grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=4, fontsize=8.5,
        frameon=True, bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        "Compression vs. Group Robustness Pareto Frontier (Waterbirds, ResNet-18)",
        fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout(rect=(0, 0.08, 1, 0.94))
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _extract_criterion(comp: str, model: str = "") -> str:
    if comp.startswith("structured_"):
        return comp.replace("structured_", "", 1)
    if comp == "structured":
        for crit in ("taylor_minimax", "taylor_pooled", "taylor_erm", "taylor_bal", "random"):
            if crit in model:
                return crit
        return "l1"
    return ""


def summarize_recovery_ladder(agg: pd.DataFrame, sparsity: float = 0.4) -> dict:
    """Map (method, criterion, recovery) -> {'wga_mean', 'wga_std'} at `sparsity`."""
    struct = agg[
        agg["compression"].str.startswith("structured")
        & ~agg["compression"].str.contains("int8")
    ].copy()
    if struct.empty:
        return {}
    struct = struct[np.isclose(struct["sparsity"], sparsity)].copy()
    struct["criterion"] = [
        _extract_criterion(str(c), str(m))
        for c, m in zip(struct["compression"], struct["model"])
    ]
    out = {}
    for _, row in struct.iterrows():
        key = (str(row["method"]), str(row["criterion"]), str(row["recovery"]))
        val = {
            "wga_mean": float(row["wga_mean"]),
            "wga_std": float(row["wga_std"]),
        }
        if key not in out or val["wga_mean"] > out[key]["wga_mean"]:
            out[key] = val
    return out


def _plot_criterion_ablation(agg: pd.DataFrame, out_path: str) -> str:
    struct = agg[agg["compression"].str.startswith("structured") & ~agg["compression"].str.contains("int8")].copy()
    # Exclude legacy Phase 2 non-prefixed structured_p{20..80} duplicates when Phase 3 erm_structured_* exist
    if struct["model"].str.startswith("erm_structured_").any():
        struct = struct[~struct["model"].str.match(r"^structured_p\d+$")].copy()
    struct["criterion"] = [
        _extract_criterion(str(c), str(m))
        for c, m in zip(struct["compression"], struct["model"])
    ]
    crit_order = ["random", "l1", "taylor_pooled", "taylor_erm", "taylor_bal", "taylor_minimax"]
    crits = [c for c in crit_order if c in set(struct["criterion"])]
    methods = [m for m in ["erm", "gdro"] if m in set(struct["method"])] or ["erm"]

    fig, axes = plt.subplots(
        len(methods), 2, figsize=(13.5, 4.6 * len(methods)), squeeze=False, sharey=True
    )
    legend_handles, legend_labels = [], []

    for r_idx, meth in enumerate(methods):
        mstruct = struct[struct["method"] == meth]
        panels = [
            (axes[r_idx, 0], f"{meth.upper()} Zero-Shot Pruning", ["none"]),
            (axes[r_idx, 1], f"{meth.upper()} After Recovery", ["ft_gdro", "bn_gb", "bn"]),
        ]
        for ax, title, rec_prefs in panels:
            if mstruct.empty or not crits:
                ax.text(0.5, 0.5, "No structured pruning rows", ha="center", va="center")
                ax.set_title(title, fontsize=10)
                continue

            sub = pd.DataFrame()
            chosen_rec = rec_prefs[-1]
            for rec in rec_prefs:
                cand = mstruct[mstruct["recovery"] == rec]
                if not cand.empty:
                    sub = cand
                    chosen_rec = rec
                    break

            if sub.empty:
                ax.text(0.5, 0.5, f"No rows for {rec_prefs}", ha="center", va="center")
                ax.set_title(title, fontsize=10)
                continue

            sparsities = sorted(sub["sparsity"].unique())
            x = np.arange(len(sparsities))
            width = min(0.13, 0.78 / max(len(crits), 1))
            for i, crit in enumerate(crits):
                csub = sub[sub["criterion"] == crit]
                vals = [
                    float(csub[csub["sparsity"] == sp]["wga_mean"].iloc[0]) * 100.0
                    if sp in set(csub["sparsity"]) else 0.0
                    for sp in sparsities
                ]
                errs = [
                    float(csub[csub["sparsity"] == sp]["wga_std"].iloc[0]) * 100.0
                    if sp in set(csub["sparsity"]) else 0.0
                    for sp in sparsities
                ]
                offs = x + (i - (len(crits) - 1) / 2.0) * width
                ax.bar(
                    offs, vals, yerr=errs, capsize=2, width=width,
                    color=PALETTE.get(crit, "#444444"), label=crit, alpha=0.88,
                )

            ax.set_xticks(x)
            ax.set_xticklabels([f"{int(round(sp * 100))}% channels" for sp in sparsities])
            ax.set_title(f"{title} ({chosen_rec})", fontsize=10)
            ax.grid(axis="y", alpha=0.25)
            h, l = ax.get_legend_handles_labels()
            if len(h) > len(legend_handles):
                legend_handles, legend_labels = h, l

        axes[r_idx, 0].set_ylabel("Test Worst-Group Accuracy (%)", fontsize=10)
        axes[r_idx, 0].set_ylim(0, 102)

    if legend_handles:
        fig.legend(legend_handles, legend_labels, loc="lower center", ncol=len(legend_labels),
                   bbox_to_anchor=(0.5, -0.01), fontsize=9)
    fig.suptitle("Structured Pruning Criterion Ablation Across Channel Sparsities",
                 fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=(0, 0.06, 1, 0.94))
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_recovery_ladder(agg: pd.DataFrame, out_path: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Unstructured magnitude vs random vs logit-bias control
    ax = axes[0]
    for label, comp_val, rec_val, color, ls in [
        ("Magnitude L1", "unstructured", "none", "#d62728", "-"),
        ("Random Unstructured", "random_unstructured", "none", "#7f7f7f", "--"),
        ("Magnitude L1 + Logit Bias", "unstructured", "logit_bias", "#2ca02c", "-."),
    ]:
        sub = agg[(agg["compression"] == comp_val) & (agg["recovery"] == rec_val)]
        if comp_val == "unstructured" and rec_val == "logit_bias":
            base = agg[(agg["compression"] == "none") & (agg["recovery"] == "logit_bias") & (agg["method"] == "erm")]
            sub = pd.concat([base, sub], ignore_index=True)
        if sub.empty:
            continue
        sub = sub[sub["method"] == "erm"] if "erm" in set(sub["method"]) else sub
        sub = sub.groupby("sparsity", as_index=False).agg(wga_mean=("wga_mean", "mean"), wga_std=("wga_std", "mean"))
        sub = sub.sort_values("sparsity")
        ax.errorbar(
            sub["sparsity"] * 100.0, sub["wga_mean"] * 100.0, yerr=sub["wga_std"] * 100.0,
            marker="o", linestyle=ls, color=color, linewidth=2.0, capsize=3, label=label,
        )
    ax.set_title("Unstructured Pruning Controls (Magnitude vs. Random vs. Bias)", fontsize=10)
    ax.set_xlabel("Sparsity (%)", fontsize=10)
    ax.set_ylabel("Test Worst-Group Accuracy (%)", fontsize=10)
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8.5)

    # Right: Structured recovery ladder at 40% sparsity (or closest available sparsity)
    ax = axes[1]
    struct = agg[agg["compression"].str.startswith("structured") & ~agg["compression"].str.contains("int8")].copy()
    rec_order = ["none", "bn", "bn_gb", "ft_ce", "ft_gb", "ft_gdro", "dfr"]
    if not struct.empty:
        target_sp = 0.4 if 0.4 in set(struct["sparsity"]) else float(struct["sparsity"].median())
        ladder = summarize_recovery_ladder(agg, sparsity=target_sp)
        series_specs = [
            ("erm", "l1", "ERM (L1)", "#4c72b0"),
            ("erm", "taylor_minimax", "ERM (Minimax Taylor)", "#e377c2"),
            ("gdro", "l1", "GDRO (L1)", "#2ca02c"),
            ("gdro", "taylor_minimax", "GDRO (Minimax Taylor)", "#d62728"),
        ]
        active_series = [s for s in series_specs if any((s[0], s[1], r) in ladder for r in rec_order)]
        if not active_series:
            combos = sorted({(k[0], k[1]) for k in ladder})
            active_series = [(m, c, f"{m.upper()} ({c})", PALETTE.get(c, "#444444")) for m, c in combos]

        recs = [r for r in rec_order if any((m, c, r) in ladder for m, c, _, _ in active_series)]
        x = np.arange(len(recs))
        width = min(0.2, 0.78 / max(len(active_series), 1))
        for i, (meth, crit, label, color) in enumerate(active_series):
            vals = [ladder.get((meth, crit, r), {"wga_mean": 0.0})["wga_mean"] * 100.0 for r in recs]
            errs = [ladder.get((meth, crit, r), {"wga_std": 0.0})["wga_std"] * 100.0 for r in recs]
            offs = x + (i - (len(active_series) - 1) / 2.0) * width
            ax.bar(offs, vals, yerr=errs, capsize=2, width=width, color=color, label=label, alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels(recs, rotation=20, ha="right")
        ax.set_title(f"Structured Recovery Ladder at {int(round(target_sp * 100))}% Sparsity", fontsize=10)
        if active_series:
            ax.legend(fontsize=8.2)
    else:
        ax.text(0.5, 0.5, "No structured recovery rows", ha="center", va="center")
        ax.set_title("Structured Recovery Ladder", fontsize=10)

    ax.set_ylabel("Test Worst-Group Accuracy (%)", fontsize=10)
    ax.set_ylim(0, 102)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Mechanistic Controls & Group-Aware Recovery Progression",
                 fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=(0, 0.02, 1, 0.94))
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_int8_calibration(agg: pd.DataFrame, out_path: str) -> str:
    int8_mask = (
        agg["compression"].isin(["none", "int8_random", "int8_balanced"])
        | agg["compression"].str.contains("int8")
    )
    sub = agg[int8_mask].copy()
    sub = sub.sort_values(["method", "sparsity", "compression", "recovery"])

    fig, ax = plt.subplots(figsize=(13.0, 5.2))
    if sub.empty:
        ax.text(0.5, 0.5, "No INT8 calibration / baseline rows", ha="center", va="center")
    else:
        x = np.arange(len(sub))
        width = 0.36
        ax.bar(
            x - width / 2, sub["overall_mean"] * 100.0, width=width,
            color="#4c72b0", label="Overall Accuracy (%)", alpha=0.85,
        )
        ax.bar(
            x + width / 2, sub["wga_mean"] * 100.0, yerr=sub["wga_std"] * 100.0, width=width,
            color="#d62728", label="Worst-Group Accuracy (%)", capsize=2.5, alpha=0.9,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(sub["model"], rotation=32, ha="right", fontsize=8.5)
        ax.legend(fontsize=9)

    ax.set_ylabel("Test Accuracy (%)", fontsize=10)
    ax.set_ylim(0, 104)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title(
        "ORT INT8 Static Quantization: Random vs. Group-Balanced Calibration, Logit Bias & DFR",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_unstructured_recovery(agg: pd.DataFrame, out_path: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    erm_u = agg[(agg["method"] == "erm") & (agg["compression"] == "unstructured") & agg["model"].str.startswith("erm_unstructured")].copy()
    if erm_u.empty:
        erm_u = agg[(agg["method"] == "erm") & (agg["compression"] == "unstructured")].copy()

    ax = axes[0]
    rec_styles = [
        ("none", "Zero-Shot (none)", "#d62728", "o-"),
        ("bn", "BN Recalib (bn)", "#ff7f0e", "s-"),
        ("ft_ce", "FT Cross-Entropy (ft_ce)", "#8c564b", "^--"),
        ("ft_gb", "FT Group-Balanced (ft_gb)", "#1f77b4", "D-"),
        ("ft_gdro", "FT Group-DRO (ft_gdro)", "#2ca02c", "*-"),
    ]
    for rec, label, color, fmt in rec_styles:
        sub = erm_u[erm_u["recovery"] == rec].sort_values("sparsity")
        if sub.empty:
            continue
        ax.errorbar(
            sub["sparsity"] * 100.0, sub["wga_mean"] * 100.0, yerr=sub["wga_std"] * 100.0,
            fmt=fmt, color=color, linewidth=1.9, markersize=6, capsize=3, label=label,
        )
    rand = agg[(agg["method"] == "erm") & (agg["compression"] == "random_unstructured")].sort_values("sparsity")
    if not rand.empty:
        ax.plot(rand["sparsity"] * 100.0, rand["wga_mean"] * 100.0, "x--", color="#666666", lw=1.6, label="Random Unstructured")
    dfr_u = agg[(agg["method"] == "erm") & (agg["compression"] == "unstructured") & (agg["recovery"] == "dfr")]
    if not dfr_u.empty:
        ax.scatter(dfr_u["sparsity"] * 100.0, dfr_u["wga_mean"] * 100.0, marker="P", s=110, color="#9467bd", zorder=5, label="DFR (val heads)")
    ax.set_title("ERM Unstructured Pruning + Recovery Across Sparsity", fontsize=10.5)
    ax.set_xlabel("Unstructured Weight Sparsity (%)", fontsize=10)
    ax.set_ylabel("Test Worst-Group Accuracy (%)", fontsize=10)
    ax.set_ylim(-3, 102)
    ax.grid(alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8.2)

    ax = axes[1]
    gz = erm_u.dropna(subset=["size_gz_mb"]).copy()
    if not gz.empty:
        for rec, label, color, fmt in rec_styles:
            sub = gz[gz["recovery"] == rec].sort_values("size_gz_mb")
            if sub.empty:
                continue
            ax.errorbar(
                sub["size_gz_mb"], sub["wga_mean"] * 100.0, yerr=sub["wga_std"] * 100.0,
                fmt=fmt, color=color, linewidth=1.9, markersize=6, capsize=3, label=label,
            )
        ax.set_xlabel("Gzipped State-Dict Size (MB)", fontsize=10)
        ax.set_title("Effective Compressed Footprint (Gzip) vs. WGA", fontsize=10.5)
    else:
        ax.text(0.5, 0.5, "No size_gz_mb measurements", ha="center", va="center")
        ax.set_title("Effective Compressed Footprint (Gzip)", fontsize=10.5)
    for base_name, color, marker in [("erm", "#111111", "o"), ("gdro", "#2ca02c", "^")]:
        b = agg[agg["model"] == base_name]
        if not b.empty:
            r = b.iloc[0]
            bx = float(r["size_gz_mb"]) if pd.notna(r["size_gz_mb"]) else float(r["size_mb"])
            ax.scatter([bx], [float(r["wga_mean"]) * 100.0], s=95, color=color, marker=marker, zorder=5,
                       label=f"Dense {base_name.upper()} ({bx:.1f} MB)")
    ax.set_ylabel("Test Worst-Group Accuracy (%)", fontsize=10)
    ax.set_ylim(-3, 102)
    ax.grid(alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7.8, loc="upper left", ncol=2, framealpha=0.92)

    fig.suptitle("ERM Unstructured Pruning Recovery & Compressed Storage Analysis", fontsize=12.5, fontweight="bold")
    fig.subplots_adjust(top=0.87, wspace=0.22)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_controls_supplement(supp_agg: pd.DataFrame, out_path: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: GDRO 40% structured pruning criterion x BN vs BN_GB
    ax = axes[0]
    struct = supp_agg[supp_agg["compression"].str.startswith("structured")].copy()
    struct["criterion"] = [
        _extract_criterion(str(c), str(m))
        for c, m in zip(struct["compression"], struct["model"])
    ]
    crits = [c for c in ["random", "l1", "taylor_minimax", "taylor_pooled"] if c in set(struct["criterion"])]
    recs = [r for r in ["none", "bn", "bn_gb"] if r in set(struct["recovery"])]
    if crits and recs:
        x = np.arange(len(crits))
        width = min(0.24, 0.78 / len(recs))
        rec_colors = {"none": "#8c8c8c", "bn": "#1f77b4", "bn_gb": "#2ca02c"}
        for i, rec in enumerate(recs):
            sub = struct[struct["recovery"] == rec]
            vals = [float(sub[sub["criterion"] == c]["wga_mean"].iloc[0]) * 100.0 if c in set(sub["criterion"]) else 0.0 for c in crits]
            errs = [float(sub[sub["criterion"] == c]["wga_std"].iloc[0]) * 100.0 if c in set(sub["criterion"]) else 0.0 for c in crits]
            offs = x + (i - (len(recs) - 1) / 2.0) * width
            bars = ax.bar(offs, vals, yerr=errs, capsize=3, width=width, color=rec_colors.get(rec, "#444444"), label=rec, alpha=0.88)
            for b, v, e in zip(bars, vals, errs):
                ax.text(b.get_x() + b.get_width() / 2, v + e + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(crits)
        ax.legend(title="Recovery", fontsize=8.5)
    else:
        ax.text(0.5, 0.5, "No structured control rows", ha="center", va="center")
    ax.set_title("GDRO Structured (40%): Criterion × BN vs. Balanced BN", fontsize=10.5)
    ax.set_ylabel("Test Worst-Group Accuracy (%)", fontsize=10)
    ax.set_ylim(0, 95)
    ax.grid(axis="y", alpha=0.25)

    # Right: Post-INT8 logit_bias control (pair base before _bias cleanly)
    ax = axes[1]
    int8_s = supp_agg[supp_agg["compression"].str.contains("int8")].copy()
    int8_s["is_bias"] = (int8_s["recovery"] == "logit_bias").astype(int)
    int8_s = int8_s.sort_values(["compression", "is_bias"], ascending=[False, True])
    if not int8_s.empty:
        x = np.arange(len(int8_s))
        width = 0.36
        ax.bar(x - width / 2, int8_s["overall_mean"] * 100.0, width=width, color="#4c72b0", label="Overall Acc (%)", alpha=0.85)
        bars_w = ax.bar(x + width / 2, int8_s["wga_mean"] * 100.0, yerr=int8_s["wga_std"] * 100.0, capsize=3, width=width, color="#d62728", label="WGA (%)", alpha=0.9)
        for b, v, e in zip(bars_w, int8_s["wga_mean"] * 100.0, int8_s["wga_std"] * 100.0):
            ax.text(b.get_x() + b.get_width() / 2, v + e + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(int8_s["model"], rotation=18, ha="right", fontsize=8.5)
        ax.legend(fontsize=8.5)
    else:
        ax.text(0.5, 0.5, "No INT8 bias control rows", ha="center", va="center")
    ax.set_title("GDRO ORT INT8 (11.3 MB): Post-Quantization Logit-Bias Rescue", fontsize=10.5)
    ax.set_ylabel("Test Accuracy (%)", fontsize=10)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Literature-Survey Controls Supplement (Committed GDRO Backbones, 3 Seeds)", fontsize=12.5, fontweight="bold")
    fig.subplots_adjust(top=0.87, wspace=0.22)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_phase3_plots(
    csv_path: str = "results/results.csv",
    out_dir: str = "results",
    supp_csv_path: str = None,
) -> List[str]:
    """Generate all Phase 3 figures from results CSV and return their paths."""
    agg = aggregate_results(csv_path, split="test")
    os.makedirs(out_dir, exist_ok=True)
    paths = [
        _plot_pareto(agg, os.path.join(out_dir, "phase3_pareto_frontier.png")),
        _plot_criterion_ablation(agg, os.path.join(out_dir, "phase3_criterion_ablation.png")),
        _plot_recovery_ladder(agg, os.path.join(out_dir, "phase3_recovery_ladder.png")),
        _plot_int8_calibration(agg, os.path.join(out_dir, "phase3_int8_calibration.png")),
        _plot_unstructured_recovery(agg, os.path.join(out_dir, "phase3_unstructured_recovery.png")),
    ]
    if supp_csv_path:
        supp_agg = aggregate_results(supp_csv_path, split="test")
        paths.append(_plot_controls_supplement(supp_agg, os.path.join(out_dir, "phase3_controls_supplement.png")))
    return paths


def main():
    ap = argparse.ArgumentParser(description="Generate Phase 3 analysis plots from results.csv")
    ap.add_argument("--csv", default="results/results.csv")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--supp", default=None, help="Optional supplement controls CSV")
    args = ap.parse_args()
    paths = make_phase3_plots(args.csv, args.out_dir, supp_csv_path=args.supp)
    for p in paths:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
