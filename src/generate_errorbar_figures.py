"""Generate error-bar figures from multi-seed results."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

FIG_DIR = Path(__file__).parent.parent / "figures"
RESULTS_PATH = Path(__file__).parent.parent / "results" / "multiseed_results.json"

with open(RESULTS_PATH) as f:
    data = json.load(f)

main = data["main_results"]
holdout = data["holdout_results"]

TEST_SETS = ["di_test", "itsndb", "itsndb_clean", "itsndb_val", "neovax"]
TEST_LABELS = [
    "DI Test\n(same-src)",
    "ITSNdb\n(cross-src)",
    "ITSNdb-Clean\n(cross-src)",
    "ITSNdb-Val\n(cross-src)",
    "NeoVax\n(cross-cohort)",
]
MODELS = ["ESM2MLP", "ESM2LR", "MHCflurry"]
CAL_METHODS = [
    "raw",
    "TS",
    "Isotonic",
    "PSC",
    "IsoPSC",
    "BBSE",
    "IsoBBSE",
    "ConstantPrev",
    "WeightedIsoBBSE",
    "OraclePSC",
]
CAL_LABELS = [
    "Raw",
    "TS",
    "Isotonic",
    "PSC(EM)",
    "IsoPSC",
    "BBSE",
    "IsoBBSE",
    "ConstPrev",
    "Wgt-IsoBBSE",
    "Oracle",
]
COLORS = [
    "#888888",
    "#4DBEEE",
    "#77AC30",
    "#D95319",
    "#EDB120",
    "#7E2F8E",
    "#0072BD",
    "#A6761D",
    "#A2142F",
    "#000000",
]

METRICS = ["ece", "auc", "precision@10", "brier"]
METRIC_LABELS = ["ECE (down)", "AUC (up)", "Precision@10 (up)", "Brier Score (down)"]


def fig_ece_errorbars():
    """ECE bar chart with error bars across seeds for each model x test set."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
    bar_width = 0.09
    x = np.arange(len(TEST_SETS))

    for ax_idx, model in enumerate(MODELS):
        ax = axes[ax_idx]
        for i, (cal, label, color) in enumerate(zip(CAL_METHODS, CAL_LABELS, COLORS)):
            means = []
            stds = []
            for ts in TEST_SETS:
                d = main.get(ts, {}).get(model, {}).get(cal, {})
                if d and "ece" in d:
                    means.append(d["ece"]["mean"])
                    stds.append(d["ece"]["std"])
                else:
                    means.append(0)
                    stds.append(0)
            offset = (i - len(CAL_METHODS) / 2 + 0.5) * bar_width
            bars = ax.bar(
                x + offset,
                means,
                bar_width,
                yerr=stds,
                label=label,
                color=color,
                alpha=0.85,
                capsize=2,
                edgecolor="white",
                linewidth=0.5,
            )
        ax.set_title(model, fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(TEST_LABELS, fontsize=9)
        ax.set_ylabel("ECE (down)" if ax_idx == 0 else "", fontsize=12)
        ax.set_ylim(0, 1.05)
        ax.axhline(y=0.05, color="green", linestyle="--", alpha=0.3, linewidth=0.8)
        ax.grid(axis="y", alpha=0.3)

    axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, ncol=1)
    plt.tight_layout()
    for fmt in ["pdf", "png"]:
        fig.savefig(FIG_DIR / f"fig_ece_errorbars.{fmt}", dpi=300, bbox_inches="tight")
    plt.close()
    print("  fig_ece_errorbars done")


def fig_ece_summary():
    """Summary: best calibration method ECE (mean+/-std) vs raw, per test set."""
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(TEST_SETS))
    bar_width = 0.25

    for i, model in enumerate(MODELS):
        raw_ece = []
        best_ece = []
        best_std = []
        best_names = []
        oracle_ece = []
        for ts in TEST_SETS:
            d = main.get(ts, {}).get(model, {})
            raw_ece.append(d.get("raw", {}).get("ece", {}).get("mean", 0))

            best_method = None
            best_val = float("inf")
            for cal in CAL_METHODS:
                if cal == "raw" or cal == "OraclePSC":
                    continue
                v = d.get(cal, {}).get("ece", {}).get("mean", 999)
                if v < best_val:
                    best_val = v
                    best_method = cal
            best_ece.append(best_val)
            best_std.append(d.get(best_method, {}).get("ece", {}).get("std", 0))
            best_names.append(best_method)
            oracle_ece.append(d.get("OraclePSC", {}).get("ece", {}).get("mean", 0))

        offset = (i - 1) * bar_width * 1.1
        ax.bar(
            x + offset - bar_width / 2,
            raw_ece,
            bar_width * 0.8,
            alpha=0.6,
            label=f"{model} Raw" if i == 0 else f"{model} Raw",
            color=f"C{i * 2}",
        )
        ax.bar(
            x + offset + bar_width / 2,
            best_ece,
            bar_width * 0.8,
            yerr=best_std,
            capsize=3,
            label=f"{model} Best Cal",
            color=f"C{i * 2 + 1}",
            alpha=0.85,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(TEST_LABELS, fontsize=10)
    ax.set_ylabel("ECE (down)", fontsize=12)
    ax.set_title(
        "Raw vs Best Calibration Method ECE (mean +/- std, 5 seeds)",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(fontsize=9, ncol=3)
    ax.set_ylim(0, 0.8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    for fmt in ["pdf", "png"]:
        fig.savefig(FIG_DIR / f"fig_ece_summary.{fmt}", dpi=300, bbox_inches="tight")
    plt.close()
    print("  fig_ece_summary done")


def fig_holdout_errorbars():
    """AUC and ECE under supertype holdout: full model vs peptide-only control."""
    holdout_sts = [st for st in ["A2", "A3", "B7", "B44"] if st in holdout]
    if not holdout_sts:
        print("  fig_holdout_errorbars skipped (no data)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    bar_width = 0.3
    x = np.arange(len(holdout_sts))

    panels = [
        (
            "auc",
            "AUC (up)",
            "AUC under HLA Supertype Hold-out",
            (0, 0.85),
            0.5,
            "Random",
        ),
        (
            "ece",
            "ECE (down)",
            "ECE under HLA Supertype Hold-out",
            (0, 1.05),
            0.05,
            "ECE=0.05",
        ),
    ]

    for ax, (metric, ylabel, title, ylim, baseline, bl_label) in zip(axes, panels):
        full_means, full_stds, pep_means, pep_stds = [], [], [], []
        for st in holdout_sts:
            d_full = holdout.get(st, {}).get("raw", {}).get(metric, {})
            d_pep = holdout.get(st, {}).get("peptide_only_raw", {}).get(metric, {})
            full_means.append(d_full.get("mean", 0))
            full_stds.append(d_full.get("std", 0))
            pep_means.append(d_pep.get("mean", 0))
            pep_stds.append(d_pep.get("std", 0))

        ax.bar(
            x - bar_width / 2,
            full_means,
            bar_width,
            yerr=full_stds,
            capsize=4,
            label="Full model (491-dim)",
            color="#0072BD",
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.bar(
            x + bar_width / 2,
            pep_means,
            bar_width,
            yerr=pep_stds,
            capsize=4,
            label="Peptide-only (480-dim)",
            color="#D95319",
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )

        for i in range(len(holdout_sts)):
            ax.text(
                x[i] - bar_width / 2,
                full_means[i] + full_stds[i] + 0.02,
                f"{full_means[i]:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
            ax.text(
                x[i] + bar_width / 2,
                pep_means[i] + pep_stds[i] + 0.02,
                f"{pep_means[i]:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        ax.set_xticks(x)
        ax.set_xticklabels([f"HLA-{st}\nhold-out" for st in holdout_sts], fontsize=10)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(f"{title} (mean +/- std, 5 seeds)", fontsize=12, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.axhline(y=baseline, color="red", linestyle="--", alpha=0.4, linewidth=1)
        ax.grid(axis="y", alpha=0.3)

    axes[0].legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    for fmt in ["pdf", "png"]:
        fig.savefig(
            FIG_DIR / f"fig_holdout_errorbars.{fmt}", dpi=300, bbox_inches="tight"
        )
    plt.close()
    print("  fig_holdout_errorbars done")


def fig_auc_summary():
    """Dual-panel AUC and AUPRC bar charts with error bars."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    bar_width = 0.25
    x = np.arange(len(TEST_SETS))

    for ax_idx, metric in enumerate(["auc", "auprc"]):
        ax = axes[ax_idx]
        for i, model in enumerate(MODELS):
            means = []
            stds = []
            for ts in TEST_SETS:
                d = main.get(ts, {}).get(model, {}).get("raw", {})
                if d and metric in d:
                    means.append(d[metric]["mean"])
                    stds.append(d[metric]["std"])
                else:
                    means.append(0)
                    stds.append(0)
            offset = (i - 1) * bar_width
            ax.bar(
                x + offset,
                means,
                bar_width,
                yerr=stds,
                capsize=3,
                label=model,
                color=f"C{i}",
                alpha=0.85,
                edgecolor="white",
                linewidth=0.5,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(TEST_LABELS, fontsize=9)
        ylabel = "AUC (higher better)" if metric == "auc" else "AUPRC (higher better)"
        title = "AUC" if metric == "auc" else "AUPRC"
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(
            f"{title} across Test Sets (mean +/- std, 5 seeds)",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend(fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.3, linewidth=0.8)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    for fmt in ["pdf", "png"]:
        fig.savefig(FIG_DIR / f"fig_auc_summary.{fmt}", dpi=300, bbox_inches="tight")
    plt.close()
    print("  fig_auc_summary done")


def fig_brier_errorbars():
    """Brier score bar chart with error bars for MHCflurry."""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    bar_width = 0.09
    x = np.arange(len(TEST_SETS))

    for i, (cal, label, color) in enumerate(zip(CAL_METHODS, CAL_LABELS, COLORS)):
        means = []
        stds = []
        for ts in TEST_SETS:
            d = main.get(ts, {}).get("MHCflurry", {}).get(cal, {})
            if d and "brier" in d:
                means.append(d["brier"]["mean"])
                stds.append(d["brier"]["std"])
            else:
                means.append(0)
                stds.append(0)
        offset = (i - len(CAL_METHODS) / 2 + 0.5) * bar_width
        ax.bar(
            x + offset,
            means,
            bar_width,
            yerr=stds,
            label=label,
            color=color,
            alpha=0.85,
            capsize=2,
            edgecolor="white",
            linewidth=0.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(TEST_LABELS, fontsize=10)
    ax.set_ylabel("Brier Score (down)", fontsize=12)
    ax.set_title(
        "Brier Score - MHCflurry (mean +/- std, 5 seeds)", fontsize=13, fontweight="bold"
    )
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.set_ylim(0, 0.5)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    for fmt in ["pdf", "png"]:
        fig.savefig(
            FIG_DIR / f"fig_brier_errorbars.{fmt}", dpi=300, bbox_inches="tight"
        )
    plt.close()
    print("  fig_brier_errorbars done")


if __name__ == "__main__":
    print("Generating error-bar figures from multi-seed results...")
    fig_ece_errorbars()
    fig_ece_summary()
    fig_holdout_errorbars()
    fig_auc_summary()
    fig_brier_errorbars()
    print("Done.")
