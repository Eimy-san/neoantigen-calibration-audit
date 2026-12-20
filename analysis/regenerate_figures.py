"""Regenerate the manuscript figures from the corrected re-analysis.

Replaces the original figures that predated the BBSE matrix-direction fix:
- Figure 2: ECE by method (probability-scale methods only for MHCflurry)
- Figure 3: reliability diagrams for ESM2MLP
- Figure 4: supertype-holdout ablation (full / zeroed / peptide-only)
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = Path(__file__).parent.parent / "results"
FIG = Path(__file__).parent.parent.parent / "revised" / "figures"

TESTS = ["di_test", "itsndb", "itsndb_clean", "itsndb_val", "neovax"]
LABELS = ["TESLA", "ITSNdb", "ITSNdb-Clean", "ITSNdb-Val", "NeoVax"]
COLORS = {
    "TS": "#4C72B0",
    "Isotonic": "#55A868",
    "IsoBBSE": "#C44E52",
    "WeightedIsoBBSE": "#8172B2",
    "ConstantPrev": "#8C564B",
    "OraclePSC": "#7F7F7F",
}


def ece_bars(data):
    agg = data["aggregate"]["cells"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, model, methods in (
        (
            axes[0],
            "MHCflurry",
            ["TS", "Isotonic", "IsoBBSE", "ConstantPrev", "OraclePSC"],
        ),
        (
            axes[1],
            "ESM2MLP",
            ["raw", "TS", "Isotonic", "IsoBBSE", "ConstantPrev", "OraclePSC"],
        ),
    ):
        x = np.arange(len(TESTS))
        width = 0.15
        for i, m in enumerate(methods):
            vals = [agg[f"{t}|{model}"][m]["ece"]["mean"] for t in TESTS]
            errs = [agg[f"{t}|{model}"][m]["ece"]["std"] for t in TESTS]
            ax.bar(
                x + (i - (len(methods) - 1) / 2) * width,
                vals,
                width,
                yerr=errs,
                capsize=2,
                label=m,
                color=COLORS.get(m, "#333333"),
            )
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS, rotation=20, ha="right")
        ax.set_title(
            (
                "MHCflurry (binding proxy excluded)"
                if model == "MHCflurry"
                else "ESM-2 MLP (probability model)"
            )
        )
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Expected Calibration Error (ECE)")
    axes[1].legend(fontsize=8, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_ece_errorbars.png", dpi=220)
    plt.close(fig)


def reliability(data):
    cells = data["seed42"]["cells"]
    methods = ["raw", "Isotonic", "IsoBBSE", "ConstantPrev"]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=True)
    bins = np.linspace(0, 1, 11)
    for ax, test, label in zip(axes, TESTS, LABELS):
        c = cells[f"{test}|ESM2MLP"]
        y = np.array(c["y_seed42"])
        for m in methods:
            p = np.array(c["predictions_seed42"][m])
            conf, acc, cnt = [], [], []
            for i in range(10):
                lo, hi = bins[i], bins[i + 1]
                mask = (p >= lo) & (p < hi if i < 9 else p <= hi)
                if mask.sum():
                    conf.append(p[mask].mean())
                    acc.append(y[mask].mean())
                    cnt.append(mask.sum())
            if conf:
                ax.plot([0, 1], [0, 1], color="grey", lw=0.6, ls="--")
                ax.plot(conf, acc, "o-", ms=3, lw=1.2, label=m)
        ax.set_title(label)
        ax.set_xlabel("predicted probability")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("empirical frequency")
    axes[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_reliability_diagrams.png", dpi=220)
    plt.close(fig)


def holdout(data):
    h = data["holdout"]
    sts = ["A2", "A3", "B7", "B44"]
    variants = [
        ("full", "Full (491-dim)"),
        ("zeroed", "Zeroed at test"),
        ("peptide_only", "Peptide-only"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(sts))
    width = 0.25
    for i, (v, lab) in enumerate(variants):
        auc = [h[s][v]["raw"]["auc"]["mean"] for s in sts]
        auc_e = [h[s][v]["raw"]["auc"]["std"] for s in sts]
        ece = [h[s][v]["raw"]["ece"]["mean"] for s in sts]
        ece_e = [h[s][v]["raw"]["ece"]["std"] for s in sts]
        axes[0].bar(x + (i - 1) * width, auc, width, yerr=auc_e, capsize=2, label=lab)
        axes[1].bar(x + (i - 1) * width, ece, width, yerr=ece_e, capsize=2, label=lab)
    for ax, ylab in ((axes[0], "AUC"), (axes[1], "Raw ECE")):
        ax.set_xticks(x)
        ax.set_xticklabels(sts)
        ax.set_xlabel("held-out supertype")
        ax.set_ylabel(ylab)
        ax.axhline(0.5, color="grey", lw=0.7, ls="--")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_holdout_errorbars.png", dpi=220)
    plt.close(fig)


def main():
    data = json.loads((RES / "reanalysis.json").read_text())
    ece_bars(data)
    reliability(data)
    holdout(data)
    print("regenerated figures in", FIG)


if __name__ == "__main__":
    main()
