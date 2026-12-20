"""Regenerate Figures 2-4 from the corrected re-analysis."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = Path(__file__).parent.parent / "results"
ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "revised" if (ROOT / "revised").exists() else ROOT
FIG = REV / "figures"
FIG.mkdir(parents=True, exist_ok=True)

TESTS = ["di_test", "itsndb", "itsndb_clean", "itsndb_val", "neovax"]
LABELS = ["TESLA", "ITSNdb", "ITSNdb-\nClean", "ITSNdb-\nVal", "NeoVax"]
COLORS = {
    "raw": "#7F7F7F",
    "TS": "#3E6D89",
    "Isotonic": "#55A868",
    "IsoBBSE": "#C44E52",
    "WeightedIsoBBSE": "#8172B2",
    "ConstantPrev": "#8C564B",
    "OraclePSC": "#B9C5CB",
}
MARKERS = {"raw": "o", "Isotonic": "s", "IsoBBSE": "^", "ConstantPrev": "D"}


def _style(ax, labelsize=9):
    ax.tick_params(axis="both", labelsize=labelsize)
    ax.grid(axis="y", alpha=0.25)


def ece_bars(data):
    agg = data["aggregate"]["cells"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    panels = [
        (axes[0], "MHCflurry", ["TS", "Isotonic", "IsoBBSE", "ConstantPrev", "OraclePSC"]),
        (axes[1], "ESM2MLP", ["raw", "TS", "Isotonic", "IsoBBSE", "ConstantPrev", "OraclePSC"]),
    ]
    handles, labels = {}, {}
    for ax, model, methods in panels:
        x = np.arange(len(TESTS))
        width = 0.16
        for i, m in enumerate(methods):
            vals = [agg[f"{t}|{model}"][m]["ece"]["mean"] for t in TESTS]
            errs = [agg[f"{t}|{model}"][m]["ece"]["std"] for t in TESTS]
            bars = ax.bar(x + (i - (len(methods) - 1) / 2) * width, vals, width,
                          yerr=errs, capsize=2, color=COLORS.get(m, "#333"))
            handles[m] = bars[0]
            labels[m] = m
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS, fontsize=9)
        ax.set_title("MHCflurry (binding proxy excluded)" if model == "MHCflurry"
                     else "ESM-2 MLP (probability model)", fontsize=10)
        ax.set_ylim(0, 1.0)
        _style(ax)
    axes[0].set_ylabel("Expected Calibration Error (ECE)", fontsize=10)
    fig.legend([handles[k] for k in labels], list(labels.values()),
               loc="upper center", ncol=6, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "fig_ece_errorbars.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def reliability(data):
    cells = data["seed42"]["cells"]
    methods = ["raw", "Isotonic", "IsoBBSE", "ConstantPrev"]
    fig = plt.figure(figsize=(11.5, 6.8))
    gs = fig.add_gridspec(2, 6, hspace=0.38, wspace=0.35)
    positions = [(0, 0), (0, 2), (0, 4), (1, 1), (1, 3)]
    bins = np.linspace(0, 1, 11)
    axes = []
    for (r, c), test, label in zip(positions, TESTS, LABELS):
        ax = fig.add_subplot(gs[r, c:c + 2])
        axes.append(ax)
        cdat = cells[f"{test}|ESM2MLP"]
        y = np.array(cdat["y_seed42"])
        for m in methods:
            p = np.array(cdat["predictions_seed42"][m])
            conf, acc = [], []
            for i in range(10):
                lo, hi = bins[i], bins[i + 1]
                mask = (p >= lo) & (p < hi if i < 9 else p <= hi)
                if mask.sum():
                    conf.append(p[mask].mean())
                    acc.append(y[mask].mean())
            if conf:
                ax.plot([0, 1], [0, 1], color="#999999", lw=0.7, ls="--", zorder=1)
                ax.plot(conf, acc, marker=MARKERS[m], ms=4, lw=1.3,
                        color=COLORS[m], label=m, zorder=3)
        ax.set_title(label.replace("\n", " "), fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_box_aspect(1)
        ax.set_xlabel("predicted probability", fontsize=8.5)
        _style(ax, 8.5)
    axes[0].set_ylabel("empirical frequency", fontsize=9)
    axes[3].set_ylabel("empirical frequency", fontsize=9)
    handles = [plt.Line2D([], [], color=COLORS[m], marker=MARKERS[m], lw=1.3, label=m)
               for m in methods]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.subplots_adjust(bottom=0.13, top=0.95)
    fig.savefig(FIG / "fig_reliability_diagrams.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def holdout(data):
    h = data["holdout"]
    sts = ["A2", "A3", "B7", "B44"]
    variants = [("full", "Full (491-dim)", "#3E6D89"),
                ("zeroed", "Zeroed at test", "#D69A4B"),
                ("peptide_only", "Peptide-only", "#388A86")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    x = np.arange(len(sts))
    width = 0.25
    for i, (v, lab, color) in enumerate(variants):
        auc = [h[s][v]["raw"]["auc"]["mean"] for s in sts]
        auc_e = [h[s][v]["raw"]["auc"]["std"] for s in sts]
        ece = [h[s][v]["raw"]["ece"]["mean"] for s in sts]
        ece_e = [h[s][v]["raw"]["ece"]["std"] for s in sts]
        axes[0].bar(x + (i - 1) * width, auc, width, yerr=auc_e, capsize=2,
                    label=lab, color=color)
        axes[1].bar(x + (i - 1) * width, ece, width, yerr=ece_e, capsize=2,
                    label=lab, color=color)
    axes[0].axhline(0.5, color="#777777", lw=0.7, ls="--")
    for ax, ylab in ((axes[0], "AUC"), (axes[1], "Raw ECE")):
        ax.set_xticks(x)
        ax.set_xticklabels(sts, fontsize=9)
        ax.set_xlabel("held-out supertype", fontsize=9)
        ax.set_ylabel(ylab, fontsize=10)
        ax.set_ylim(0, 1.0 if ylab == "AUC" else 0.95)
        _style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "fig_holdout_errorbars.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def main():
    data = json.loads((RES / "reanalysis.json").read_text())
    ece_bars(data)
    reliability(data)
    holdout(data)
    print("regenerated figures in", FIG)


if __name__ == "__main__":
    main()
