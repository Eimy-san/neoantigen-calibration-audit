"""Regenerate Supplementary Figure S1 (AUC/AUPRC summary) from current results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "revised" if (ROOT / "revised").exists() else ROOT
RES = Path(__file__).parent.parent / "results"
OUT = REV / "figures" / "fig_auc_summary.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

TESTS = ["di_test", "itsndb", "itsndb_clean", "itsndb_val", "neovax"]
LABELS = ["TESLA", "ITSNdb", "ITSNdb-\nClean", "ITSNdb-\nVal", "NeoVax"]
MODELS = ["MHCflurry", "ESM2MLP", "ESM2LR"]
COLORS = {"MHCflurry": "#3E6D89", "ESM2MLP": "#D69A4B", "ESM2LR": "#388A86"}
PRETTY = {"MHCflurry": "MHCflurry", "ESM2MLP": "ESM-2 MLP", "ESM2LR": "ESM-2 LR"}


def main():
    a = json.loads((RES / "reanalysis.json").read_text())["aggregate"]["cells"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    x = np.arange(len(TESTS))
    width = 0.25
    for ax, metric in ((axes[0], "auc"), (axes[1], "auprc")):
        for i, m in enumerate(MODELS):
            vals = [a[f"{t}|{m}"]["raw"][metric]["mean"] for t in TESTS]
            errs = [a[f"{t}|{m}"]["raw"][metric]["std"] for t in TESTS]
            ax.bar(
                x + (i - 1) * width,
                vals,
                width,
                yerr=errs,
                capsize=2,
                color=COLORS[m],
                label=PRETTY[m],
                edgecolor="#333333",
                linewidth=0.4,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS, fontsize=8)
        ax.set_ylabel("AUC" if metric == "auc" else "AUPRC", fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="y", labelsize=8)
    axes[0].legend(
        fontsize=8,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
