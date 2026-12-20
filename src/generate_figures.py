"""Generate publication figures from experiment results."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_PATH = Path(__file__).parent.parent / "results" / "main_results.json"
FIGURES_DIR = Path(__file__).parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

COLORS = {
    "raw": "#888888",
    "TS": "#4DBEEE",
    "PerSupertypeTS": "#77AC30",
    "Isotonic": "#EDB120",
    "PSC": "#7E2F8E",
    "TS+PSC": "#A2142F",
    "WeightedIso": "#0072BD",
    "IsoPSC": "#D95F02",
    "BBSE": "#66A61E",
    "IsoBBSE": "#E7298A",
    "WeightedIsoBBSE": "#1B9E77",
    "OraclePSC": "#000000",
}

TEST_LABELS = {
    "di_test": "DI Test\n(same-src)",
    "itsndb": "ITSNdb\n(cross-src)",
    "itsndb_clean": "ITSNdb-Clean\n(cross-src)",
    "itsndb_val": "ITSNdb-Val\n(cross-src)",
    "neovax": "NeoVax\n(cross-cohort)",
}

METHOD_ORDER = [
    "raw",
    "TS",
    "PerSupertypeTS",
    "Isotonic",
    "PSC",
    "TS+PSC",
    "IsoPSC",
    "BBSE",
    "IsoBBSE",
    "WeightedIso",
    "WeightedIsoBBSE",
    "OraclePSC",
]

METHOD_LABELS = {
    "raw": "Raw",
    "TS": "TS",
    "PerSupertypeTS": "PerST-TS",
    "Isotonic": "Iso",
    "PSC": "PSC(EM)",
    "TS+PSC": "TS+PSC",
    "IsoPSC": "Iso+PSC",
    "BBSE": "BBSE",
    "IsoBBSE": "Iso+BBSE",
    "ConstantPrev": "ConstPrev",
    "WeightedIso": "Wgt-Iso",
    "WeightedIsoBBSE": "Wgt-Iso+BBSE",
    "OraclePSC": "Oracle",
}


def load_results():
    with open(RESULTS_PATH) as f:
        return json.load(f)


def fig_ece_comparison(data):
    """Grouped bar chart: ECE across calibration methods for each test set (ESM2MLP)."""
    main = data["main_results"]
    test_names = ["di_test", "itsndb", "itsndb_clean", "itsndb_val", "neovax"]
    methods = [
        "raw",
        "TS",
        "Isotonic",
        "PSC",
        "IsoPSC",
        "BBSE",
        "IsoBBSE",
        "WeightedIso",
        "WeightedIsoBBSE",
        "OraclePSC",
    ]

    fig, ax = plt.subplots(figsize=(10, 3.5))

    n_tests = len(test_names)
    n_methods = len(methods)
    bar_width = 0.08
    x = np.arange(n_tests)

    for i, method in enumerate(methods):
        eces = []
        for test_name in test_names:
            model_data = main[test_name].get("ESM2MLP", {})
            if method == "raw":
                eces.append(model_data.get("raw", {}).get("ece", 0))
            else:
                eces.append(model_data.get(method, {}).get("ece", 0))
        offset = (i - n_methods / 2 + 0.5) * bar_width
        bars = ax.bar(
            x + offset,
            eces,
            bar_width,
            label=METHOD_LABELS[method],
            color=COLORS.get(method, "#999"),
            edgecolor="white",
            linewidth=0.3,
        )
        if method == "OraclePSC":
            for bar in bars:
                bar.set_hatch("///")
                bar.set_edgecolor("white")

    ax.set_ylabel("Expected Calibration Error (ECE)")
    ax.set_xticks(x)
    ax.set_xticklabels([TEST_LABELS[t] for t in test_names])
    ax.legend(
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.35),
        frameon=False,
        columnspacing=1.2,
    )
    ax.set_ylim(0, 1.0)
    ax.axhline(y=0.05, color="green", linestyle="--", linewidth=0.7, alpha=0.5)
    ax.text(n_tests - 0.5, 0.06, "ECE=0.05", fontsize=7, color="green", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(FIGURES_DIR / "fig_ece_comparison.pdf")
    fig.savefig(FIGURES_DIR / "fig_ece_comparison.png")
    plt.close(fig)
    print("  Saved fig_ece_comparison")


def fig_reliability_diagrams(data):
    """Reliability diagrams: 4 panels (one per test set), raw vs IsoBBSE vs Oracle."""
    rel = data["reliability_data"]
    test_names = ["di_test", "itsndb", "itsndb_clean", "itsndb_val", "neovax"]
    methods_to_show = [
        "raw",
        "Isotonic",
        "IsoBBSE",
        "ConstantPrev",
        "WeightedIsoBBSE",
        "OraclePSC",
    ]
    colors = ["#888888", "#EDB120", "#E7298A", "#A6761D", "#1B9E77", "#000000"]

    fig, axes = plt.subplots(1, 5, figsize=(15, 3), sharey=True)

    for idx, test_name in enumerate(test_names):
        ax = axes[idx]
        test_rel = rel.get(test_name, {})

        for method, color in zip(methods_to_show, colors):
            if method not in test_rel:
                continue
            bins = test_rel[method]
            bin_centers = bins["bin_centers"]
            bin_accs = bins["accuracies"]
            bin_confs = bins["confidences"]
            bin_counts = bins["counts"]

            mask = [c > 0 for c in bin_counts]
            bc = [c for c, m in zip(bin_centers, mask) if m]
            ba = [a for a, m in zip(bin_accs, mask) if m]
            bconf = [c for c, m in zip(bin_confs, mask) if m]

            marker = "s" if method == "raw" else ("D" if "Oracle" in method else "o")
            linestyle = (
                "--" if method == "raw" else ("-." if "Oracle" in method else "-")
            )
            alpha = 0.6 if method == "raw" else 1.0
            ax.plot(
                bc,
                ba,
                marker=marker,
                markersize=3.5,
                linestyle=linestyle,
                color=color,
                label=METHOD_LABELS.get(method, method),
                alpha=alpha,
                linewidth=1.2,
            )

        ax.plot([0, 1], [0, 1], "k:", linewidth=0.8, alpha=0.3)
        ax.set_xlabel("Mean predicted probability")
        if idx == 0:
            ax.set_ylabel("Fraction of positives")
        ax.set_title(TEST_LABELS[test_name].split("\n")[0])
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect("equal")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].legend(loc="upper left", frameon=False, fontsize=7)
    fig.savefig(FIGURES_DIR / "fig_reliability_diagrams.pdf")
    fig.savefig(FIGURES_DIR / "fig_reliability_diagrams.png")
    plt.close(fig)
    print("  Saved fig_reliability_diagrams")


def fig_prevalence_estimation(data):
    """Bar chart: estimated vs actual test prevalence for different estimators."""
    main = data["main_results"]
    test_names = ["di_test", "itsndb", "itsndb_clean", "itsndb_val", "neovax"]
    estimators = ["PSC", "IsoPSC", "BBSE", "IsoBBSE"]

    fig, ax = plt.subplots(figsize=(9, 3.5))

    n_tests = len(test_names)
    n_est = len(estimators) + 1
    bar_width = 0.14
    x = np.arange(n_tests)

    actual_prevs = []
    for test_name in test_names:
        n_pos = main[test_name].get("n_pos", 0)
        n_test = main[test_name].get("n_test", 1)
        actual_prevs.append(n_pos / n_test)

    ax.bar(
        x - (n_est / 2 - 0.5) * bar_width,
        actual_prevs,
        bar_width,
        label="Actual",
        color="#000000",
        edgecolor="white",
        linewidth=0.3,
    )

    for i, est in enumerate(estimators):
        est_prevs = []
        for test_name in test_names:
            model_data = main[test_name].get("ESM2MLP", {})
            est_data = model_data.get(est, {})
            est_prevs.append(est_data.get("estimated_prev", 0.418))

        offset = (i + 1 - n_est / 2 + 0.5) * bar_width
        ax.bar(
            x + offset,
            est_prevs,
            bar_width,
            label=METHOD_LABELS.get(est, est),
            color=COLORS.get(est, "#999"),
            edgecolor="white",
            linewidth=0.3,
            alpha=0.85,
        )

    ax.set_ylabel("Estimated prevalence")
    ax.set_xticks(x)
    ax.set_xticklabels([TEST_LABELS[t].split("\n")[0] for t in test_names])
    ax.axhline(y=0.418, color="red", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.text(0.1, 0.43, "Train prev=0.418", fontsize=7, color="red", alpha=0.7)
    ax.set_ylim(0, 1.1)
    ax.legend(ncol=3, frameon=False, fontsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(FIGURES_DIR / "fig_prevalence_estimation.pdf")
    fig.savefig(FIGURES_DIR / "fig_prevalence_estimation.png")
    plt.close(fig)
    print("  Saved fig_prevalence_estimation")


def fig_ece_heatmap(data):
    """Heatmap: ECE across models × methods × test sets."""
    main = data["main_results"]
    test_names = ["di_test", "itsndb", "itsndb_clean", "itsndb_val", "neovax"]
    models = ["ESM2MLP", "ESM2LR", "MHCflurry"]
    methods = [
        "raw",
        "TS",
        "Isotonic",
        "PSC",
        "IsoPSC",
        "BBSE",
        "IsoBBSE",
        "WeightedIso",
        "WeightedIsoBBSE",
        "OraclePSC",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    im = None

    for idx, model in enumerate(models):
        ax = axes[idx]
        ece_matrix = np.zeros((len(methods), len(test_names)))

        for i, method in enumerate(methods):
            for j, test_name in enumerate(test_names):
                model_data = main[test_name].get(model, {})
                if method == "raw":
                    ece_matrix[i, j] = model_data.get("raw", {}).get("ece", 0)
                else:
                    ece_matrix[i, j] = model_data.get(method, {}).get("ece", 0)

        im = ax.imshow(ece_matrix, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=0.6)
        ax.set_xticks(range(len(test_names)))
        ax.set_xticklabels(
            [TEST_LABELS[t].split("\n")[0] for t in test_names], rotation=30, ha="right"
        )
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([METHOD_LABELS.get(m, m) for m in methods])
        ax.set_title(model)

        for i in range(len(methods)):
            for j in range(len(test_names)):
                val = ece_matrix[i, j]
                color = "white" if val > 0.35 else "black"
                ax.text(
                    j,
                    i,
                    f"{val:.3f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color=color,
                )

    fig.colorbar(im, ax=axes, label="ECE", shrink=0.8, pad=0.02)
    fig.savefig(FIGURES_DIR / "fig_ece_heatmap.pdf")
    fig.savefig(FIGURES_DIR / "fig_ece_heatmap.png")
    plt.close(fig)
    print("  Saved fig_ece_heatmap")


def fig_holdout_ece(data):
    """Bar chart: ECE under supertype holdout for different methods."""
    holdout = data.get("holdout_results", {})
    if not holdout:
        print("  Skipping fig_holdout_ece — no holdout results")
        return

    holdout_names = list(holdout.keys())
    methods = ["raw", "TS", "PSC", "IsoPSC", "BBSE", "IsoBBSE", "OraclePSC"]

    fig, ax = plt.subplots(figsize=(7, 3.5))

    n_hold = len(holdout_names)
    n_methods = len(methods)
    bar_width = 0.1
    x = np.arange(n_hold)

    for i, method in enumerate(methods):
        eces = []
        for name in holdout_names:
            eces.append(holdout[name].get(method, {}).get("ece", 0))
        offset = (i - n_methods / 2 + 0.5) * bar_width
        ax.bar(
            x + offset,
            eces,
            bar_width,
            label=METHOD_LABELS.get(method, method),
            color=COLORS.get(method, "#999"),
            edgecolor="white",
            linewidth=0.3,
        )

    ax.set_ylabel("ECE")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Hold-{h}" for h in holdout_names])
    ax.set_xlabel("Held-out HLA supertype")
    ax.legend(
        ncol=4,
        frameon=False,
        fontsize=7,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.25),
    )
    ax.set_ylim(0, 1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(FIGURES_DIR / "fig_holdout_ece.pdf")
    fig.savefig(FIGURES_DIR / "fig_holdout_ece.png")
    plt.close(fig)
    print("  Saved fig_holdout_ece")


def fig_mc_dropout_abstention(data):
    """Coverage-accuracy curve for MC-dropout abstention."""
    main = data["main_results"]
    test_names = ["di_test", "itsndb", "itsndb_clean", "itsndb_val", "neovax"]

    fig, ax = plt.subplots(figsize=(5, 3.5))

    markers = ["o", "s", "D", "^", "v"]
    colors = ["#0072BD", "#D95F02", "#1B9E77", "#E7298A", "#7570B3"]

    for idx, test_name in enumerate(test_names):
        model_data = main[test_name].get("ESM2MLP", {})
        raw = model_data.get("raw", {})
        abst = raw.get("mc_dropout_abstention", {})
        if not abst:
            continue

        coverages = []
        accuracies = []
        precisions = []
        for key in sorted(abst.keys()):
            coverages.append(abst[key]["coverage"])
            accuracies.append(abst[key]["accuracy"])
            precisions.append(abst[key]["precision@k"])

        ax.plot(
            coverages,
            accuracies,
            marker=markers[idx],
            color=colors[idx],
            label=TEST_LABELS[test_name].split("\n")[0],
            linewidth=1.5,
            markersize=5,
        )

    ax.set_xlabel("Coverage (fraction of samples retained)")
    ax.set_ylabel("Accuracy")
    ax.legend(frameon=False, fontsize=8)
    ax.set_xlim(0.4, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(FIGURES_DIR / "fig_mc_dropout_abstention.pdf")
    fig.savefig(FIGURES_DIR / "fig_mc_dropout_abstention.png")
    plt.close(fig)
    print("  Saved fig_mc_dropout_abstention")


def fig_prevalence_scatter(data):
    """Scatter: estimated prevalence (x) vs actual prevalence (y) for each estimator."""
    main = data["main_results"]
    test_names = ["di_test", "itsndb", "itsndb_clean", "itsndb_val", "neovax"]
    estimators = ["PSC", "IsoPSC", "BBSE", "IsoBBSE"]
    est_labels = ["PSC (EM)", "Iso+PSC (EM)", "BBSE", "Iso+BBSE"]
    colors = ["#7E2F8E", "#D95F02", "#66A61E", "#E7298A"]

    actual_prevs = []
    for test_name in test_names:
        n_pos = main[test_name].get("n_pos", 0)
        n_test = main[test_name].get("n_test", 1)
        actual_prevs.append(n_pos / n_test)

    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True)

    for idx, (est, label, color) in enumerate(zip(estimators, est_labels, colors)):
        ax = axes[idx]
        est_prevs = []
        for test_name in test_names:
            model_data = main[test_name].get("ESM2MLP", {})
            est_data = model_data.get(est, {})
            est_prevs.append(est_data.get("estimated_prev", 0.418))

        ax.scatter(
            est_prevs,
            actual_prevs,
            c=color,
            s=60,
            zorder=5,
            edgecolors="white",
            linewidth=0.5,
        )

        for i, test_name in enumerate(test_names):
            ax.annotate(
                TEST_LABELS[test_name].split("\n")[0],
                (est_prevs[i], actual_prevs[i]),
                fontsize=6,
                xytext=(5, 5),
                textcoords="offset points",
            )

        ax.plot([0, 1], [0, 1], "k:", linewidth=0.8, alpha=0.3)
        ax.axvline(x=0.418, color="red", linestyle="--", linewidth=0.7, alpha=0.3)
        ax.set_xlabel("Estimated prevalence")
        if idx == 0:
            ax.set_ylabel("Actual prevalence")
        ax.set_title(label)
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 0.75)
        ax.set_aspect("auto")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.savefig(FIGURES_DIR / "fig_prevalence_scatter.pdf")
    fig.savefig(FIGURES_DIR / "fig_prevalence_scatter.png")
    plt.close(fig)
    print("  Saved fig_prevalence_scatter")


if __name__ == "__main__":
    print("Generating figures...")
    data = load_results()

    fig_ece_comparison(data)
    fig_reliability_diagrams(data)
    fig_ece_heatmap(data)
    fig_holdout_ece(data)
    fig_mc_dropout_abstention(data)
    fig_prevalence_estimation(data)
    fig_prevalence_scatter(data)

    print(f"\nAll figures saved to {FIGURES_DIR}")
