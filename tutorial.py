"""Tutorial: reproduce representative main results from cached predictions.

Run:
    python tutorial.py

Uses only numpy, pandas and scikit-learn. Reads the derived labels and the
cached seed-42 predictions shipped in data/, recomputes ECE, AUC and Brier
for every test set and model, and prints the table checked against
expected_outputs.txt.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss

HERE = Path(__file__).parent

if not (HERE / "data" / "predictions_seed42.json").exists():
    import assemble_data
    assemble_data.main()


def ece(y, p, n_bins=15):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if m.sum():
            total += m.sum() / len(y) * abs(p[m].mean() - y[m].mean())
    return total


def main():
    preds = json.loads((HERE / "data" / "predictions_seed42.json").read_text())
    hold = json.loads((HERE / "data" / "holdout_ablation.json").read_text())
    print(f"{'cell':28s} {'method':12s} {'ECE':>7s} {'AUC':>7s} {'Brier':>7s}")
    for cell in sorted(preds):
        y = np.array(preds[cell]["y"])
        for method in ["raw", "TS", "Isotonic", "IsoBBSE", "ConstantPrev"]:
            p = np.array(preds[cell]["methods"][method])
            print(
                f"{cell:28s} {method:12s} {ece(y, p):7.3f} "
                f"{roc_auc_score(y, p):7.3f} {brier_score_loss(y, p):7.3f}"
            )

    hp = json.loads((HERE / "data" / "holdout_predictions_seed42.json").read_text())
    print("\nHoldout ablation (AUC recomputed from per-sample predictions, seed 42)")
    print(f"{'supertype':10s} {'full':>7s} {'zeroed':>7s} {'peptide':>8s}")
    for st in ("A2", "A3", "B7", "B44"):
        y = np.array(hp[st]["y"])
        print(f"{st:10s} {roc_auc_score(y, hp[st]['full']):7.3f} "
              f"{roc_auc_score(y, hp[st]['zeroed']):7.3f} "
              f"{roc_auc_score(y, hp[st]['peptide_only']):8.3f}")


if __name__ == "__main__":
    main()
