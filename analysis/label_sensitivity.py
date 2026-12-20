"""DeepImmuno label-mapping sensitivity analysis (Reviewer 2, point 3).

Primary mapping counts only the exact annotation ``Positive``. The graded
annotations Positive-Low / Positive-Intermediate / Positive-High are encoded
as negative by the primary mapping. Here we retrain ESM2MLP on the same
peptide-grouped splits with the expanded mapping (all Positive-* counted as
positive) and compare TESLA performance.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.baselines import ESM2MLPPredictor
from src.data_loader import load_all_datasets
from src.metrics import compute_all_metrics
from src.multiseed import _set_seed

try:
    from revision.analysis.reanalyze import build_lookup, features
except ImportError:  # reproducibility package layout
    from analysis.reanalyze import build_lookup, features

OUT = Path(__file__).parent.parent / "results" / "label_sensitivity.json"
SEEDS = [42, 123, 456]


def grouped_split(df, seed):
    grp = df.groupby("peptide")["label_bin"].mean().reset_index()
    grp["label"] = (grp["label_bin"] >= 0.5).astype(int)
    idx = np.arange(len(grp))
    tr, temp = train_test_split(
        idx, test_size=0.30, random_state=seed, stratify=grp["label"]
    )
    es, cal = train_test_split(
        temp, test_size=0.50, random_state=seed, stratify=grp["label"].iloc[temp]
    )
    out = {}
    for name, ii in (("train", tr), ("es", es), ("cal", cal)):
        peps = set(grp["peptide"].iloc[ii])
        out[name] = df[df["peptide"].isin(peps)].reset_index(drop=True)
    return out


def run(seed, datasets, E, idx, expanded):
    _set_seed(seed)
    df = datasets["deepimmuno_train"].copy()
    raw = pd.read_csv("data/DeepImmuno/reproduce/data/remove0123_sample100.csv")
    lab = raw["immunogenicity"].astype(str).str.strip().str.lower()
    if expanded:
        df["label_bin"] = lab.str.startswith("positive").astype(int).values
    else:
        df["label_bin"] = (lab == "positive").astype(int).values
    sp = grouped_split(df, seed)

    X_tr, X_es, X_cal = (features(sp[k], E, idx) for k in ("train", "es", "cal"))
    y_tr = sp["train"]["label_bin"].values.astype(np.float32)
    y_es = sp["es"]["label_bin"].values.astype(np.float32)
    mlp = ESM2MLPPredictor(X_tr.shape[1])
    mlp.fit(X_tr, y_tr, X_es, y_es, epochs=80, lr=1e-3, batch_size=256, patience=10)

    out = {"seed": seed, "train_prevalence": float(y_tr.mean()), "expanded": expanded}
    for name in ("di_test", "itsndb", "neovax"):
        te = datasets["deepimmuno_test" if name == "di_test" else name]
        p = mlp.predict(features(te, E, idx))
        m = compute_all_metrics(te["label_bin"].values.astype(int), p)
        out[name] = {k: float(m[k]) for k in ("auc", "ece", "brier", "nll")}
    return out


def main():
    datasets = load_all_datasets()
    E, idx = build_lookup(datasets)
    runs = {"primary": [], "expanded": []}
    for expanded, key in ((False, "primary"), (True, "expanded")):
        for s in SEEDS:
            print(f"{key} seed {s} ...", flush=True)
            runs[key].append(run(s, datasets, E, idx, expanded))
    summary = {}
    for key, rs in runs.items():
        summary[key] = {
            metric: {
                ds: {
                    "mean": float(np.mean([r[ds][metric] for r in rs])),
                    "std": float(np.std([r[ds][metric] for r in rs])),
                }
                for ds in ("di_test", "itsndb", "neovax")
            }
            for metric in ("auc", "ece", "brier", "nll")
        }
        summary[key]["train_prevalence"] = float(
            np.mean([r["train_prevalence"] for r in rs])
        )
    OUT.write_text(
        json.dumps({"seeds": SEEDS, "summary": summary, "runs": runs}, indent=2)
    )
    print(f"wrote {OUT}")
    for key in ("primary", "expanded"):
        print(
            key,
            "train prev",
            round(summary[key]["train_prevalence"], 4),
            "TESLA ECE",
            round(summary[key]["ece"]["di_test"]["mean"], 3),
            "TESLA AUC",
            round(summary[key]["auc"]["di_test"]["mean"], 3),
        )


if __name__ == "__main__":
    main()
