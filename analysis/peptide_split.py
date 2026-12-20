"""Peptide-grouped split sensitivity analysis (Reviewer 1, point 4).

The original 70/15/15 split is stratified at the record level, but DeepImmuno
Train contains 8,971 records covering 8,383 unique peptides, so 375 peptides
contribute more than one record. Splitting records can place the same peptide
in training and calibration. Here every unique peptide is assigned wholly to
one split (stratified by its majority label), and all headline models are
re-evaluated under the same five seeds.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.baselines import ESM2LRPredictor, ESM2MLPPredictor, MHCflurryPredictor
from src.bootstrap import bootstrap_ci
from src.calibration import (
    BlackBoxShiftEstimation,
    IsotonicBBSE,
    IsotonicCalibration,
    OraclePriorShift,
    PriorShiftCorrection,
    TemperatureScaling,
)
from src.data_loader import load_all_datasets
from src.metrics import compute_all_metrics
from src.multiseed import _set_seed

try:
    from revision.analysis.reanalyze import (
        DATASET_KEY, KEY_METRICS, SEEDS, TESTS, build_lookup, features,
    )
except ImportError:  # reproducibility package layout
    from analysis.reanalyze import (
        DATASET_KEY, KEY_METRICS, SEEDS, TESTS, build_lookup, features,
    )

OUT = Path(__file__).parent.parent / "results" / "peptide_split.json"


def peptide_group_split(df, seed):
    """Assign every unique peptide wholly to train / early-stop / calibration."""
    grp = df.groupby("peptide")["label_bin"].mean().reset_index()
    grp["label"] = (grp["label_bin"] >= 0.5).astype(int)
    idx = np.arange(len(grp))
    tr_idx, temp_idx = train_test_split(
        idx, test_size=0.30, random_state=seed, stratify=grp["label"]
    )
    es_idx, cal_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=seed,
        stratify=grp["label"].iloc[temp_idx],
    )
    sets = {}
    for name, ii in (("train", tr_idx), ("es", es_idx), ("cal", cal_idx)):
        peps = set(grp["peptide"].iloc[ii])
        sets[name] = df[df["peptide"].isin(peps)].reset_index(drop=True)
    return sets["train"], sets["es"], sets["cal"], grp


def run_seed(seed, datasets, E, idx, mhc):
    _set_seed(seed)
    tr, es, cal, grp = peptide_group_split(datasets["deepimmuno_train"], seed)
    X_tr, X_es, X_cal = (
        features(tr, E, idx),
        features(es, E, idx),
        features(cal, E, idx),
    )
    y_tr = tr["label_bin"].values.astype(np.float32)
    y_es = es["label_bin"].values.astype(np.float32)
    y_cal = cal["label_bin"].values.astype(np.float32)

    mlp = ESM2MLPPredictor(X_tr.shape[1])
    mlp.fit(X_tr, y_tr, X_es, y_es, epochs=80, lr=1e-3, batch_size=256, patience=10)
    lr = ESM2LRPredictor()
    lr.fit(X_tr, y_tr)
    models = {"ESM2MLP": mlp, "ESM2LR": lr, "MHCflurry": mhc}

    cal_pred, test_pred, test_meta = {}, {t: {} for t in TESTS}, {}
    for t in TESTS:
        test_meta[t] = datasets[DATASET_KEY[t]]
    for name, model in models.items():
        cal_pred[name] = (
            model.predict_df(cal) if name == "MHCflurry" else model.predict(X_cal)
        )
        for t in TESTS:
            test_pred[t][name] = (
                model.predict_df(test_meta[t])
                if name == "MHCflurry"
                else model.predict(features(test_meta[t], E, idx))
            )

    train_prev = float(y_tr.mean())
    source_prev = float(y_cal.mean())
    cells = {}
    for t in TESTS:
        y_t = test_meta[t]["label_bin"].values.astype(int)
        for name in models:
            p_raw = np.asarray(test_pred[t][name], float)
            ts = TemperatureScaling().fit(y_cal, np.asarray(cal_pred[name]))
            iso = IsotonicCalibration().fit(y_cal, np.asarray(cal_pred[name]))
            psc = PriorShiftCorrection(source_prev)
            psc.fit(p_raw)
            bbse = BlackBoxShiftEstimation(source_prev)
            bbse.fit(y_cal, np.asarray(cal_pred[name]), p_raw)
            iso_bbse = IsotonicBBSE(source_prev)
            iso_bbse.fit(y_cal, np.asarray(cal_pred[name]), p_raw)
            oracle = OraclePriorShift(source_prev, float(y_t.mean()))
            preds = {
                "raw": p_raw,
                "TS": ts.calibrate(p_raw),
                "Isotonic": iso.calibrate(p_raw),
                "BBSE": bbse.calibrate(p_raw),
                "IsoBBSE": iso_bbse.calibrate(p_raw),
                "ConstantPrev": np.full_like(p_raw, iso_bbse.estimated_prev),
                "OraclePSC": oracle.calibrate(p_raw),
            }
            cell = {
                "n": int(len(y_t)),
                "npos": int(y_t.sum()),
                "nneg": int((1 - y_t).sum()),
                "estimated_prev_iso_bbse": float(iso_bbse.estimated_prev),
                "methods": {},
            }
            for m, p in preds.items():
                mm = compute_all_metrics(y_t, p)
                cell["methods"][m] = {k: float(mm[k]) for k in KEY_METRICS}
            if seed == 42:
                cell["bootstrap_raw"] = bootstrap_ci(
                    y_t, p_raw, n_bootstrap=1000, seed=seed
                )
            cells[f"{t}|{name}"] = cell

    # leaked-peptide counts for this seed
    leak = {
        "train_cal_shared_peptides": int(len(set(tr["peptide"]) & set(cal["peptide"]))),
        "train_es_shared_peptides": int(len(set(tr["peptide"]) & set(es["peptide"]))),
        "n_train": int(len(tr)),
        "n_es": int(len(es)),
        "n_cal": int(len(cal)),
        "unique_peptides": int(grp.shape[0]),
    }
    return {"seed": seed, "leak": leak, "cells": cells}


def aggregate(runs):
    names = sorted({k for r in runs for k in r["cells"]})
    out = {}
    for name in names:
        rows = [r["cells"][name] for r in runs]
        entry = {"n": rows[0]["n"], "npos": rows[0]["npos"], "nneg": rows[0]["nneg"]}
        for m in (
            "raw",
            "TS",
            "Isotonic",
            "BBSE",
            "IsoBBSE",
            "ConstantPrev",
            "OraclePSC",
        ):
            entry[m] = {
                k: {
                    "mean": float(np.mean([row["methods"][m][k] for row in rows])),
                    "std": float(np.std([row["methods"][m][k] for row in rows])),
                }
                for k in KEY_METRICS
            }
        entry["estimated_prev_iso_bbse"] = float(
            np.mean([row["estimated_prev_iso_bbse"] for row in rows])
        )
        out[name] = entry
    return out


def main():
    datasets = load_all_datasets()
    E, idx = build_lookup(datasets)
    mhc = MHCflurryPredictor()
    runs = []
    for s in SEEDS:
        print(f"peptide-split seed {s} ...", flush=True)
        runs.append(run_seed(s, datasets, E, idx, mhc))
    result = {
        "seeds": SEEDS,
        "leak": runs[0]["leak"],
        "aggregate": aggregate(runs),
        "seed42": runs[0]["cells"],
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(f"wrote {OUT}")
    print("seed-42 leak:", runs[0]["leak"])


if __name__ == "__main__":
    main()
