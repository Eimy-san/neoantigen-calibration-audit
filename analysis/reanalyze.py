"""Re-analysis for the Scientific Reports revision.

Recomputes, from the original cohorts and cached ESM-2 embeddings:

* five-seed metrics for raw / TS / isotonic / BBSE / IsoBBSE / constant control,
* peptide-level and patient-cluster bootstrap intervals,
* ECE sensitivity to the number of bins,
* Murphy decomposition of the Brier score,
* BBSE confusion-matrix diagnostics and clipping behaviour,
* the held-out DeepImmuno Train (in-distribution) calibration reference,
* the held-out-supertype one-hot ablation (zero the unseen column at test).

Writes revision/results/reanalysis.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.baselines import ESM2LRPredictor, ESM2MLPPredictor, MHCflurryPredictor
from src.bootstrap import bootstrap_ci, cluster_bootstrap_ci
from src.calibration import (
    BlackBoxShiftEstimation,
    IsotonicBBSE,
    IsotonicCalibration,
    OraclePriorShift,
    PriorShiftCorrection,
    TemperatureScaling,
    WeightedIsoBBSE,
)
from src.data_loader import load_all_datasets
from src.features import (
    SUPERTYPE_LIST,
    _sanitize_peptide,
    encode_supertype_onehot,
    extract_esm2_embeddings,
)
from src.metrics import compute_all_metrics, expected_calibration_error, expected_utility
from src.multiseed import _set_seed
from src.splits import supertype_holdout_split

OUT = Path(__file__).parent.parent / "results" / "reanalysis.json"
SEEDS = [42, 123, 456, 789, 1024]
TESTS = ["di_test", "itsndb", "itsndb_clean", "itsndb_val", "neovax"]
DATASET_KEY = {
    "di_test": "deepimmuno_test",
    "itsndb": "itsndb",
    "itsndb_clean": "itsndb_clean",
    "itsndb_val": "itsndb_val",
    "neovax": "neovax",
}
MODELS = ["ESM2MLP", "ESM2LR", "MHCflurry"]
METHODS = ["raw", "TS", "Isotonic", "PSC", "BBSE", "IsoBBSE", "WeightedIsoBBSE", "ConstantPrev", "OraclePSC"]
KEY_METRICS = ["ece", "auc", "auprc", "brier", "nll", "sharpness", "cal_slope", "cal_intercept"]


# ---------------------------------------------------------------- features
def build_lookup(datasets):
    cache = Path("data/cache/all_peptides.npz")
    if cache.exists():
        data = np.load(cache, allow_pickle=True)
        peps = [_sanitize_peptide(p) for p in data["peptides"].tolist()]
        E = data["embeddings"]
        return E, {p: i for i, p in enumerate(peps)}
    allp = sorted({p for df in datasets.values() for p in df["peptide"]})
    E = extract_esm2_embeddings(allp)
    return E, {p: i for i, p in enumerate(allp)}


def _emb_rows(df, E, idx):
    return E[[idx[_sanitize_peptide(p)] for p in df["peptide"]]]


def features(df, E, idx):
    emb = _emb_rows(df, E, idx)
    oh = encode_supertype_onehot(df["supertype"].tolist())
    return np.concatenate([emb, oh], axis=1).astype(np.float32)


def peptide_features(df, E, idx):
    return _emb_rows(df, E, idx).astype(np.float32)


# ---------------------------------------------------------------- statistics
def murphy(y, p, n_bins=10):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    rel = res = 0.0
    n = len(y)
    base = y.mean()
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if m.sum() == 0:
            continue
        conf = p[m].mean()
        freq = y[m].mean()
        w = m.sum() / n
        rel += w * (conf - freq) ** 2
        res += w * (freq - base) ** 2
    unc = base * (1 - base)
    brier = np.mean((p - y) ** 2)
    return {
        "brier": float(brier),
        "reliability": float(rel),
        "resolution": float(res),
        "uncertainty": float(unc),
        "identity_check": float(rel - res + unc),
    }


def ece_curve(y, p):
    return {
        str(b): float(expected_calibration_error(y, p, n_bins=b))
        for b in (5, 10, 15, 20)
    }


def bin_stats(y, p, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    counts = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        counts.append(int(m.sum()))
    counts = np.array(counts)
    return {
        "n_bins": n_bins,
        "nonempty_bins": int((counts > 0).sum()),
        "largest_bin_fraction": float(counts.max() / max(len(p), 1)),
    }


def cal_threshold_utility(y_cal, p_cal, y_test, p_test):
    best_t, best_u = 0.5, -np.inf
    for t in np.linspace(0.01, 0.99, 100):
        u = expected_utility(y_cal, p_cal, threshold=float(t))
        if u > best_u:
            best_u, best_t = u, float(t)
    return {
        "threshold": best_t,
        "test_utility": float(expected_utility(y_test, p_test, threshold=best_t)),
        "oracle_utility": float(compute_all_metrics(y_test, p_test)["opt_utility"]),
    }


def bbse_diagnostics(y_cal, p_cal, p_test, threshold=0.5):
    y_cal = np.asarray(y_cal).astype(int)
    yhat_cal = (np.asarray(p_cal) >= threshold).astype(int)
    yhat_test = (np.asarray(p_test) >= threshold).astype(int)
    C = np.array(
        [[np.mean(yhat_cal[y_cal == i] == j) for j in range(2)] for i in range(2)]
    )
    mu = np.array([np.mean(yhat_test == 0), np.mean(yhat_test == 1)])
    A = C.T + 1e-6 * np.eye(2)
    try:
        w = np.linalg.solve(A, mu)
    except np.linalg.LinAlgError:
        w = np.array([np.nan, np.nan])
    raw_w = w.copy()
    w = np.clip(w, 0, None)
    total = w.sum()
    w_norm = w / total if total > 0 else w
    return {
        "C": C.tolist(),
        "mu_test": mu.tolist(),
        "w_raw": raw_w.tolist(),
        "w_normalized": w_norm.tolist(),
        "cond": float(np.linalg.cond(A)),
        "min_abs_eigenvalue": float(np.abs(np.linalg.eigvals(A)).min()),
        "negative_clipped": bool((raw_w < 0).any()),
        "estimated_prev_before_floor": float(w_norm[1]) if len(w_norm) > 1 else None,
    }


# ---------------------------------------------------------------- main run
def run_seed(seed, datasets, E, idx, mhcflurry):
    _set_seed(seed)
    di_train = datasets["deepimmuno_train"]
    train_df, temp = train_test_split(
        di_train, test_size=0.30, random_state=seed, stratify=di_train["label_bin"]
    )
    es_df, cal_df = train_test_split(
        temp, test_size=0.50, random_state=seed, stratify=temp["label_bin"]
    )
    train_df, es_df, cal_df = (
        d.reset_index(drop=True) for d in (train_df, es_df, cal_df)
    )

    X_tr, X_es, X_cal = (
        features(train_df, E, idx),
        features(es_df, E, idx),
        features(cal_df, E, idx),
    )
    y_tr = train_df["label_bin"].values.astype(np.float32)
    y_es = es_df["label_bin"].values.astype(np.float32)
    y_cal = cal_df["label_bin"].values.astype(np.float32)

    mlp = ESM2MLPPredictor(X_tr.shape[1])
    mlp.fit(X_tr, y_tr, X_es, y_es, epochs=80, lr=1e-3, batch_size=256, patience=10)
    lr = ESM2LRPredictor()
    lr.fit(X_tr, y_tr)
    models = {"ESM2MLP": mlp, "ESM2LR": lr, "MHCflurry": mhcflurry}

    cal_pred = {}
    test_pred = {t: {} for t in TESTS}
    test_meta = {}
    for t in TESTS:
        df = datasets[DATASET_KEY[t]]
        test_meta[t] = df
    for name, model in models.items():
        if name == "MHCflurry":
            cal_pred[name] = model.predict_df(cal_df)
            for t in TESTS:
                test_pred[t][name] = model.predict_df(test_meta[t])
        else:
            cal_pred[name] = model.predict(X_cal)
            for t in TESTS:
                test_pred[t][name] = model.predict(features(test_meta[t], E, idx))

    train_prev = float(y_tr.mean())
    source_prev = float(y_cal.mean())
    out = {"seed": seed, "train_prev": train_prev, "source_prev": source_prev,
           "cells": {}, "indist": {}}

    # in-distribution raw reference on held-out DeepImmuno Train
    for name in MODELS:
        out["indist"][name] = {
            "cal_split_raw": compute_all_metrics(
                y_cal.astype(int), np.asarray(cal_pred[name])
            ),
        }

    for t in TESTS:
        y_t = test_meta[t]["label_bin"].values.astype(int)
        pcol = "patient" if "patient" in test_meta[t].columns else (
            "Patient" if "Patient" in test_meta[t].columns else None)
        clusters = None if pcol is None else test_meta[t][pcol].values
        for name in MODELS:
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

            cal_st = test_meta[t]["supertype"].tolist()
            test_st = test_meta[t]["supertype"].tolist()
            wiso_bbse = WeightedIsoBBSE(source_prev)
            wiso_bbse.fit(y_cal, np.asarray(cal_pred[name]),
                          cal_df["supertype"].tolist(), test_st, p_raw)
            preds = {
                "raw": p_raw,
                "TS": ts.calibrate(p_raw),
                "Isotonic": iso.calibrate(p_raw),
                "PSC": psc.calibrate(p_raw),
                "BBSE": bbse.calibrate(p_raw),
                "IsoBBSE": iso_bbse.calibrate(p_raw),
                "WeightedIsoBBSE": wiso_bbse.calibrate(p_raw),
                "ConstantPrev": np.full_like(p_raw, iso_bbse.estimated_prev),
                "OraclePSC": oracle.calibrate(p_raw),
            }
            cell = {
                "n": int(len(y_t)),
                "npos": int(y_t.sum()),
                "nneg": int((1 - y_t).sum()),
                "prevalence": float(y_t.mean()),
                "estimated_prev": {
                    "PSC": float(psc.estimated_prev),
                    "BBSE": float(bbse.estimated_prev),
                    "IsoBBSE": float(iso_bbse.estimated_prev),
                },
                "methods": {},
                "ece_curve": {},
                "bbse_diag": {},
            }
            for mname, p in preds.items():
                mm = compute_all_metrics(y_t, p)
                cell["methods"][mname] = {k: float(mm[k]) for k in KEY_METRICS}
                if mname in ("raw", "TS", "IsoBBSE"):
                    cell["ece_curve"][mname] = ece_curve(y_t, p)
            cell["utility"] = cal_threshold_utility(
                y_cal, np.asarray(cal_pred[name]), y_t, p_raw)
            cell["murphy_raw"] = murphy(y_t, p_raw)
            cell["bin_stats_raw"] = bin_stats(y_t, p_raw)
            cell["bbse_diag"]["BBSE"] = bbse_diagnostics(
                y_cal, np.asarray(cal_pred[name]), p_raw
            )
            p_iso_test = iso.calibrate(p_raw)
            p_iso_cal = iso.calibrate(np.asarray(cal_pred[name]))
            cell["bbse_diag"]["IsoBBSE"] = bbse_diagnostics(
                y_cal, p_iso_cal, p_iso_test
            )

            if seed == 42:
                cell["bootstrap"] = {}
                for mname in ("raw", "TS", "IsoBBSE"):
                    b = bootstrap_ci(y_t, preds[mname], n_bootstrap=1000, seed=seed)
                    cell["bootstrap"][mname] = b
                    if clusters is not None and len(np.unique(clusters)) > 1:
                        cb = cluster_bootstrap_ci(
                            y_t, preds[mname], clusters, n_bootstrap=1000, seed=seed
                        )
                        cell["bootstrap"][mname]["cluster"] = cb
                cell["predictions_seed42"] = {k: v.tolist() for k, v in preds.items()}
                cell["y_seed42"] = y_t.tolist()
            out["cells"][f"{t}|{name}"] = cell
    return out


# ---------------------------------------------------------------- holdout
def run_holdout_seed(seed, datasets, E, idx):
    _set_seed(seed)
    di_train = datasets["deepimmuno_train"]
    results = {}
    for st in ["A2", "A3", "B7", "B44"]:
        tr, va, te = supertype_holdout_split(di_train, [st])
        if len(te) < 10 or len(tr) < 100:
            continue
        test_peptides = set(te["peptide"])
        n_overlap_train = int(tr["peptide"].isin(test_peptides).sum())
        n_overlap_val = int(va["peptide"].isin(test_peptides).sum())
        tr = tr[~tr["peptide"].isin(test_peptides)].reset_index(drop=True)
        va = va[~va["peptide"].isin(test_peptides)].reset_index(drop=True)
        es, cal = train_test_split(
            va, test_size=0.50, random_state=seed, stratify=va["label_bin"]
        )
        es, cal = es.reset_index(drop=True), cal.reset_index(drop=True)

        X_tr, X_es, X_cal = (
            features(tr, E, idx),
            features(es, E, idx),
            features(cal, E, idx),
        )
        X_te = features(te, E, idx)
        y_tr = tr["label_bin"].values.astype(np.float32)
        y_esv = es["label_bin"].values.astype(np.float32)
        y_cal = cal["label_bin"].values.astype(np.float32)
        y_te = te["label_bin"].values.astype(int)

        mlp = ESM2MLPPredictor(X_tr.shape[1])
        mlp.fit(
            X_tr, y_tr, X_es, y_esv, epochs=80, lr=1e-3, batch_size=256, patience=10
        )
        p_full = mlp.predict(X_te)
        p_cal = mlp.predict(X_cal)

        # ablation: zero the never-trained held-out one-hot column at test time
        j = SUPERTYPE_LIST.index(st)
        X_te_zero = X_te.copy()
        X_te_zero[:, 480 + j] = 0.0
        X_cal_zero = X_cal.copy()
        X_cal_zero[:, 480 + j] = 0.0
        p_zero = mlp.predict(X_te_zero)
        p_cal_zero = mlp.predict(X_cal_zero)

        # peptide-only control
        Xp_tr, Xp_es, Xp_cal, Xp_te = (
            peptide_features(d, E, idx) for d in (tr, es, cal, te)
        )
        mlp_p = ESM2MLPPredictor(Xp_tr.shape[1])
        mlp_p.fit(
            Xp_tr, y_tr, Xp_es, y_esv, epochs=80, lr=1e-3, batch_size=256, patience=10
        )
        p_pep = mlp_p.predict(Xp_te)

        train_prev = float(y_tr.mean())
        source_prev = float(y_cal.mean())
        actual = float(y_te.mean())
        row = {
            "n_overlap_train_peptides": n_overlap_train,
            "n_overlap_val_peptides": n_overlap_val,
            "n_test": int(len(te)),
            "n_pos": int(y_te.sum()),
            "n_train": int(len(tr)),
            "n_cal": int(len(cal)),
            "train_prevalence": train_prev,
            "actual_prevalence": actual,
            "heldout_in_train": bool((tr["supertype"] == st).any()),
            "heldout_in_cal": bool((cal["supertype"] == st).any()),
        }
        for variant, p, p_c in (
            ("full", p_full, p_cal),
            ("zeroed", p_zero, p_cal_zero),
            ("peptide_only", p_pep, mlp_p.predict(Xp_cal)),
        ):
            ts = TemperatureScaling().fit(y_cal, np.asarray(p_c))
            iso = IsotonicCalibration().fit(y_cal, np.asarray(p_c))
            psc = PriorShiftCorrection(source_prev)
            psc.fit(p)
            bbse = BlackBoxShiftEstimation(source_prev)
            bbse.fit(y_cal, np.asarray(p_c), p)
            iso_bbse = IsotonicBBSE(source_prev)
            iso_bbse.fit(y_cal, np.asarray(p_c), p)
            methods = {
                "raw": p,
                "TS": ts.calibrate(p),
                "Isotonic": iso.calibrate(p),
                "IsoBBSE": iso_bbse.calibrate(p),
                "ConstantEst": np.full_like(p, iso_bbse.estimated_prev),
                "ConstantOracle": np.full_like(p, actual),
            }
            row[variant] = {
                "estimated_prev_psc": float(psc.estimated_prev),
                "estimated_prev_bbse": float(bbse.estimated_prev),
                "estimated_prev_iso_bbse": float(iso_bbse.estimated_prev),
                "methods": {
                    m: {
                        k: float(v)
                        for k, v in compute_all_metrics(y_te, pp).items()
                        if k in KEY_METRICS
                    }
                    for m, pp in methods.items()
                },
            }
            if seed == 42:
                row[variant]["bootstrap_raw"] = bootstrap_ci(
                    y_te, p, n_bootstrap=1000, seed=seed
                )
        results[st] = row
    return {"seed": seed, "holdout": results}


def aggregate(seed_runs):
    """mean +/- std across seeds for every scalar metric."""
    agg = {}
    names = sorted({name for r in seed_runs for name in r["cells"]})
    for name in names:
        rows = [r["cells"][name] for r in seed_runs]
        entry = {"n": rows[0]["n"], "npos": rows[0]["npos"], "nneg": rows[0]["nneg"]}
        for m in METHODS:
            entry[m] = {}
            for key in KEY_METRICS:
                vals = [row["methods"][m][key] for row in rows]
                entry[m][key] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }
        # need constant_est_prev mean
        entry["est_prev"] = {
            k: float(np.mean([row["estimated_prev"][k] for row in rows]))
            for k in ("PSC", "BBSE", "IsoBBSE")
        }
        agg[name] = entry
    # indist
    indist = {}
    for name in MODELS:
        vals = [r["indist"][name]["cal_split_raw"] for r in seed_runs]
        indist[name] = {
            k: {
                "mean": float(np.mean([v[k] for v in vals])),
                "std": float(np.std([v[k] for v in vals])),
            }
            for k in ("ece", "auc", "brier", "nll")
        }
    return {"cells": agg, "indist": indist}


def aggregate_holdout(runs):
    out = {}
    for st in ["A2", "A3", "B7", "B44"]:
        rows = [r["holdout"][st] for r in runs if st in r["holdout"]]
        entry = {
            k: rows[0][k]
            for k in (
                "n_test",
                "n_pos",
                "n_train",
                "n_cal",
                "train_prevalence",
                "actual_prevalence",
                "heldout_in_train",
                "heldout_in_cal",
                "n_overlap_train_peptides",
                "n_overlap_val_peptides",
            )
        }
        for variant in ("full", "zeroed", "peptide_only"):
            entry[variant] = {}
            for m in (
                "raw",
                "TS",
                "Isotonic",
                "IsoBBSE",
                "ConstantEst",
                "ConstantOracle",
            ):
                entry[variant][m] = {}
                for key in ("ece", "auc", "brier", "nll", "sharpness"):
                    vals = [row[variant]["methods"][m][key] for row in rows]
                    entry[variant][m][key] = {
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals)),
                    }
            for k in (
                "estimated_prev_psc",
                "estimated_prev_bbse",
                "estimated_prev_iso_bbse",
            ):
                entry[variant][k] = float(np.mean([row[variant][k] for row in rows]))
        out[st] = entry
    return out


def main():
    datasets = load_all_datasets()
    checkpoint = Path(__file__).parent.parent / "results" / "_seedruns.pkl"
    if checkpoint.exists():
        import pickle

        print("loading checkpoint ...", flush=True)
        seed_runs, hold_runs = pickle.loads(checkpoint.read_bytes())
    else:
        print("building embedding lookup ...", flush=True)
        E, idx = build_lookup(datasets)
        mhc = MHCflurryPredictor()
        seed_runs, hold_runs = [], []
        for s in SEEDS:
            print(f"seed {s}: main ...", flush=True)
            seed_runs.append(run_seed(s, datasets, E, idx, mhc))
            print(f"seed {s}: holdout ...", flush=True)
            hold_runs.append(run_holdout_seed(s, datasets, E, idx))
        import pickle

        checkpoint.write_bytes(pickle.dumps((seed_runs, hold_runs)))

    result = {
        "seeds": SEEDS,
        "aggregate": aggregate(seed_runs),
        "holdout": aggregate_holdout(hold_runs),
        "seed42": {
            "cells": seed_runs[0]["cells"],
            "indist": seed_runs[0]["indist"],
        },
        "holdout_seed42": hold_runs[0]["holdout"],
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
