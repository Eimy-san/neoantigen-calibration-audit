"""Multi-seed experiment runner for ShiftCalib-Neo.

Runs the core experiment pipeline across multiple random seeds to produce
mean +/- std error bars for all key metrics (ECE, AUC, P@K).
"""

import json
import numpy as np
import time
from pathlib import Path
from sklearn.model_selection import train_test_split

from src.data_loader import load_all_datasets
from src.features import (
    extract_esm2_embeddings,
    encode_supertype_onehot,
    precompute_all_embeddings,
)
from src.splits import supertype_holdout_split
from src.baselines import (
    MHCflurryPredictor,
    ESM2MLPPredictor,
    ESM2LRPredictor,
    train_torch_model,
    predict_torch_model,
    _get_device,
)
from src.calibration import (
    TemperatureScaling,
    PerSupertypeTemperatureScaling,
    IsotonicCalibration,
    PriorShiftCorrection,
    TSPriorShift,
    IsotonicPriorShift,
    BlackBoxShiftEstimation,
    IsotonicBBSE,
    OraclePriorShift,
    WeightedIsoBBSE,
    WeightedIsotonicCalibration,
)
from src.metrics import (
    compute_all_metrics,
    uncertainty_weighted_precision_at_k,
    abstention_precision_at_k,
    precision_at_k,
)

import torch

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SEEDS = [42, 123, 456, 789, 1024]


def _build_features(df):
    emb = extract_esm2_embeddings(df["peptide"].tolist())
    st_oh = encode_supertype_onehot(df["supertype"].tolist())
    return np.concatenate([emb, st_oh], axis=1).astype(np.float32)


def _build_peptide_only_features(df):
    emb = extract_esm2_embeddings(df["peptide"].tolist())
    return emb.astype(np.float32)


def _set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def run_single_seed(seed, datasets, mhcflurry):
    """Run full experiment for one seed. Returns dict of key metrics."""
    _set_seed(seed)

    di_train = datasets["deepimmuno_train"]
    di_test = datasets["deepimmuno_test"]
    itsndb = datasets["itsndb"]
    itsndb_clean = datasets["itsndb_clean"]
    itsndb_val = datasets["itsndb_val"]
    neovax = datasets["neovax"]

    train_df, temp_df = train_test_split(
        di_train, test_size=0.30, random_state=seed, stratify=di_train["label_bin"]
    )
    es_val_df, cal_val_df = train_test_split(
        temp_df, test_size=0.50, random_state=seed, stratify=temp_df["label_bin"]
    )
    train_df = train_df.reset_index(drop=True)
    es_val_df = es_val_df.reset_index(drop=True)
    cal_val_df = cal_val_df.reset_index(drop=True)

    X_train = _build_features(train_df)
    X_es_val = _build_features(es_val_df)
    X_cal_val = _build_features(cal_val_df)
    y_train = train_df["label_bin"].values.astype(np.float32)
    y_es_val = es_val_df["label_bin"].values.astype(np.float32)
    y_cal_val = cal_val_df["label_bin"].values.astype(np.float32)
    input_dim = X_train.shape[1]

    test_sets = {
        "di_test": di_test,
        "itsndb": itsndb,
        "itsndb_clean": itsndb_clean,
        "itsndb_val": itsndb_val,
        "neovax": neovax,
    }
    test_data = {}
    for name, df in test_sets.items():
        X = _build_features(df)
        y = df["label_bin"].values.astype(np.int32)
        test_data[name] = (X, y, df)

    # --- Train models ---
    mlp = ESM2MLPPredictor(input_dim, hidden1=256, hidden2=128, dropout=0.3)
    mlp.fit(
        X_train,
        y_train,
        X_es_val,
        y_es_val,
        epochs=80,
        lr=1e-3,
        batch_size=256,
        patience=10,
    )

    lr_model = ESM2LRPredictor(C=1.0)
    lr_model.fit(X_train, y_train)

    models = {"ESM2MLP": mlp, "ESM2LR": lr_model, "MHCflurry": mhcflurry}

    # --- Predictions ---
    cal_val_preds = {}
    test_preds = {name: {} for name in test_sets}
    for mname, model in models.items():
        if mname == "MHCflurry":
            cal_val_preds[mname] = model.predict_df(cal_val_df)
            for name, (_, _, df) in test_data.items():
                test_preds[name][mname] = model.predict_df(df)
        else:
            cal_val_preds[mname] = model.predict(X_cal_val)
            for name, (X, _, _) in test_data.items():
                test_preds[name][mname] = model.predict(X)

    # --- MC-dropout uncertainty (ESM2MLP only) ---
    mc_test = {}
    for name, (X, _, _) in test_data.items():
        mc_mean, mc_std = mlp.predict_mc_dropout(X, n_passes=30)
        mc_test[name] = (mc_mean, mc_std)

    # --- Calibration ---
    cal_val_supertypes = cal_val_df["supertype"].tolist()
    train_prev = float(y_train.mean())

    cal_methods = {mname: {} for mname in models}
    for mname in models:
        ts = TemperatureScaling()
        ts.fit(y_cal_val, cal_val_preds[mname])
        cal_methods[mname]["TS"] = ts

        iso = IsotonicCalibration()
        iso.fit(y_cal_val, cal_val_preds[mname])
        cal_methods[mname]["Isotonic"] = iso

    per_test_cal = {name: {} for name in test_sets}
    for mname in models:
        for tname in test_sets:
            p_test = np.asarray(test_preds[tname][mname])
            test_st = test_data[tname][2]["supertype"].tolist()

            psc = PriorShiftCorrection(train_prev)
            psc.fit(p_test)
            per_test_cal[tname].setdefault(mname, {})["PSC"] = psc

            ts_psc = TSPriorShift(train_prev)
            ts_psc.fit(y_cal_val, cal_val_preds[mname], p_test)
            per_test_cal[tname][mname]["TS+PSC"] = ts_psc

            wiso = WeightedIsotonicCalibration()
            wiso.fit(y_cal_val, cal_val_preds[mname], cal_val_supertypes, test_st)
            per_test_cal[tname][mname]["WeightedIso"] = wiso

            iso_psc = IsotonicPriorShift(train_prev)
            iso_psc.fit(y_cal_val, cal_val_preds[mname], p_test)
            per_test_cal[tname][mname]["IsoPSC"] = iso_psc

            bbse = BlackBoxShiftEstimation(train_prev)
            bbse.fit(y_cal_val, cal_val_preds[mname], p_test)
            per_test_cal[tname][mname]["BBSE"] = bbse

            iso_bbse = IsotonicBBSE(train_prev)
            iso_bbse.fit(y_cal_val, cal_val_preds[mname], p_test)
            per_test_cal[tname][mname]["IsoBBSE"] = iso_bbse

            wiso_bbse = WeightedIsoBBSE(train_prev)
            wiso_bbse.fit(
                y_cal_val, cal_val_preds[mname], cal_val_supertypes, test_st, p_test
            )
            per_test_cal[tname][mname]["WeightedIsoBBSE"] = wiso_bbse

            actual_prev = float(test_data[tname][1].mean())
            oracle = OraclePriorShift(train_prev, actual_prev)
            per_test_cal[tname][mname]["OraclePSC"] = oracle

    # --- Collect metrics ---
    METRIC_KEYS = [
        "ece",
        "auc",
        "auprc",
        "precision@10",
        "brier",
        "nll",
        "cal_slope",
        "cal_intercept",
        "sharpness",
        "f1@0.5",
        "opt_utility",
        "opt_utility_threshold",
    ]
    all_cal_names = [
        "raw",
        "TS",
        "Isotonic",
        "PSC",
        "TS+PSC",
        "WeightedIso",
        "IsoPSC",
        "BBSE",
        "IsoBBSE",
        "WeightedIsoBBSE",
        "OraclePSC",
        "ConstantPrev",
    ]
    metrics_out = {}
    for tname in test_sets:
        X_t, y_t, df_t = test_data[tname]
        test_st = df_t["supertype"].tolist()
        metrics_out[tname] = {}

        for mname in models:
            p_raw = np.asarray(test_preds[tname][mname])
            row = {}

            m_raw = compute_all_metrics(y_t, p_raw)
            row["raw"] = {k: m_raw[k] for k in METRIC_KEYS}

            # Standard calibration
            for cname in ["TS", "Isotonic"]:
                cal = cal_methods[mname][cname]
                p_cal = cal.calibrate(p_raw)
                m = compute_all_metrics(y_t, p_cal)
                row[cname] = {k: m[k] for k in METRIC_KEYS}

            # Per-test calibration
            for cname in [
                "PSC",
                "TS+PSC",
                "WeightedIso",
                "IsoPSC",
                "BBSE",
                "IsoBBSE",
                "WeightedIsoBBSE",
                "OraclePSC",
            ]:
                cal = per_test_cal[tname][mname][cname]
                p_cal = cal.calibrate(p_raw)
                m = compute_all_metrics(y_t, p_cal)
                row[cname] = {k: m[k] for k in METRIC_KEYS}
                if hasattr(cal, "estimated_prev"):
                    row[cname]["estimated_prev"] = float(cal.estimated_prev)

            # Constant-prevalence baseline (predicts IsoBBSE est_prev for all)
            iso_bbse_cal = per_test_cal[tname][mname].get("IsoBBSE")
            est_prev = (
                float(iso_bbse_cal.estimated_prev)
                if iso_bbse_cal and hasattr(iso_bbse_cal, "estimated_prev")
                else train_prev
            )
            p_const = np.full_like(p_raw, est_prev)
            m_const = compute_all_metrics(y_t, p_const)
            row["ConstantPrev"] = {k: m_const[k] for k in METRIC_KEYS}
            row["ConstantPrev"]["estimated_prev"] = est_prev

            metrics_out[tname][mname] = row

    # --- UQ reranking (ESM2MLP with MC-dropout) ---
    uq_rerank = {}
    for tname in test_sets:
        if tname not in mc_test:
            continue
        p_mlp = np.asarray(test_preds[tname]["ESM2MLP"])
        _, mc_std = mc_test[tname]
        _, y_t, _ = test_data[tname]

        uw_pak = uncertainty_weighted_precision_at_k(y_t, p_mlp, mc_std, k=10)
        abstain_20 = abstention_precision_at_k(
            y_t, p_mlp, mc_std, k=10, abstain_frac=0.2
        )
        abstain_40 = abstention_precision_at_k(
            y_t, p_mlp, mc_std, k=10, abstain_frac=0.4
        )

        uq_rerank[tname] = {
            "unc_weighted_p@10": uw_pak,
            "abstain_20pct_p@10": abstain_20,
            "abstain_40pct_p@10": abstain_40,
            "raw_p@10": float(precision_at_k(y_t, p_mlp, 10)),
        }

    return metrics_out, uq_rerank


def run_holdout_seed(seed, datasets, input_dim):
    """Run supertype holdout for one seed."""
    _set_seed(seed)
    di_train = datasets["deepimmuno_train"]
    holdout_out = {}

    for holdout_st in ["A2", "A3", "B7", "B44"]:
        train_ho, val_ho, test_ho = supertype_holdout_split(di_train, [holdout_st])
        if len(test_ho) < 10 or len(train_ho) < 100:
            continue

        es_val_ho, cal_val_ho = train_test_split(
            val_ho, test_size=0.50, random_state=seed, stratify=val_ho["label_bin"]
        )
        es_val_ho = es_val_ho.reset_index(drop=True)
        cal_val_ho = cal_val_ho.reset_index(drop=True)

        X_tr = _build_features(train_ho)
        X_es_va = _build_features(es_val_ho)
        X_cal_va = _build_features(cal_val_ho)
        X_te = _build_features(test_ho)
        y_tr = train_ho["label_bin"].values.astype(np.float32)
        y_es_va = es_val_ho["label_bin"].values.astype(np.float32)
        y_cal_va = cal_val_ho["label_bin"].values.astype(np.float32)
        y_te = test_ho["label_bin"].values.astype(np.int32)
        cal_val_st = cal_val_ho["supertype"].tolist()
        test_st = test_ho["supertype"].tolist()

        mlp = ESM2MLPPredictor(input_dim, hidden1=256, hidden2=128, dropout=0.3)
        mlp.fit(
            X_tr,
            y_tr,
            X_es_va,
            y_es_va,
            epochs=80,
            lr=1e-3,
            batch_size=256,
            patience=10,
        )
        p_ho = mlp.predict(X_te)
        p_cal_va = mlp.predict(X_cal_va)

        # Peptide-only control (no HLA one-hot)
        pep_dim = X_tr.shape[1] - 11
        X_tr_pep = _build_peptide_only_features(train_ho)
        X_es_va_pep = _build_peptide_only_features(es_val_ho)
        X_cal_va_pep = _build_peptide_only_features(cal_val_ho)
        X_te_pep = _build_peptide_only_features(test_ho)

        mlp_pep = ESM2MLPPredictor(pep_dim, hidden1=256, hidden2=128, dropout=0.3)
        mlp_pep.fit(
            X_tr_pep,
            y_tr,
            X_es_va_pep,
            y_es_va,
            epochs=80,
            lr=1e-3,
            batch_size=256,
            patience=10,
        )
        p_ho_pep = mlp_pep.predict(X_te_pep)
        p_cal_va_pep = mlp_pep.predict(X_cal_va_pep)

        train_prev = float(y_tr.mean())
        actual_prev = float(y_te.mean())

        METRIC_KEYS = [
            "ece",
            "auc",
            "auprc",
            "precision@10",
            "brier",
            "nll",
            "cal_slope",
            "cal_intercept",
            "sharpness",
            "f1@0.5",
            "opt_utility",
            "opt_utility_threshold",
        ]
        methods = {"raw": p_ho}
        est_prevs = {}

        ts = TemperatureScaling()
        ts.fit(y_cal_va, p_cal_va)
        methods["TS"] = ts.calibrate(p_ho)

        iso = IsotonicCalibration()
        iso.fit(y_cal_va, p_cal_va)
        methods["Isotonic"] = iso.calibrate(p_ho)

        psc = PriorShiftCorrection(train_prev)
        psc.fit(p_ho)
        methods["PSC"] = psc.calibrate(p_ho)

        iso_psc = IsotonicPriorShift(train_prev)
        iso_psc.fit(y_cal_va, p_cal_va, p_ho)
        methods["IsoPSC"] = iso_psc.calibrate(p_ho)

        bbse = BlackBoxShiftEstimation(train_prev)
        bbse.fit(y_cal_va, p_cal_va, p_ho)
        methods["BBSE"] = bbse.calibrate(p_ho)
        if hasattr(bbse, "estimated_prev"):
            est_prevs["BBSE"] = float(bbse.estimated_prev)

        iso_bbse = IsotonicBBSE(train_prev)
        iso_bbse.fit(y_cal_va, p_cal_va, p_ho)
        methods["IsoBBSE"] = iso_bbse.calibrate(p_ho)
        if hasattr(iso_bbse, "estimated_prev"):
            est_prevs["IsoBBSE"] = float(iso_bbse.estimated_prev)

        oracle = OraclePriorShift(train_prev, actual_prev)
        methods["OraclePSC"] = oracle.calibrate(p_ho)

        est_prev = est_prevs.get("IsoBBSE", train_prev)
        methods["ConstantPrev"] = np.full_like(p_ho, est_prev)
        est_prevs["ConstantPrev"] = est_prev

        row = {}
        for cname, p in methods.items():
            m = compute_all_metrics(y_te, p)
            row[cname] = {k: m[k] for k in METRIC_KEYS}
            if cname in est_prevs:
                row[cname]["estimated_prev"] = est_prevs[cname]
        row["actual_prevalence"] = actual_prev
        row["train_prevalence"] = train_prev

        # Peptide-only control metrics
        m_pep_raw = compute_all_metrics(y_te, p_ho_pep)
        ts_pep = TemperatureScaling()
        ts_pep.fit(y_cal_va, p_cal_va_pep)
        m_pep_ts = compute_all_metrics(y_te, ts_pep.calibrate(p_ho_pep))
        row["peptide_only_raw"] = {k: m_pep_raw[k] for k in METRIC_KEYS}
        row["peptide_only_TS"] = {k: m_pep_ts[k] for k in METRIC_KEYS}

        holdout_out[holdout_st] = row

    return holdout_out


def aggregate_results(all_seed_results):
    """Aggregate metrics across seeds into mean +/- std."""
    cal_names = [
        "raw",
        "TS",
        "Isotonic",
        "PSC",
        "TS+PSC",
        "WeightedIso",
        "IsoPSC",
        "BBSE",
        "IsoBBSE",
        "WeightedIsoBBSE",
        "OraclePSC",
        "ConstantPrev",
    ]
    metric_names = [
        "ece",
        "auc",
        "auprc",
        "precision@10",
        "brier",
        "nll",
        "cal_slope",
        "cal_intercept",
        "sharpness",
        "f1@0.5",
        "opt_utility",
        "opt_utility_threshold",
    ]

    aggregated = {}
    for tname in all_seed_results[0]:
        aggregated[tname] = {}
        for mname in all_seed_results[0][tname]:
            aggregated[tname][mname] = {}
            for cname in cal_names:
                if cname not in all_seed_results[0][tname][mname]:
                    continue
                vals = {}
                for metric in metric_names:
                    arr = []
                    for sr in all_seed_results:
                        if cname in sr.get(tname, {}).get(mname, {}):
                            arr.append(sr[tname][mname][cname][metric])
                    if arr:
                        vals[metric] = {
                            "mean": float(np.mean(arr)),
                            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                            "values": [float(v) for v in arr],
                        }
                if "estimated_prev" in all_seed_results[0][tname][mname].get(cname, {}):
                    arr = []
                    for sr in all_seed_results:
                        d = sr.get(tname, {}).get(mname, {}).get(cname, {})
                        if "estimated_prev" in d:
                            arr.append(d["estimated_prev"])
                    if arr:
                        vals["estimated_prev"] = {
                            "mean": float(np.mean(arr)),
                            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                        }
                aggregated[tname][mname][cname] = vals
    return aggregated


def aggregate_holdout(all_holdout_results):
    cal_names = [
        "raw",
        "TS",
        "Isotonic",
        "PSC",
        "IsoPSC",
        "BBSE",
        "IsoBBSE",
        "OraclePSC",
        "ConstantPrev",
    ]
    metric_names = [
        "auprc",
        "ece",
        "auc",
        "precision@10",
        "brier",
        "nll",
        "cal_slope",
        "cal_intercept",
        "sharpness",
        "f1@0.5",
        "opt_utility",
        "opt_utility_threshold",
    ]

    aggregated = {}
    for st in all_holdout_results[0]:
        aggregated[st] = {}
        for cname in cal_names:
            if cname not in all_holdout_results[0][st]:
                continue
            vals = {}
            for metric in metric_names:
                arr = []
                for sr in all_holdout_results:
                    if st in sr and cname in sr[st]:
                        arr.append(sr[st][cname][metric])
                if arr:
                    vals[metric] = {
                        "mean": float(np.mean(arr)),
                        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                    }
            if "estimated_prev" in all_holdout_results[0][st].get(cname, {}):
                arr = []
                for sr in all_holdout_results:
                    d = sr.get(st, {}).get(cname, {})
                    if "estimated_prev" in d:
                        arr.append(d["estimated_prev"])
                if arr:
                    vals["estimated_prev"] = {
                        "mean": float(np.mean(arr)),
                        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                    }
            aggregated[st][cname] = vals
        aggregated[st]["actual_prevalence"] = all_holdout_results[0][st].get(
            "actual_prevalence", 0
        )
        aggregated[st]["train_prevalence"] = all_holdout_results[0][st].get(
            "train_prevalence", 0
        )

        # Peptide-only control metrics
        for pep_key in ["peptide_only_raw", "peptide_only_TS"]:
            vals = {}
            for metric in metric_names:
                arr = []
                for sr in all_holdout_results:
                    if st in sr and pep_key in sr[st] and metric in sr[st][pep_key]:
                        arr.append(sr[st][pep_key][metric])
                if arr:
                    vals[metric] = {
                        "mean": float(np.mean(arr)),
                        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                    }
            if vals:
                aggregated[st][pep_key] = vals

    return aggregated


def aggregate_uq_rerank(all_uq_results):
    """Aggregate UQ reranking metrics across seeds."""
    metric_keys_simple = ["raw_p@10"]
    aggregated = {}
    for tname in all_uq_results[0]:
        aggregated[tname] = {}

        for key in metric_keys_simple:
            arr = []
            for sr in all_uq_results:
                if tname in sr and key in sr[tname]:
                    arr.append(sr[tname][key])
            if arr:
                aggregated[tname][key] = {
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                }

        for alpha_key in ["alpha_0.0", "alpha_0.5", "alpha_1.0", "alpha_2.0"]:
            arr = []
            for sr in all_uq_results:
                if tname in sr and "unc_weighted_p@10" in sr[tname]:
                    arr.append(sr[tname]["unc_weighted_p@10"][alpha_key])
            if arr:
                aggregated[tname][f"unc_weighted_{alpha_key}"] = {
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                }

        for abst_key in ["abstain_20pct_p@10", "abstain_40pct_p@10"]:
            arr = []
            for sr in all_uq_results:
                if tname in sr and abst_key in sr[tname]:
                    arr.append(sr[tname][abst_key]["precision@k"])
            if arr:
                aggregated[tname][abst_key] = {
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                }

    return aggregated


def run_multiseed():
    print("=" * 70)
    print("ShiftCalib-Neo: Multi-Seed Experiments")
    print(f"Seeds: {SEEDS}")
    print("=" * 70)

    t0 = time.time()
    print("\n[1] Loading datasets...")
    datasets = load_all_datasets()

    print("\n[2] Precomputing ESM-2 embeddings...")
    precompute_all_embeddings(datasets)

    print("\n[3] Loading MHCflurry (shared across seeds)...")
    mhcflurry = MHCflurryPredictor()

    di_train = datasets["deepimmuno_train"]
    _, val_tmp = train_test_split(
        di_train, test_size=0.15, random_state=42, stratify=di_train["label_bin"]
    )
    input_dim = _build_features(val_tmp).shape[1]

    all_main = []
    all_holdout = []
    all_uq = []

    for i, seed in enumerate(SEEDS):
        print(f"\n--- Seed {seed} ({i + 1}/{len(SEEDS)}) ---")
        t_s = time.time()

        print("  Running main experiments...")
        main_res, uq_res = run_single_seed(seed, datasets, mhcflurry)
        all_main.append(main_res)
        all_uq.append(uq_res)

        print("  Running holdout experiments...")
        holdout_res = run_holdout_seed(seed, datasets, input_dim)
        all_holdout.append(holdout_res)

        print(f"  Seed {seed} done in {time.time() - t_s:.1f}s")

    print("\n[4] Aggregating results...")
    agg_main = aggregate_results(all_main)
    agg_holdout = aggregate_holdout(all_holdout)
    agg_uq = aggregate_uq_rerank(all_uq)

    output = {
        "seeds": SEEDS,
        "n_seeds": len(SEEDS),
        "main_results": agg_main,
        "holdout_results": agg_holdout,
        "uq_rerank_results": agg_uq,
        "config": {
            "esm2_model": "esm2_t12_35M_UR50D",
            "embed_dim": 480,
            "feature_dim": input_dim,
            "device": _get_device(),
            "seeds": SEEDS,
        },
        "elapsed_seconds": time.time() - t0,
    }

    out_path = RESULTS_DIR / "multiseed_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {out_path}")
    print(f"Total time: {time.time() - t0:.1f}s")
    return output


if __name__ == "__main__":
    run_multiseed()
