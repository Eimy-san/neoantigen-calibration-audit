"""Experiment runner for ShiftCalib-Neo.

Orchestrates: data loading -> feature extraction -> splits -> baselines ->
calibration -> metrics -> save results.
"""

import json
import numpy as np
import pandas as pd
import time
from pathlib import Path

from src.data_loader import load_all_datasets, dataset_summary
from src.features import (
    extract_esm2_embeddings,
    encode_supertype_onehot,
    encode_peptide_onehot,
    build_feature_matrix,
    precompute_all_embeddings,
)
from src.splits import (
    random_split,
    supertype_holdout_split,
    cross_source_split,
    summarize_split,
)
from src.baselines import (
    MHCflurryPredictor,
    DeepImmunoCNN,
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
    ConformalPredictor,
    evaluate_with_abstention,
)
from src.metrics import (
    compute_all_metrics,
    reliability_diagram_data,
    uncertainty_weighted_precision_at_k,
    abstention_precision_at_k,
)
from src.bootstrap import bootstrap_ci, cluster_bootstrap_ci, leave_one_patient_out

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def _build_esm2_features(df):
    """Build ESM-2 + supertype one-hot feature matrix."""
    emb = extract_esm2_embeddings(df["peptide"].tolist())
    st_oh = encode_supertype_onehot(df["supertype"].tolist())
    return np.concatenate([emb, st_oh], axis=1).astype(np.float32)


def _build_peptide_only_features(df):
    """Build ESM-2-only feature matrix (no HLA supertype one-hot).

    Used as a control in supertype holdout experiments to test whether
    the one-hot encoding for unseen supertypes helps or hurts.
    """
    emb = extract_esm2_embeddings(df["peptide"].tolist())
    return emb.astype(np.float32)


def _build_cnn_inputs(df, max_len=11):
    """Build one-hot peptide + HLA inputs for CNN."""
    pep_oh = encode_peptide_onehot(df["peptide"].tolist(), max_len=max_len)
    hla_oh = encode_supertype_onehot(df["supertype"].tolist())
    return pep_oh.astype(np.float32), hla_oh.astype(np.float32)


def _run_mhcflurry(df, predictor):
    """Run MHCflurry and return probabilities."""
    return predictor.predict_df(df)


def run_main_experiments():
    """Run all main experiments (H1-H4)."""
    print("=" * 70)
    print("ShiftCalib-Neo: Main Experiments")
    print("=" * 70)

    t0 = time.time()
    print("\n[1] Loading datasets...")
    datasets = load_all_datasets()
    dataset_summary(datasets)

    print("\n[2] Precomputing ESM-2 embeddings...")
    precompute_all_embeddings(datasets)

    print("\n[3] Setting up data splits...")
    di_train = datasets["deepimmuno_train"]
    di_test = datasets["deepimmuno_test"]
    itsndb = datasets["itsndb"]
    itsndb_clean = datasets["itsndb_clean"]
    itsndb_val = datasets["itsndb_val"]
    neovax = datasets["neovax"]

    # 3-way split: train (70%) / es_val (15%) / cal_val (15%)
    from sklearn.model_selection import train_test_split

    train_df, temp_df = train_test_split(
        di_train, test_size=0.30, random_state=42, stratify=di_train["label_bin"]
    )
    es_val_df, cal_val_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_df["label_bin"]
    )
    train_df = train_df.reset_index(drop=True)
    es_val_df = es_val_df.reset_index(drop=True)
    cal_val_df = cal_val_df.reset_index(drop=True)

    test_sets = {
        "di_test": ("DeepImmuno test (in-distribution)", di_test),
        "itsndb": ("ITSNdb (cross-source, full)", itsndb),
        "itsndb_clean": ("ITSNdb-clean (cross-source, no DI overlap)", itsndb_clean),
        "itsndb_val": ("ITSNdb-val (cross-source)", itsndb_val),
        "neovax": ("NeoVax (cross-cohort)", neovax),
    }

    print(
        f"  Train: {len(train_df)}, ES-val: {len(es_val_df)}, Cal-val: {len(cal_val_df)}"
    )
    for name, (desc, df) in test_sets.items():
        print(f"  Test [{name}]: {len(df)} - {desc}")

    # --- Build features ---
    print("\n[4] Building feature matrices...")
    X_train = _build_esm2_features(train_df)
    X_es_val = _build_esm2_features(es_val_df)
    X_cal_val = _build_esm2_features(cal_val_df)
    y_train = train_df["label_bin"].values.astype(np.float32)
    y_es_val = es_val_df["label_bin"].values.astype(np.float32)
    y_cal_val = cal_val_df["label_bin"].values.astype(np.float32)

    test_features = {}
    for name, (_, df) in test_sets.items():
        X_test = _build_esm2_features(df)
        y_test = df["label_bin"].values.astype(np.int32)
        test_features[name] = (X_test, y_test, df)
        print(f"  {name}: X={X_test.shape}, y_pos={y_test.sum()}/{len(y_test)}")

    # --- Train models ---
    print("\n[5] Training models...")
    input_dim = X_train.shape[1]

    # ESM2MLP
    print("  Training ESM2MLP...")
    t_start = time.time()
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
    print(f"    Done in {time.time() - t_start:.1f}s")

    # ESM2LR
    print("  Training ESM2LR...")
    t_start = time.time()
    lr_model = ESM2LRPredictor(C=1.0)
    lr_model.fit(X_train, y_train)
    print(f"    Done in {time.time() - t_start:.1f}s")

    # MHCflurry (no training)
    print("  Loading MHCflurry...")
    t_start = time.time()
    mhcflurry = MHCflurryPredictor()
    print(f"    Done in {time.time() - t_start:.1f}s")

    models = {
        "ESM2MLP": mlp,
        "ESM2LR": lr_model,
        "MHCflurry": mhcflurry,
    }

    # --- Get predictions on val (for calibration) and all test sets ---
    print("\n[6] Generating predictions...")
    cal_val_preds = {}
    test_preds = {name: {} for name in test_sets}

    for model_name, model in models.items():
        if model_name == "MHCflurry":
            cal_val_preds[model_name] = model.predict_df(cal_val_df)
            for name, (_, df) in test_sets.items():
                test_preds[name][model_name] = model.predict_df(df)
        else:
            cal_val_preds[model_name] = model.predict(X_cal_val)
            for name, (X_test, _, _) in test_features.items():
                test_preds[name][model_name] = model.predict(X_test)

    # --- MC-dropout uncertainty (ESM2MLP only) ---
    print("\n[7] Computing MC-dropout uncertainties (ESM2MLP)...")
    mc_val_mean, mc_val_std = mlp.predict_mc_dropout(X_cal_val, n_passes=30)
    mc_test = {}
    for name, (X_test, _, _) in test_features.items():
        mc_mean, mc_std = mlp.predict_mc_dropout(X_test, n_passes=30)
        mc_test[name] = (mc_mean, mc_std)
        print(f"  {name}: mean_unc={mc_std.mean():.4f}")

    # --- Calibration methods ---
    print("\n[8] Fitting calibration methods...")
    cal_val_supertypes = cal_val_df["supertype"].tolist()
    train_prevalence = float(y_train.mean())

    # Standard calibration (fit on val, independent of test set)
    cal_methods = {}
    for model_name in models:
        cal_methods[model_name] = {}

        ts = TemperatureScaling()
        ts.fit(y_cal_val, cal_val_preds[model_name])
        cal_methods[model_name]["TS"] = ts

        ps_ts = PerSupertypeTemperatureScaling(min_samples=20)
        ps_ts.fit(y_cal_val, cal_val_preds[model_name], cal_val_supertypes)
        cal_methods[model_name]["PerSupertypeTS"] = ps_ts

        iso = IsotonicCalibration()
        iso.fit(y_cal_val, cal_val_preds[model_name])
        cal_methods[model_name]["Isotonic"] = iso

    # Prior-shift-aware calibration (fit per test set using unlabeled test predictions)
    cal_methods_per_test = {name: {} for name in test_sets}
    for model_name in models:
        for test_name in test_sets:
            p_test = np.asarray(test_preds[test_name][model_name])
            test_st = test_features[test_name][2]["supertype"].tolist()

            psc = PriorShiftCorrection(train_prevalence)
            psc.fit(p_test)
            cal_methods_per_test[test_name].setdefault(model_name, {})["PSC"] = psc

            ts_psc = TSPriorShift(train_prevalence)
            ts_psc.fit(y_cal_val, cal_val_preds[model_name], p_test)
            cal_methods_per_test[test_name][model_name]["TS+PSC"] = ts_psc

            wiso = WeightedIsotonicCalibration()
            wiso.fit(y_cal_val, cal_val_preds[model_name], cal_val_supertypes, test_st)
            cal_methods_per_test[test_name][model_name]["WeightedIso"] = wiso

            iso_psc = IsotonicPriorShift(train_prevalence)
            iso_psc.fit(y_cal_val, cal_val_preds[model_name], p_test)
            cal_methods_per_test[test_name][model_name]["IsoPSC"] = iso_psc

            bbse = BlackBoxShiftEstimation(train_prevalence)
            bbse.fit(y_cal_val, cal_val_preds[model_name], p_test)
            cal_methods_per_test[test_name][model_name]["BBSE"] = bbse

            iso_bbse = IsotonicBBSE(train_prevalence)
            iso_bbse.fit(y_cal_val, cal_val_preds[model_name], p_test)
            cal_methods_per_test[test_name][model_name]["IsoBBSE"] = iso_bbse

            wiso_bbse = WeightedIsoBBSE(train_prevalence)
            wiso_bbse.fit(
                y_cal_val,
                cal_val_preds[model_name],
                cal_val_supertypes,
                test_st,
                p_test,
            )
            cal_methods_per_test[test_name][model_name]["WeightedIsoBBSE"] = wiso_bbse

            actual_prev = float(test_features[test_name][1].mean())
            oracle = OraclePriorShift(train_prevalence, actual_prev)
            cal_methods_per_test[test_name][model_name]["OraclePSC"] = oracle

    print(f"  Train prevalence: {train_prevalence:.3f}")
    for test_name in test_sets:
        psc = cal_methods_per_test[test_name]["ESM2MLP"]["PSC"]
        iso_psc = cal_methods_per_test[test_name]["ESM2MLP"]["IsoPSC"]
        bbse = cal_methods_per_test[test_name]["ESM2MLP"]["BBSE"]
        iso_bbse = cal_methods_per_test[test_name]["ESM2MLP"]["IsoBBSE"]
        actual = test_features[test_name][1].mean()
        print(
            f"  {test_name}: PSC={psc.estimated_prev:.3f}, IsoPSC={iso_psc.estimated_prev:.3f}, "
            f"BBSE={bbse.estimated_prev:.3f}, IsoBBSE={iso_bbse.estimated_prev:.3f} "
            f"(actual={actual:.3f})"
        )

    # Conformal (ESM2MLP only)
    conformal = ConformalPredictor(alpha=0.1)
    conformal.fit(y_cal_val, cal_val_preds["ESM2MLP"])
    print(
        f"  Conformal q_hat: {conformal.q_hat:.4f}, coverage: {conformal.coverage():.3f}"
    )

    # Weighted conformal (per test set)
    conformal_weighted = {}
    for name, (_, _, df) in test_features.items():
        test_supertypes = df["supertype"].tolist()
        wc = ConformalPredictor(alpha=0.1)
        wc.fit(
            y_cal_val,
            cal_val_preds["ESM2MLP"],
            supertypes_cal=cal_val_supertypes,
            supertypes_test=test_supertypes,
        )
        conformal_weighted[name] = wc

    # --- Compute metrics ---
    print("\n[9] Computing metrics...")
    all_results = {}

    for test_name, (desc, _) in test_sets.items():
        X_test, y_test, df_test = test_features[test_name]
        test_supertypes = df_test["supertype"].tolist()
        results = {
            "description": desc,
            "n_test": len(y_test),
            "n_pos": int(y_test.sum()),
        }

        for model_name in models:
            p_raw = np.asarray(test_preds[test_name][model_name])
            m_raw = compute_all_metrics(y_test, p_raw)

            # MC-dropout uncertainty for this model (ESM2MLP only)
            if model_name == "ESM2MLP" and test_name in mc_test:
                _, mc_std = mc_test[test_name]
                abst = evaluate_with_abstention(y_test, p_raw, mc_std, k=10)
                m_raw["mc_dropout_abstention"] = abst

            # Calibrated metrics (standard methods)
            cal_results = {"raw": m_raw}
            for cal_name, cal_method in cal_methods[model_name].items():
                if cal_name == "PerSupertypeTS":
                    p_cal = cal_method.calibrate(p_raw, test_supertypes)
                else:
                    p_cal = cal_method.calibrate(p_raw)
                m_cal = compute_all_metrics(y_test, p_cal)
                cal_results[cal_name] = m_cal

            # Prior-shift-aware methods (per test set)
            for cal_name, cal_method in cal_methods_per_test[test_name][
                model_name
            ].items():
                p_cal = cal_method.calibrate(p_raw)
                m_cal = compute_all_metrics(y_test, p_cal)
                if hasattr(cal_method, "estimated_prev"):
                    m_cal["estimated_prev"] = float(cal_method.estimated_prev)
                cal_results[cal_name] = m_cal

            # Constant-prevalence baseline (predicts IsoBBSE est_prev for all)
            iso_bbse_cal = cal_methods_per_test[test_name][model_name].get("IsoBBSE")
            est_prev = (
                float(iso_bbse_cal.estimated_prev)
                if iso_bbse_cal and hasattr(iso_bbse_cal, "estimated_prev")
                else train_prevalence
            )
            p_const = np.full_like(p_raw, est_prev)
            m_const = compute_all_metrics(y_test, p_const)
            m_const["estimated_prev"] = est_prev
            cal_results["ConstantPrev"] = m_const

            results[model_name] = cal_results

        # Conformal metrics (ESM2MLP)
        p_mlp = np.asarray(test_preds[test_name]["ESM2MLP"])
        conf_eff = conformal.efficiency_metrics(p_mlp)
        results["conformal"] = {
            "q_hat": float(conformal.q_hat),
            "coverage": float(conformal.coverage()),
            "test_coverage": float(conformal.test_coverage(y_test, p_mlp)),
            "abstention_rate": float(conformal.abstention_rate(p_mlp)),
            "mean_set_size": conf_eff["mean_set_size"],
            "singleton_fraction": conf_eff["singleton_fraction"],
            "both_class_fraction": conf_eff["both_class_fraction"],
            "empty_fraction": conf_eff["empty_fraction"],
        }
        if test_name in conformal_weighted:
            wc = conformal_weighted[test_name]
            wc_eff = wc.efficiency_metrics(p_mlp)
            results["conformal_weighted"] = {
                "q_hat": float(wc.q_hat),
                "coverage": float(wc.coverage()),
                "test_coverage": float(wc.test_coverage(y_test, p_mlp)),
                "abstention_rate": float(wc.abstention_rate(p_mlp)),
                "mean_set_size": wc_eff["mean_set_size"],
                "singleton_fraction": wc_eff["singleton_fraction"],
                "both_class_fraction": wc_eff["both_class_fraction"],
                "empty_fraction": wc_eff["empty_fraction"],
            }

        all_results[test_name] = results
        print(f"\n  [{test_name}] {desc}")
        for model_name in models:
            raw = all_results[test_name][model_name]["raw"]
            print(
                f"    {model_name}: AUC={raw['auc']:.3f} ECE={raw['ece']:.3f} "
                f"P@10={raw['precision@10']:.3f}"
            )
            for cal_name in [
                "TS",
                "PerSupertypeTS",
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
            ]:
                if cal_name not in all_results[test_name][model_name]:
                    continue
                cal = all_results[test_name][model_name][cal_name]
                print(
                    f"      +{cal_name}: ECE={cal['ece']:.3f} P@10={cal['precision@10']:.3f}"
                )

    # --- Uncertainty-aware reranking (ESM2MLP with MC-dropout) ---
    print("\n[9b] Uncertainty-aware reranking (ESM2MLP)...")
    uq_rerank_results = {}
    for test_name in test_sets:
        if test_name not in mc_test:
            continue
        p_mlp = np.asarray(test_preds[test_name]["ESM2MLP"])
        _, mc_std = mc_test[test_name]
        _, y_test, _ = test_features[test_name]

        from src.metrics import precision_at_k as _pak

        uw_pak = uncertainty_weighted_precision_at_k(y_test, p_mlp, mc_std, k=10)
        abstain_20 = abstention_precision_at_k(
            y_test, p_mlp, mc_std, k=10, abstain_frac=0.2
        )
        abstain_40 = abstention_precision_at_k(
            y_test, p_mlp, mc_std, k=10, abstain_frac=0.4
        )

        uq_rerank_results[test_name] = {
            "unc_weighted_p@10": uw_pak,
            "abstain_20pct_p@10": abstain_20,
            "abstain_40pct_p@10": abstain_40,
            "raw_p@10": float(_pak(y_test, p_mlp, 10)),
        }
        print(
            f"  {test_name}: raw P@10={uw_pak['alpha_0.0']:.3f}, "
            f"unc-weighted(a=1)={uw_pak['alpha_1.0']:.3f}, "
            f"abstain20%={abstain_20['precision@k']:.3f}"
        )

    # --- Supertype holdout experiments ---
    print("\n[10] Supertype holdout experiments...")
    holdout_results = {}
    for holdout_st in ["A2", "A3", "B7", "B44"]:
        train_ho, val_ho, test_ho = supertype_holdout_split(di_train, [holdout_st])
        if len(test_ho) < 10 or len(train_ho) < 100:
            print(
                f"  Skipping {holdout_st}: train={len(train_ho)}, test={len(test_ho)}"
            )
            continue

        es_val_ho, cal_val_ho = train_test_split(
            val_ho,
            test_size=0.50,
            random_state=42,
            stratify=val_ho["label_bin"] if val_ho["label_bin"].nunique() > 1 else None,
        )
        es_val_ho = es_val_ho.reset_index(drop=True)
        cal_val_ho = cal_val_ho.reset_index(drop=True)

        print(
            f"  Holdout {holdout_st}: train={len(train_ho)}, es_val={len(es_val_ho)}, "
            f"cal_val={len(cal_val_ho)}, test={len(test_ho)}"
        )

        X_tr = _build_esm2_features(train_ho)
        X_es_va = _build_esm2_features(es_val_ho)
        X_cal_va = _build_esm2_features(cal_val_ho)
        X_te = _build_esm2_features(test_ho)
        y_tr = train_ho["label_bin"].values.astype(np.float32)
        y_es_va = es_val_ho["label_bin"].values.astype(np.float32)
        y_cal_va = cal_val_ho["label_bin"].values.astype(np.float32)
        y_te = test_ho["label_bin"].values.astype(np.int32)
        cal_val_st_ho = cal_val_ho["supertype"].tolist()
        test_st_ho = test_ho["supertype"].tolist()

        mlp_ho = ESM2MLPPredictor(input_dim, hidden1=256, hidden2=128, dropout=0.3)
        mlp_ho.fit(
            X_tr,
            y_tr,
            X_es_va,
            y_es_va,
            epochs=80,
            lr=1e-3,
            batch_size=256,
            patience=10,
        )
        p_ho = mlp_ho.predict(X_te)
        p_cal_ho = mlp_ho.predict(X_cal_va)

        m_raw = compute_all_metrics(y_te, p_ho)

        # Peptide-only control (no HLA one-hot) - tests whether the unseen
        # supertype's one-hot dimension helps or hurts on held-out supertypes.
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
        p_cal_ho_pep = mlp_pep.predict(X_cal_va_pep)
        m_raw_pep = compute_all_metrics(y_te, p_ho_pep)

        ts_pep = TemperatureScaling()
        ts_pep.fit(y_cal_va, p_cal_ho_pep)
        m_ts_pep = compute_all_metrics(y_te, ts_pep.calibrate(p_ho_pep))

        ts_ho = TemperatureScaling()
        ts_ho.fit(y_cal_va, p_cal_ho)

        ps_ts_ho = PerSupertypeTemperatureScaling(min_samples=20)
        ps_ts_ho.fit(y_cal_va, p_cal_ho, cal_val_st_ho)

        train_prev_ho = float(y_tr.mean())
        psc_ho = PriorShiftCorrection(train_prev_ho)
        psc_ho.fit(p_ho)

        ts_psc_ho = TSPriorShift(train_prev_ho)
        ts_psc_ho.fit(y_cal_va, p_cal_ho, p_ho)

        iso_psc_ho = IsotonicPriorShift(train_prev_ho)
        iso_psc_ho.fit(y_cal_va, p_cal_ho, p_ho)

        bbse_ho = BlackBoxShiftEstimation(train_prev_ho)
        bbse_ho.fit(y_cal_va, p_cal_ho, p_ho)

        iso_bbse_ho = IsotonicBBSE(train_prev_ho)
        iso_bbse_ho.fit(y_cal_va, p_cal_ho, p_ho)

        actual_prev_ho = float(y_te.mean())
        oracle_ho = OraclePriorShift(train_prev_ho, actual_prev_ho)

        p_ts = ts_ho.calibrate(p_ho)
        p_ps = ps_ts_ho.calibrate(p_ho, test_st_ho)
        p_psc = psc_ho.calibrate(p_ho)
        p_ts_psc = ts_psc_ho.calibrate(p_ho)
        p_iso_psc = iso_psc_ho.calibrate(p_ho)
        p_bbse = bbse_ho.calibrate(p_ho)
        p_iso_bbse = iso_bbse_ho.calibrate(p_ho)
        p_oracle = oracle_ho.calibrate(p_ho)

        m_ts = compute_all_metrics(y_te, p_ts)
        m_ps = compute_all_metrics(y_te, p_ps)
        m_psc = compute_all_metrics(y_te, p_psc)
        m_ts_psc = compute_all_metrics(y_te, p_ts_psc)
        m_iso_psc = compute_all_metrics(y_te, p_iso_psc)
        m_bbse = compute_all_metrics(y_te, p_bbse)
        m_iso_bbse = compute_all_metrics(y_te, p_iso_bbse)
        m_oracle = compute_all_metrics(y_te, p_oracle)

        p_const = np.full_like(p_ho, iso_bbse_ho.estimated_prev)
        m_const = compute_all_metrics(y_te, p_const)

        holdout_results[holdout_st] = {
            "n_test": len(y_te),
            "n_pos": int(y_te.sum()),
            "train_prevalence": train_prev_ho,
            "est_test_prevalence_psc": psc_ho.estimated_prev,
            "est_test_prevalence_iso_psc": iso_psc_ho.estimated_prev,
            "est_test_prevalence_bbse": bbse_ho.estimated_prev,
            "est_test_prevalence_iso_bbse": iso_bbse_ho.estimated_prev,
            "actual_test_prevalence": float(y_te.mean()),
            "raw": m_raw,
            "TS": m_ts,
            "PerSupertypeTS": m_ps,
            "PSC": m_psc,
            "TS+PSC": m_ts_psc,
            "IsoPSC": m_iso_psc,
            "BBSE": m_bbse,
            "IsoBBSE": m_iso_bbse,
            "OraclePSC": m_oracle,
            "ConstantPrev": m_const,
            "peptide_only_raw": m_raw_pep,
            "peptide_only_TS": m_ts_pep,
        }
        print(f"    Raw: AUC={m_raw['auc']:.3f} ECE={m_raw['ece']:.3f}")
        print(f"    TS:  ECE={m_ts['ece']:.3f}")
        print(f"    PSC: ECE={m_psc['ece']:.3f} (est_prev={psc_ho.estimated_prev:.3f})")
        print(f"    TS+PSC: ECE={m_ts_psc['ece']:.3f}")
        print(
            f"    IsoPSC: ECE={m_iso_psc['ece']:.3f} (est_prev={iso_psc_ho.estimated_prev:.3f})"
        )
        print(
            f"    BBSE: ECE={m_bbse['ece']:.3f} (est_prev={bbse_ho.estimated_prev:.3f})"
        )
        print(
            f"    IsoBBSE: ECE={m_iso_bbse['ece']:.3f} (est_prev={iso_bbse_ho.estimated_prev:.3f})"
        )
        print(
            f"    OraclePSC: ECE={m_oracle['ece']:.3f} (true_prev={actual_prev_ho:.3f})"
        )
        print(
            f"    ConstantPrev: ECE={m_const['ece']:.3f} (est_prev={iso_bbse_ho.estimated_prev:.3f})"
        )
        print(
            f"    Peptide-only: AUC={m_raw_pep['auc']:.3f} ECE={m_raw_pep['ece']:.3f} "
            f"TS ECE={m_ts_pep['ece']:.3f}"
        )

    # --- Bootstrap confidence intervals ---
    print("\n[11] Computing bootstrap confidence intervals...")
    bootstrap_results = {}
    for test_name, (_, _) in test_sets.items():
        _, y_test, df_test = test_features[test_name]
        p_mlp = np.asarray(test_preds[test_name]["ESM2MLP"])
        p_ts = cal_methods["ESM2MLP"]["TS"].calibrate(p_mlp)

        if test_name == "neovax" and "Patient" in df_test.columns:
            patient_ids = df_test["Patient"].values
            ci_raw = cluster_bootstrap_ci(y_test, p_mlp, patient_ids, n_bootstrap=1000)
            ci_ts = cluster_bootstrap_ci(y_test, p_ts, patient_ids, n_bootstrap=1000)
            lopo = leave_one_patient_out(y_test, p_mlp, patient_ids)
            bootstrap_results[test_name] = {
                "ESM2MLP_raw": ci_raw,
                "ESM2MLP_TS": ci_ts,
                "lopo": lopo,
                "method": "cluster_bootstrap",
            }
            print(
                f"  {test_name}: cluster bootstrap (n_patients={len(np.unique(patient_ids))})"
            )
        else:
            ci_raw = bootstrap_ci(y_test, p_mlp, n_bootstrap=1000)
            ci_ts = bootstrap_ci(y_test, p_ts, n_bootstrap=1000)
            bootstrap_results[test_name] = {
                "ESM2MLP_raw": ci_raw,
                "ESM2MLP_TS": ci_ts,
                "method": "standard_bootstrap",
            }
            print(f"  {test_name}: standard bootstrap (n={len(y_test)})")

    # --- Reliability diagram data (for figures) ---
    print("\n[12] Saving reliability diagram data...")
    reliability_data = {}
    for test_name, (_, _) in test_sets.items():
        p_mlp = np.asarray(test_preds[test_name]["ESM2MLP"])
        _, y_test, _ = test_features[test_name]
        reliability_data[test_name] = {
            "raw": reliability_diagram_data(y_test, p_mlp),
        }
        for cal_name in ["TS", "PerSupertypeTS", "Isotonic"]:
            cal_method = cal_methods["ESM2MLP"][cal_name]
            if cal_name == "PerSupertypeTS":
                p_cal = cal_method.calibrate(
                    p_mlp, test_features[test_name][2]["supertype"].tolist()
                )
            else:
                p_cal = cal_method.calibrate(p_mlp)
            reliability_data[test_name][cal_name] = reliability_diagram_data(
                y_test, p_cal
            )
        for cal_name in [
            "PSC",
            "TS+PSC",
            "WeightedIso",
            "IsoPSC",
            "BBSE",
            "IsoBBSE",
            "WeightedIsoBBSE",
            "OraclePSC",
        ]:
            cal_method = cal_methods_per_test[test_name]["ESM2MLP"][cal_name]
            p_cal = cal_method.calibrate(p_mlp)
            reliability_data[test_name][cal_name] = reliability_diagram_data(
                y_test, p_cal
            )
        iso_bbse_rel = cal_methods_per_test[test_name]["ESM2MLP"]["IsoBBSE"]
        est_prev_rel = float(iso_bbse_rel.estimated_prev)
        p_const_rel = np.full_like(p_mlp, est_prev_rel)
        reliability_data[test_name]["ConstantPrev"] = reliability_diagram_data(
            y_test, p_const_rel
        )

    # --- Save everything ---
    print("\n[13] Saving results...")

    def _make_jsonable(obj):
        if isinstance(obj, dict):
            return {k: _make_jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_make_jsonable(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        return obj

    output = {
        "main_results": _make_jsonable(all_results),
        "holdout_results": _make_jsonable(holdout_results),
        "bootstrap_results": _make_jsonable(bootstrap_results),
        "uq_rerank_results": _make_jsonable(uq_rerank_results),
        "reliability_data": _make_jsonable(reliability_data),
        "config": {
            "train_size": len(train_df),
            "es_val_size": len(es_val_df),
            "cal_val_size": len(cal_val_df),
            "input_dim": input_dim,
            "esm2_model": "esm2_t12_35M_UR50D",
            "embed_dim": 480,
            "device": _get_device(),
            "mc_passes": 30,
            "conformal_alpha": 0.1,
        },
        "elapsed_seconds": time.time() - t0,
    }

    results_path = RESULTS_DIR / "main_results.json"
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  Saved to {results_path}")
    print(f"\nTotal time: {time.time() - t0:.1f}s")

    return output


if __name__ == "__main__":
    run_main_experiments()
