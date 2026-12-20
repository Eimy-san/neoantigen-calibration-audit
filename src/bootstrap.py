"""Bootstrap confidence intervals for ShiftCalib-Neo metrics.

Standard bootstrap for independent test cohorts; patient-cluster bootstrap
for NeoVax (peptides from the same patient are correlated).
"""

import numpy as np

from src.metrics import compute_all_metrics


METRIC_KEYS = [
    "auprc",
    "ece",
    "auc",
    "precision@10",
    "brier",
    "nll",
    "sharpness",
]


def bootstrap_ci(y_true, y_pred, n_bootstrap=1000, ci=0.95, seed=42):
    """Standard percentile bootstrap CI for all metrics.

    Returns dict: metric -> {"point", "lo", "hi"}.
    """
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)

    point = compute_all_metrics(y_true.astype(np.int32), y_pred)

    boot_vals = {k: [] for k in METRIC_KEYS}
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        try:
            m = compute_all_metrics(y_true[idx].astype(np.int32), y_pred[idx])
        except (ValueError, ZeroDivisionError):
            continue
        for k in METRIC_KEYS:
            if k in m:
                boot_vals[k].append(m[k])

    alpha = (1 - ci) / 2
    results = {}
    for k in METRIC_KEYS:
        vals = boot_vals[k]
        if len(vals) < 10:
            results[k] = {
                "point": point.get(k, float("nan")),
                "lo": float("nan"),
                "hi": float("nan"),
            }
        else:
            results[k] = {
                "point": point.get(k, float("nan")),
                "lo": float(np.percentile(vals, 100 * alpha)),
                "hi": float(np.percentile(vals, 100 * (1 - alpha))),
            }
    return results


def cluster_bootstrap_ci(
    y_true, y_pred, cluster_ids, n_bootstrap=1000, ci=0.95, seed=42
):
    """Patient-cluster bootstrap: resample patients, not peptides.

    For NeoVax, peptides from the same patient are correlated. Resampling
    individual peptides would underestimate variance. Instead, we resample
    patients with replacement and include all their peptides.

    Returns dict: metric -> {"point", "lo", "hi"}.
    """
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cluster_ids = np.asarray(cluster_ids)

    unique_clusters = np.unique(cluster_ids)
    n_clusters = len(unique_clusters)

    cluster_to_idx = {c: np.where(cluster_ids == c)[0] for c in unique_clusters}

    point = compute_all_metrics(y_true.astype(np.int32), y_pred)

    boot_vals = {k: [] for k in METRIC_KEYS}
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique_clusters, size=n_clusters, replace=True)
        idx = np.concatenate([cluster_to_idx[c] for c in sampled])
        try:
            m = compute_all_metrics(y_true[idx].astype(np.int32), y_pred[idx])
        except (ValueError, ZeroDivisionError):
            continue
        for k in METRIC_KEYS:
            if k in m:
                boot_vals[k].append(m[k])

    alpha = (1 - ci) / 2
    results = {}
    for k in METRIC_KEYS:
        vals = boot_vals[k]
        if len(vals) < 10:
            results[k] = {
                "point": point.get(k, float("nan")),
                "lo": float("nan"),
                "hi": float("nan"),
            }
        else:
            results[k] = {
                "point": point.get(k, float("nan")),
                "lo": float(np.percentile(vals, 100 * alpha)),
                "hi": float(np.percentile(vals, 100 * (1 - alpha))),
            }
    return results


def leave_one_patient_out(y_true, y_pred, cluster_ids):
    """Leave-one-patient-out evaluation for NeoVax.

    Returns dict: metric -> {"mean", "std", "values"}.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cluster_ids = np.asarray(cluster_ids)

    unique_clusters = np.unique(cluster_ids)
    fold_metrics = {k: [] for k in METRIC_KEYS}

    for c in unique_clusters:
        mask = cluster_ids != c
        if mask.sum() < 5 or y_true[mask].sum() == 0:
            continue
        try:
            m = compute_all_metrics(y_true[mask].astype(np.int32), y_pred[mask])
        except (ValueError, ZeroDivisionError):
            continue
        for k in METRIC_KEYS:
            if k in m:
                fold_metrics[k].append(m[k])

    results = {}
    for k in METRIC_KEYS:
        vals = fold_metrics[k]
        if vals:
            results[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "values": [float(v) for v in vals],
            }
        else:
            results[k] = {"mean": float("nan"), "std": 0.0, "values": []}
    return results
