"""Evaluation metrics: ECE, Brier, Precision@K, threshold utility, UQ reranking."""

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
)


def expected_calibration_error(y_true, y_prob, n_bins=15):
    """Compute Expected Calibration Error."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if mask.sum() == 0:
            continue
        avg_conf = y_prob[mask].mean()
        avg_acc = y_true[mask].mean()
        ece += (mask.sum() / n) * abs(avg_conf - avg_acc)
    return ece


def adaptive_ece(y_true, y_prob, n_bins=15):
    """Adaptive (equal-mass binning) ECE."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    order = np.argsort(y_prob)
    bin_size = len(y_true) // n_bins
    ece = 0.0
    for i in range(n_bins):
        start = i * bin_size
        end = (i + 1) * bin_size if i < n_bins - 1 else len(y_true)
        idx = order[start:end]
        if len(idx) == 0:
            continue
        avg_conf = y_prob[idx].mean()
        avg_acc = y_true[idx].mean()
        ece += (len(idx) / len(y_true)) * abs(avg_conf - avg_acc)
    return ece


def precision_at_k(y_true, y_score, k=10):
    """Precision@K: fraction of top-K scored items that are true positives."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    k = min(k, len(y_true))
    top_k_idx = np.argsort(y_score)[::-1][:k]
    return y_true[top_k_idx].mean()


def precision_at_k_all(y_true, y_score, k_values=(5, 10, 20, 50)):
    """Compute Precision@K for multiple K values."""
    return {k: precision_at_k(y_true, y_score, k) for k in k_values}


def coverage_accuracy_curve(y_true, y_prob, n_points=20):
    """Coverage-accuracy curve for selective prediction.
    Returns arrays of (coverage, accuracy) where coverage = fraction of
    predictions retained (most confident first), accuracy = accuracy on retained set.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    order = np.argsort(y_prob)[::-1]
    coverages = np.linspace(0.05, 1.0, n_points)
    accuracies = []
    for cov in coverages:
        n_keep = max(1, int(cov * n))
        idx = order[:n_keep]
        preds = (y_prob[idx] >= 0.5).astype(int)
        acc = (preds == y_true[idx]).mean()
        accuracies.append(acc)
    return coverages, np.array(accuracies)


def selective_risk_curve(y_true, y_prob, n_points=20):
    """Selective risk curve: risk (error rate) vs. coverage."""
    coverages, accuracies = coverage_accuracy_curve(y_true, y_prob, n_points)
    risks = 1 - accuracies
    return coverages, risks


def aurc(y_true, y_prob):
    """Area Under Risk-Coverage curve (lower is better)."""
    coverages, risks = selective_risk_curve(y_true, y_prob, n_points=50)
    return np.trapezoid(risks, coverages)


def nll(y_true, y_prob, eps=1e-7):
    """Negative log-likelihood (lower is better)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1 - eps)
    return float(-np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob)))


def calibration_slope_intercept(y_true, y_prob, eps=1e-7):
    """Calibration slope and intercept via logistic regression of outcome on logit(prob).

    Ideal calibration: slope=1, intercept=0.
    Returns dict with 'slope' and 'intercept'.
    """
    from sklearn.linear_model import LogisticRegression

    y_true = np.asarray(y_true)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1 - eps)
    if len(np.unique(y_true)) < 2:
        return {"slope": 1.0, "intercept": 0.0}
    logits = np.log(y_prob / (1 - y_prob)).reshape(-1, 1)
    lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
    lr.fit(logits, y_true)
    return {"slope": float(lr.coef_[0, 0]), "intercept": float(lr.intercept_[0])}


def sharpness(y_prob):
    """Sharpness: variance of predictions (higher means sharper, more decisive)."""
    y_prob = np.asarray(y_prob, dtype=np.float64)
    return float(np.var(y_prob))


def f1_at_threshold(y_true, y_prob, threshold=0.5):
    """F1 score at a fixed decision threshold."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    if y_pred.sum() == 0:
        return 0.0
    return float(f1_score(y_true, y_pred, zero_division=0))


def expected_utility(
    y_true, y_prob, threshold=0.5, tp_u=1.0, fp_u=-0.5, fn_u=0.0, tn_u=0.0
):
    """Expected utility of threshold-based binary decisions.

    A prediction is positive if p >= threshold. Utility is summed over all
    samples and normalized by n. This captures the cost of false positives
    (wasted vaccine slots) and false negatives (missed true candidates),
    unlike rank-based P@K which is invariant to monotone calibration.
    """
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    n = len(y_true)
    return float((tp * tp_u + fp * fp_u + fn * fn_u + tn * tn_u) / n)


def optimal_threshold_utility(y_true, y_prob, n_thresholds=100, **util_kwargs):
    """Find the threshold that maximizes expected utility, return (threshold, utility)."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    thresholds = np.linspace(0.01, 0.99, n_thresholds)
    best_t, best_u = 0.5, -np.inf
    for t in thresholds:
        u = expected_utility(y_true, y_prob, threshold=t, **util_kwargs)
        if u > best_u:
            best_u = u
            best_t = float(t)
    return {"threshold": best_t, "utility": float(best_u)}


def uncertainty_weighted_precision_at_k(y_true, y_prob, y_unc, k=10, alpha=1.0):
    """Precision@K after uncertainty-aware reranking.

    Reranks candidates by adjusted_score = p / (1 + alpha * unc), so that
    high-uncertainty predictions are demoted. This is NOT a monotone
    transformation of p alone, so it can change ranking relative to raw P@K.
    Returns a dict with P@K for several alpha values.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_unc = np.asarray(y_unc)
    k = min(k, len(y_true))
    results = {}
    for a in [0.0, 0.5, 1.0, 2.0]:
        adjusted = y_prob / (1.0 + a * y_unc)
        top_k_idx = np.argsort(adjusted)[::-1][:k]
        results[f"alpha_{a}"] = float(y_true[top_k_idx].mean())
    return results


def abstention_precision_at_k(y_true, y_prob, y_unc, k=10, abstain_frac=0.2):
    """Precision@K after abstaining on the most uncertain predictions.

    Removes the top `abstain_frac` most uncertain predictions, then ranks
    the remaining by probability and computes P@K. If fewer than k samples
    remain, P@K is computed over all remaining.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_unc = np.asarray(y_unc)
    n = len(y_true)
    n_abstain = int(abstain_frac * n)
    keep_idx = np.argsort(y_unc)[n_abstain:]
    if len(keep_idx) < k:
        k_keep = len(keep_idx)
    else:
        k_keep = k
    if k_keep == 0:
        return {"abstain_frac": abstain_frac, "precision@k": 0.0, "n_kept": 0}
    top_k = keep_idx[np.argsort(y_prob[keep_idx])[::-1][:k_keep]]
    return {
        "abstain_frac": abstain_frac,
        "precision@k": float(y_true[top_k].mean()),
        "n_kept": len(keep_idx),
        "k": k_keep,
    }


def compute_all_metrics(y_true, y_prob, k_values=(5, 10, 20, 50)):
    """Compute all metrics for a single prediction set."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if len(y_true) != len(y_prob):
        raise ValueError(
            f"Length mismatch: y_true ({len(y_true)}) vs y_prob ({len(y_prob)})"
        )
    calib = calibration_slope_intercept(y_true, y_prob)
    opt_util = optimal_threshold_utility(y_true, y_prob)
    metrics = {
        "auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5,
        "auprc": average_precision_score(y_true, y_prob)
        if len(np.unique(y_true)) > 1
        else 0.0,
        "ece": expected_calibration_error(y_true, y_prob),
        "adaptive_ece": adaptive_ece(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "aurc": aurc(y_true, y_prob),
        "nll": nll(y_true, y_prob),
        "cal_slope": calib["slope"],
        "cal_intercept": calib["intercept"],
        "sharpness": sharpness(y_prob),
        "f1@0.5": f1_at_threshold(y_true, y_prob, 0.5),
        "opt_utility_threshold": opt_util["threshold"],
        "opt_utility": opt_util["utility"],
    }
    metrics.update(
        {f"precision@{k}": precision_at_k(y_true, y_prob, k) for k in k_values}
    )
    return metrics


def reliability_diagram_data(y_true, y_prob, n_bins=15):
    """Return data for reliability diagram plotting."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0, 1, n_bins + 1)
    bin_centers = []
    bin_confidences = []
    bin_accuracies = []
    bin_counts = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if mask.sum() == 0:
            continue
        bin_centers.append((lo + hi) / 2)
        bin_confidences.append(y_prob[mask].mean())
        bin_accuracies.append(y_true[mask].mean())
        bin_counts.append(mask.sum())
    return {
        "bin_centers": np.array(bin_centers),
        "confidences": np.array(bin_confidences),
        "accuracies": np.array(bin_accuracies),
        "counts": np.array(bin_counts),
    }
