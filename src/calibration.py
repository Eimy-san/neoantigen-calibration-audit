"""Calibration methods: temperature scaling, per-supertype TS, conformal, MC-dropout."""

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression


def _logit(p, eps=1e-7):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def _nll(y, p, eps=1e-7):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


class TemperatureScaling:
    """Global temperature scaling: p_cal = sigmoid(logit(p) / T)."""

    def __init__(self):
        self.T = 1.0

    def fit(self, y_val, p_val):
        def neg_ll(T):
            p_cal = _sigmoid(_logit(p_val) / max(T, 1e-6))
            return _nll(y_val, p_cal)

        result = minimize_scalar(neg_ll, bounds=(0.1, 10.0), method="bounded")
        self.T = result.x
        return self

    def calibrate(self, p):
        return _sigmoid(_logit(p) / self.T)

    def transform(self, p):
        return self.calibrate(p)


class PerSupertypeTemperatureScaling:
    """Per-supertype temperature scaling: different T for each HLA supertype."""

    def __init__(self, default_T=1.0, min_samples=5):
        self.T_map = {}
        self.default_T = default_T
        self.min_samples = min_samples

    def fit(self, y_val, p_val, supertypes):
        unique_st = set(supertypes)
        for st in unique_st:
            mask = np.array([s == st for s in supertypes])
            if mask.sum() < self.min_samples:
                self.T_map[st] = self.default_T
                continue

            def neg_ll(T):
                p_cal = _sigmoid(_logit(p_val[mask]) / max(T, 1e-6))
                return _nll(y_val[mask], p_cal)

            result = minimize_scalar(neg_ll, bounds=(0.1, 10.0), method="bounded")
            self.T_map[st] = result.x
        return self

    def calibrate(self, p, supertypes):
        p = np.asarray(p, dtype=np.float64)
        result = np.zeros_like(p)
        for i, st in enumerate(supertypes):
            T = self.T_map.get(st, self.default_T)
            result[i] = _sigmoid(_logit(p[i : i + 1]) / T)[0]
        return np.clip(result, 1e-7, 1 - 1e-7)

    def transform(self, p, supertypes):
        return self.calibrate(p, supertypes)


class IsotonicCalibration:
    """Isotonic regression calibration (non-parametric)."""

    def __init__(self):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)

    def fit(self, y_val, p_val):
        self.iso.fit(p_val, y_val)
        return self

    def calibrate(self, p):
        return self.iso.predict(p)

    def transform(self, p):
        return self.calibrate(p)


class PriorShiftCorrection:
    """EM-based prior shift correction (Saerens et al. 2002).

    Estimates the test-set base rate and adjusts probabilities using Bayes' rule:
        p_test = p_train * (pi_test/pi_train) / [p_train * (pi_test/pi_train)
                  + (1-p_train) * ((1-pi_test)/(1-pi_train))]
    """

    def __init__(self, train_prevalence, max_iter=50, tol=1e-4):
        self.train_prev = train_prevalence
        self.max_iter = max_iter
        self.tol = tol
        self.estimated_prev = train_prevalence

    def fit(self, p_test_unlabeled):
        """Estimate test prevalence via EM on unlabeled test predictions."""
        p = np.clip(np.asarray(p_test_unlabeled, dtype=np.float64), 1e-7, 1 - 1e-7)
        prev = self.train_prev

        for _ in range(self.max_iter):
            ratio_pos = prev / max(self.train_prev, 1e-10)
            ratio_neg = (1 - prev) / max(1 - self.train_prev, 1e-10)
            p_adj = p * ratio_pos / (p * ratio_pos + (1 - p) * ratio_neg + 1e-10)
            new_prev = np.mean(p_adj)
            if abs(new_prev - prev) < self.tol:
                break
            prev = new_prev

        self.estimated_prev = float(prev)
        return self

    def calibrate(self, p):
        p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
        ratio_pos = self.estimated_prev / max(self.train_prev, 1e-10)
        ratio_neg = (1 - self.estimated_prev) / max(1 - self.train_prev, 1e-10)
        p_adj = p * ratio_pos / (p * ratio_pos + (1 - p) * ratio_neg + 1e-10)
        return np.clip(p_adj, 1e-7, 1 - 1e-7)


class TSPriorShift:
    """Temperature scaling followed by prior shift correction."""

    def __init__(self, train_prevalence):
        self.ts = TemperatureScaling()
        self.psc = PriorShiftCorrection(train_prevalence)

    def fit(self, y_val, p_val, p_test_unlabeled):
        self.ts.fit(y_val, p_val)
        p_ts_val = self.ts.calibrate(p_val)
        self.psc.fit(p_ts_val if p_test_unlabeled is None else p_test_unlabeled)
        return self

    def calibrate(self, p):
        p_ts = self.ts.calibrate(p)
        return self.psc.calibrate(p_ts)


class IsotonicPriorShift:
    """Isotonic calibration followed by prior shift correction.

    First calibrates with isotonic regression (making probabilities valid
    on the training distribution), then applies EM-based prior shift
    correction to account for base rate differences in the test set.
    """

    def __init__(self, train_prevalence, max_iter=50, tol=1e-4):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        self.train_prev = train_prevalence
        self.max_iter = max_iter
        self.tol = tol
        self.estimated_prev = train_prevalence

    def fit(self, y_val, p_val, p_test_unlabeled):
        self.iso.fit(p_val, y_val)
        p_calibrated = self.iso.predict(np.asarray(p_test_unlabeled, dtype=np.float64))
        p = np.clip(p_calibrated, 1e-7, 1 - 1e-7)
        prev = self.train_prev

        for _ in range(self.max_iter):
            ratio_pos = prev / max(self.train_prev, 1e-10)
            ratio_neg = (1 - prev) / max(1 - self.train_prev, 1e-10)
            p_adj = p * ratio_pos / (p * ratio_pos + (1 - p) * ratio_neg + 1e-10)
            new_prev = float(np.mean(p_adj))
            new_prev = np.clip(new_prev, 0.01, 0.99)
            if abs(new_prev - prev) < self.tol:
                break
            prev = new_prev

        self.estimated_prev = float(prev)
        return self

    def calibrate(self, p):
        p = np.asarray(p, dtype=np.float64)
        p_iso = self.iso.predict(p)
        p_iso = np.clip(p_iso, 1e-7, 1 - 1e-7)
        ratio_pos = self.estimated_prev / max(self.train_prev, 1e-10)
        ratio_neg = (1 - self.estimated_prev) / max(1 - self.train_prev, 1e-10)
        p_adj = (
            p_iso * ratio_pos / (p_iso * ratio_pos + (1 - p_iso) * ratio_neg + 1e-10)
        )
        return np.clip(p_adj, 1e-7, 1 - 1e-7)


class BlackBoxShiftEstimation:
    """BBSE (Lipton et al. 2018): estimate test prevalence via confusion matrix.

    Uses hard predictions to form a confusion matrix on the calibration set,
    then solves for the test label distribution that would produce the
    observed test predicted-label distribution. More robust than EM when
    soft probabilities are systematically biased.
    """

    def __init__(self, train_prevalence, threshold=0.5):
        self.train_prev = train_prevalence
        self.threshold = threshold
        self.estimated_prev = train_prevalence

    def fit(self, y_val, p_val, p_test):
        y_val = np.asarray(y_val).astype(int)
        p_val = np.asarray(p_val, dtype=np.float64)
        p_test = np.asarray(p_test, dtype=np.float64)

        yhat_val = (p_val >= self.threshold).astype(int)
        yhat_test = (p_test >= self.threshold).astype(int)

        C = np.zeros((2, 2))
        for i in range(2):
            mask = y_val == i
            n_i = mask.sum()
            if n_i > 0:
                for j in range(2):
                    C[i, j] = np.mean(yhat_val[mask] == j)
            else:
                C[i, i] = 1.0

        mu = np.array([np.mean(yhat_test == 0), np.mean(yhat_test == 1)])

        # C[i, j] = P(yhat = j | y = i), so mu = C^T pi. Inverting C itself
        # solves the transposed system and returns the wrong class ratio.
        try:
            w = np.linalg.solve(C.T + 1e-6 * np.eye(2), mu)
        except np.linalg.LinAlgError:
            w = np.array([1 - self.train_prev, self.train_prev])

        w = np.clip(w, 0, None)
        total = w.sum()
        if total > 0:
            w = w / total
        else:
            w = np.array([1 - self.train_prev, self.train_prev])

        self.estimated_prev = float(np.clip(w[1], 0.01, 0.99))
        return self

    def calibrate(self, p):
        p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
        ratio_pos = self.estimated_prev / max(self.train_prev, 1e-10)
        ratio_neg = (1 - self.estimated_prev) / max(1 - self.train_prev, 1e-10)
        p_adj = p * ratio_pos / (p * ratio_pos + (1 - p) * ratio_neg + 1e-10)
        return np.clip(p_adj, 1e-7, 1 - 1e-7)


class IsotonicBBSE:
    """Isotonic calibration followed by BBSE-based prior shift correction."""

    def __init__(self, train_prevalence, threshold=0.5):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        self.bbse = BlackBoxShiftEstimation(train_prevalence, threshold)
        self.estimated_prev = train_prevalence

    def fit(self, y_val, p_val, p_test):
        self.iso.fit(p_val, y_val)
        p_cal_val = self.iso.predict(np.asarray(p_val, dtype=np.float64))
        p_cal_test = self.iso.predict(np.asarray(p_test, dtype=np.float64))
        self.bbse.fit(y_val, p_cal_val, p_cal_test)
        self.estimated_prev = self.bbse.estimated_prev
        return self

    def calibrate(self, p):
        p = np.asarray(p, dtype=np.float64)
        p_iso = np.clip(self.iso.predict(p), 1e-7, 1 - 1e-7)
        return self.bbse.calibrate(p_iso)


class OraclePriorShift:
    """Prior shift correction using the true test prevalence (oracle upper bound).

    Shows the best achievable ECE if test prevalence were known exactly.
    """

    def __init__(self, train_prevalence, test_prevalence):
        self.train_prev = train_prevalence
        self.estimated_prev = test_prevalence

    def calibrate(self, p):
        p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
        ratio_pos = self.estimated_prev / max(self.train_prev, 1e-10)
        ratio_neg = (1 - self.estimated_prev) / max(1 - self.train_prev, 1e-10)
        p_adj = p * ratio_pos / (p * ratio_pos + (1 - p) * ratio_neg + 1e-10)
        return np.clip(p_adj, 1e-7, 1 - 1e-7)


class WeightedIsoBBSE:
    """Weighted isotonic (covariate shift) followed by BBSE (prior shift).

    Combines density-ratio-weighted isotonic calibration with BBSE-based
    prevalence estimation, addressing both covariate and prior shift.
    """

    def __init__(self, train_prevalence, threshold=0.5):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        self.bbse = BlackBoxShiftEstimation(train_prevalence, threshold)
        self.train_prev = train_prevalence
        self.estimated_prev = train_prevalence

    def fit(self, y_val, p_val, supertypes_cal, supertypes_test, p_test):
        cal_st = np.array(supertypes_cal)
        test_st = np.array(supertypes_test)
        unique_st = set(cal_st) | set(test_st)
        n_cal = len(cal_st)
        n_test = len(test_st)

        cal_counts = {st: (cal_st == st).sum() for st in unique_st}
        test_counts = {st: (test_st == st).sum() for st in unique_st}

        weights = np.ones(n_cal, dtype=np.float64)
        for i in range(n_cal):
            st = cal_st[i]
            p_cal_st = cal_counts.get(st, 0) / max(n_cal, 1)
            p_test_st = test_counts.get(st, 0) / max(n_test, 1)
            weights[i] = p_test_st / max(p_cal_st, 1e-10)
        weights = weights / weights.sum() * n_cal

        self.iso.fit(p_val, y_val, sample_weight=weights)

        p_cal_val = self.iso.predict(np.asarray(p_val, dtype=np.float64))
        p_cal_test = self.iso.predict(np.asarray(p_test, dtype=np.float64))
        self.bbse.fit(y_val, p_cal_val, p_cal_test)
        self.estimated_prev = self.bbse.estimated_prev
        return self

    def calibrate(self, p):
        p_iso = np.clip(
            self.iso.predict(np.asarray(p, dtype=np.float64)), 1e-7, 1 - 1e-7
        )
        return self.bbse.calibrate(p_iso)


class WeightedIsotonicCalibration:
    """Isotonic regression with density-ratio weighting for covariate shift.

    Weights calibration samples by p_test(x)/p_cal(x) estimated via
    HLA supertype distributions.
    """

    def __init__(self):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)

    def fit(self, y_val, p_val, supertypes_cal, supertypes_test):
        cal_st = np.array(supertypes_cal)
        test_st = np.array(supertypes_test)
        unique_st = set(cal_st) | set(test_st)
        n_cal = len(cal_st)
        n_test = len(test_st)

        cal_counts = {st: (cal_st == st).sum() for st in unique_st}
        test_counts = {st: (test_st == st).sum() for st in unique_st}

        weights = np.ones(n_cal, dtype=np.float64)
        for i in range(n_cal):
            st = cal_st[i]
            p_cal_st = cal_counts.get(st, 0) / max(n_cal, 1)
            p_test_st = test_counts.get(st, 0) / max(n_test, 1)
            weights[i] = p_test_st / max(p_cal_st, 1e-10)

        weights = weights / weights.sum() * n_cal
        self.iso.fit(p_val, y_val, sample_weight=weights)
        return self

    def calibrate(self, p):
        return self.iso.predict(p)


class ConformalPredictor:
    """Split conformal prediction with optional density-ratio weighting.

    For binary classification, produces prediction sets with coverage guarantee.
    Under covariate shift, uses weighted conformal (Tibshirani et al. 2019).
    """

    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.cal_scores = None
        self.cal_labels = None
        self.q_hat = None
        self.weights = None

    def _nonconformity_score(self, p, y):
        return 1.0 - np.where(y == 1, p, 1 - p)

    def fit(self, y_cal, p_cal, supertypes_cal=None, supertypes_test=None):
        """Fit conformal predictor on calibration set.

        If supertypes_cal and supertypes_test are provided, uses weighted
        conformal with density-ratio weighting by supertype.
        """
        self.cal_scores = np.array(
            [self._nonconformity_score(p_cal[i], y_cal[i]) for i in range(len(y_cal))]
        )
        self.cal_labels = y_cal

        if supertypes_cal is not None and supertypes_test is not None:
            cal_st = np.array(supertypes_cal)
            test_st = np.array(supertypes_test)
            unique_st = set(cal_st) | set(test_st)

            n_cal = len(cal_st)
            n_test = len(test_st)
            weights = np.ones(n_cal)

            cal_counts = {st: (cal_st == st).sum() for st in unique_st}
            test_counts = {st: (test_st == st).sum() for st in unique_st}

            for i in range(n_cal):
                st = cal_st[i]
                p_cal_st = cal_counts[st] / n_cal
                p_test_st = test_counts.get(st, 0) / n_test
                weights[i] = p_test_st / max(p_cal_st, 1e-10)

            weights = weights * n_cal / weights.sum()
            self.weights = weights

            sorted_idx = np.argsort(self.cal_scores)
            sorted_weights = weights[sorted_idx]
            cumsum = np.cumsum(sorted_weights)
            total = cumsum[-1]
            threshold = total * (1 - self.alpha)
            k = np.searchsorted(cumsum, threshold)
            k = min(k, len(sorted_idx) - 1)
            self.q_hat = self.cal_scores[sorted_idx[k]]
        else:
            n = len(self.cal_scores)
            q_level = min(int(np.ceil((1 - self.alpha) * (n + 1))) / n, 1.0)
            self.q_hat = np.quantile(self.cal_scores, q_level, method="higher")

        return self

    def predict_set(self, p_test):
        """Return prediction sets: 0, 1, or [0, 1] (abstain)."""
        n = len(p_test)
        sets = []
        for i in range(n):
            s0 = 1.0 - (1 - p_test[i])
            s1 = 1.0 - p_test[i]
            pred_set = []
            if s0 <= self.q_hat:
                pred_set.append(0)
            if s1 <= self.q_hat:
                pred_set.append(1)
            sets.append(pred_set if pred_set else [0, 1])
        return sets

    def coverage(self):
        """Return empirical coverage on calibration set."""
        if self.cal_scores is None or self.q_hat is None:
            return 0.0
        return float(np.mean(self.cal_scores <= self.q_hat))

    def abstention_rate(self, p_test):
        """Fraction of test samples where prediction set = [0, 1] (abstain)."""
        sets = self.predict_set(p_test)
        return sum(1 for s in sets if len(s) == 2) / len(sets)

    def efficiency_metrics(self, p_test):
        """Compute prediction-set efficiency metrics on test data.

        Returns dict with: mean_set_size, singleton_fraction,
        both_class_fraction, empty_fraction.
        """
        n = len(p_test)
        if n == 0:
            return {
                "mean_set_size": 0.0,
                "singleton_fraction": 0.0,
                "both_class_fraction": 0.0,
                "empty_fraction": 0.0,
            }
        set_sizes = []
        n_singleton = 0
        n_both = 0
        n_empty = 0
        for i in range(n):
            s0 = 1.0 - (1 - p_test[i])
            s1 = 1.0 - p_test[i]
            size = 0
            if s0 <= self.q_hat:
                size += 1
            if s1 <= self.q_hat:
                size += 1
            set_sizes.append(size)
            if size == 0:
                n_empty += 1
            elif size == 1:
                n_singleton += 1
            elif size == 2:
                n_both += 1
        return {
            "mean_set_size": float(np.mean(set_sizes)),
            "singleton_fraction": n_singleton / n,
            "both_class_fraction": n_both / n,
            "empty_fraction": n_empty / n,
        }

    def test_coverage(self, y_test, p_test):
        """Empirical coverage on test set: fraction of samples whose
        true label is included in the prediction set."""
        n = len(y_test)
        if n == 0:
            return 0.0
        covered = 0
        for i in range(n):
            s_true = self._nonconformity_score(p_test[i], y_test[i])
            if s_true <= self.q_hat:
                covered += 1
        return covered / n


def evaluate_with_abstention(
    y_true, p_pred, uncertainties, k=10, coverage_targets=(0.5, 0.7, 0.9, 1.0)
):
    """Evaluate Precision@K at different coverage levels using uncertainty for abstention.

    Samples are sorted by uncertainty (ascending = most confident first).
    At each coverage level, only the most confident samples are used.
    """
    results = {}
    n = len(y_true)
    order = np.argsort(uncertainties)

    for cov in coverage_targets:
        n_keep = max(k, int(cov * n))
        idx = order[:n_keep]
        y_sub = np.array(y_true)[idx]
        p_sub = np.array(p_pred)[idx]
        p_at_k = precision_at_k_local(y_sub, p_sub, k)
        acc = (p_sub >= 0.5).astype(int) == y_sub
        results[f"cov_{cov:.1f}"] = {
            "coverage": cov,
            "n": n_keep,
            "precision@k": p_at_k,
            "accuracy": acc.mean(),
        }
    return results


def precision_at_k_local(y_true, y_score, k=10):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    k = min(k, len(y_true))
    top_k_idx = np.argsort(y_score)[::-1][:k]
    return y_true[top_k_idx].mean()
