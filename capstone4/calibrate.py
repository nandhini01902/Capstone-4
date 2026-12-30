"""Probability calibration, ECE, and class-conditional split conformal prediction."""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def nll(p, y) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class Calibrator:
    """Fits Platt scaling and isotonic regression, keeps the one with lower log-loss
    on a held-out half of the calibration data."""

    def fit(self, p: np.ndarray, y: np.ndarray, seed: int = 0) -> "Calibrator":
        idx = np.random.RandomState(seed).permutation(len(p))
        a, b = idx[: len(p) // 2], idx[len(p) // 2:]
        scores = {m: nll(self._fit_one(m, p[a], y[a])(p[b]), y[b]) for m in ("platt", "isotonic")}
        self.method = min(scores, key=scores.get)
        self._fit_one(self.method, p, y)
        return self

    def _fit_one(self, method, p, y):
        if method == "platt":
            self.platt = LogisticRegression(C=1e6).fit(_logit(p), y)
            return lambda q: self.platt.predict_proba(_logit(q))[:, 1]
        self.iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip").fit(p, y)
        return self.iso.predict

    def predict(self, p: np.ndarray) -> np.ndarray:
        if self.method == "platt":
            return self.platt.predict_proba(_logit(p))[:, 1]
        return self.iso.predict(p)


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of the predicted class (equal-width bins)."""
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


class MondrianConformal:
    """Split conformal with a separate quantile per true class (boundaries are the
    rarer class, so a single quantile would under-cover them).
    Nonconformity score = 1 - probability of the class."""

    def fit(self, p: np.ndarray, y: np.ndarray, alpha: float) -> "MondrianConformal":
        self.q = {}
        for c in (0, 1):
            s = np.sort(1 - (p[y == c] if c == 1 else 1 - p[y == c]))
            k = int(np.ceil((len(s) + 1) * (1 - alpha)))
            self.q[c] = 1.0 if k > len(s) else float(s[k - 1])
        return self

    def predict_sets(self, p: np.ndarray) -> np.ndarray:
        """Boolean array (n, 2): is class c inside the prediction set?"""
        return np.column_stack([p <= self.q[0], (1 - p) <= self.q[1]])

    @staticmethod
    def coverage(sets: np.ndarray, y: np.ndarray) -> dict:
        hit = sets[np.arange(len(y)), y]
        return {"all": float(hit.mean()),
                "no_boundary": float(hit[y == 0].mean()),
                "boundary": float(hit[y == 1].mean()),
                "singleton_share": float((sets.sum(1) == 1).mean())}
