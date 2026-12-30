"""The metrics in the brief."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def aurc(score_risky: np.ndarray, wrong: np.ndarray) -> float:
    """Area under risk-coverage: automate the safest items first, average the error."""
    w = wrong[np.argsort(score_risky, kind="stable")]
    return float(np.mean(np.cumsum(w) / np.arange(1, len(w) + 1)))


def at_budget(score_risky: np.ndarray, wrong: np.ndarray, budget: float) -> dict:
    n = len(wrong)
    k = int(round(budget * n))
    order = np.argsort(-score_risky, kind="stable")
    reviewed, auto = wrong[order[:k]], wrong[order[k:]]
    return {"auto_error": float(auto.mean()), "review_precision": float(reviewed.mean()),
            "yield_x_random": float(reviewed.mean() / max(wrong.mean(), 1e-9)),
            "errors_caught": float(reviewed.sum() / max(wrong.sum(), 1))}


def error_auroc(p_err, wrong) -> float:
    return float(roc_auc_score(wrong, p_err))
