"""Choose the auto-accept risk caps on development data, with a confidence bound."""
from __future__ import annotations

import numpy as np

from .routing import apply_policy
from .signals import error_target

CAPS = (0.010, 0.0075, 0.005, 0.004, 0.003, 0.002, 0.0015, 0.001)


def wilson_upper(errors: int, n: int, z: float = 1.645) -> float:
    """One-sided 95% upper bound for an error rate."""
    if n == 0:
        return 1.0
    p = errors / n
    centre = p + z * z / (2 * n)
    spread = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((centre + spread) / (1 + z * z / n))


def choose_cap(bundle, batches, limit: float) -> tuple[float, list]:
    """batches: {name: [(table, p_err, sets)]}. Returns the largest cap for which the
    upper bound of the auto-accepted error is within `limit` in EVERY condition."""
    log = []
    for cap in CAPS:
        worst = 0.0
        for name, items in batches.items():
            err = n = 0
            for df, p_err, sets in items:
                routed = apply_policy(df, p_err, sets, bundle.cfg.budget, bundle.oov_reject, cap)
                auto = (routed["decision"] == "auto_accept").values
                err += int(error_target(df)[auto].sum())
                n += int(auto.sum())
            worst = max(worst, wilson_upper(err, n))
        log.append({"cap": cap, "worst_upper_bound": worst})
        if worst <= limit:
            return cap, log
    return CAPS[-1], log
