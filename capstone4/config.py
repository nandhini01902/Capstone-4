"""All Capstone 4 settings and the targets from the brief. Change sizes here."""
from dataclasses import dataclass

# metric: (target, direction)
TARGETS = {
    "ece": (0.05, "<="),
    "aurc_gain_vs_baseline": (0.0, ">"),
    "detect_batches_worst": (2, "<="),
    "false_alarm_rate": (0.05, "<="),
    "acc_estimate_mae_pts": (3.0, "<="),
    "error_auroc": (0.85, ">="),
    "auto_error_at_budget": (0.01, "<="),
    "policy_auto_error_worst_scenario": (0.01, "<="),
    "review_yield_x_random": (3.0, ">="),
}


@dataclass
class C4Config:
    seed: int = 42
    difficulty: str = "hard"
    budget: float = 0.20          # share of decisions a human can review per batch
    alpha: float = 0.02           # conformal miscoverage per class (0.02 = 98% sets)
    oov_reject: float = 0.60      # page is unreadable if this share of words is unknown
    policy_limit: float = 0.010   # auto-accepted error must stay under this (upper 95% bound on dev)
    n_dev: int = 600              # development documents per condition for choosing the risk caps
    n_holdout: int = 400          # per fold: "unseen document type" examples for the error predictor
    batch_docs: int = 100         # documents in one production batch
    n_train: int = 700            # trains the boundary model
    n_val: int = 150              # early stopping / threshold of the boundary model
    n_calib: int = 300            # fits the probability calibrator
    n_conformal: int = 300        # conformal quantiles (never shared with calibrator)
    n_error: int = 900            # trains the error predictor (stable part)
    n_error_noisy: int = 400      # trains the error predictor (simulated noisy part)
    n_test: int = 400             # untouched stable test set
    n_ref: int = 300              # drift baseline
    n_null: int = 600             # stable pool that sets the drift alarm thresholds
    stable_batches: int = 40      # fresh stable batches to measure false alarms
    drift_batches: int = 10       # batches per drift scenario

    def quick(self) -> "C4Config":
        """Small run for a smoke test (about a minute). Its numbers are noisy."""
        for k in ("n_train", "n_val", "n_calib", "n_conformal", "n_error", "n_error_noisy",
                  "n_test", "n_ref", "n_null", "n_holdout", "n_dev"):
            setattr(self, k, max(60, getattr(self, k) // 5))
        self.batch_docs, self.stable_batches, self.drift_batches = 40, 10, 3
        return self
