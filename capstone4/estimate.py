"""Accuracy estimation on unlabeled batches (same idea as NannyML's CBPE)."""
from __future__ import annotations

import numpy as np


class AccuracyEstimator:
    """Three estimators are computed for every batch and logged in stream.csv:
      error_model    : 1 - mean predicted error probability   (the one we report)
      avg_confidence : mean calibrated confidence
      atc            : share of items above a confidence threshold learned on calibration
    `error_model` is fixed by design: it is the only one trained on simulated noise AND
    simulated unseen content. That choice was made on development seeds 1 and 123.
    """
    method = "error_model"

    def fit(self, conf_cal: np.ndarray, correct_cal: np.ndarray) -> "AccuracyEstimator":
        self.atc_t = float(np.quantile(conf_cal, 1 - correct_cal.mean()))
        return self

    def all(self, df, p_err) -> dict:
        return {"avg_confidence": float(df["conf"].mean()),
                "atc": float((df["conf"] > self.atc_t).mean()),
                "error_model": float(1 - p_err.mean())}

    def predict(self, df, p_err) -> float:
        return self.all(df, p_err)[self.method]
