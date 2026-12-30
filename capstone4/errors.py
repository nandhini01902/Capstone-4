"""Error predictor: P(the boundary model is wrong on this page gap)."""
from __future__ import annotations

import numpy as np
from xgboost import XGBClassifier

from .signals import error_target
from .validator import VALIDATOR_COLUMNS

COLUMNS = ["p", "conf", "ens_std", "ens_disagree", "text_gap", "rules_disagree", "oov_max",
           "novelty_max", "unknown_title_next", "emb_cos", "header_jaccard", "body_len_ratio",
           "date_missing", "date_changed", "provider_missing", "provider_changed",
           "marker_missing", "marker_reset", "next_has_title", "next_has_full_header", "pred",
           "p_prev", "p_next", "ens_mean", "days_gap", "title_changed", "marker_seq_ok",
           "prev_marker_last", "next_marker_first", "facility_changed", "emb_dip", "rel_pos"]
COLUMNS += VALIDATOR_COLUMNS          # Capstone 3 validator


class ErrorPredictor:
    def fit(self, df, seed: int = 0, columns=None) -> "ErrorPredictor":
        self.columns = columns or COLUMNS
        self.clf = XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.03,
                                 subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                                 reg_lambda=3.0, eval_metric="logloss", random_state=seed, n_jobs=2)
        self.clf.fit(df[self.columns], error_target(df))
        return self

    def predict(self, df) -> np.ndarray:
        return self.clf.predict_proba(df[self.columns])[:, 1]
