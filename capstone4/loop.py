"""Human-in-the-loop: reviewed items become training labels; retrain and compare."""
from __future__ import annotations

import numpy as np
import pandas as pd

from capstone3.features import build_pair_table
from capstone3.models import XGBBoundary

from .calibrate import Calibrator, ece


def retrain(bundle, labeled: pd.DataFrame, weight: int = 3):
    """labeled: pair-table rows with a `label` column from reviewers."""
    cols = bundle.model.columns + ["label", "doc_id", "gap"]
    train = pd.concat([bundle.train_table[cols]] + [labeled[cols]] * weight, ignore_index=True)
    model = XGBBoundary(bundle.emb, seed=bundle.cfg.seed, n_jobs=2,
                        columns=bundle.model.columns).fit(train, bundle.val_table)
    calib = bundle.calib_table
    cal = Calibrator().fit(model.predict_table(calib), calib["label"].values, bundle.cfg.seed)
    return model, cal


def accuracy(model, cal, df) -> dict:
    p = cal.predict(model.predict_table(df))
    y = df["label"].values
    return {"accuracy": float(((p >= 0.5) == y).mean()), "ece": ece(p, y)}


def compare(bundle, routed: pd.DataFrame, holdout_docs, seed: int = 0) -> dict:
    """Old model vs retrain on routed reviews vs retrain on the same number of random items."""
    hold = build_pair_table(holdout_docs, bundle.emb)
    chosen = routed[routed["decision"] == "review"]
    rand = routed.sample(len(chosen), random_state=seed)
    out = {"n_labels": int(len(chosen)), "before": accuracy(bundle.model, bundle.calibrator, hold)}
    for name, lab in (("after_routed_reviews", chosen), ("after_random_reviews", rand)):
        out[name] = accuracy(*retrain(bundle, lab), hold)
    return out
