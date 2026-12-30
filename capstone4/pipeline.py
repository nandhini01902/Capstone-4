"""Build the frozen production bundle (model + calibrator + conformal + detectors)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from capstone3.features import Embedder, build_pair_table
from capstone3.models import RulesBaseline, XGBBoundary, XGBEnsemble, make_text_only_model

from .calibrate import Calibrator, MondrianConformal
from .config import C4Config
from .data import HOLDOUT_FOLDS, known_types, make_docs, make_type_docs
from .drift import DriftDetector
from .errors import ErrorPredictor
from .estimate import AccuracyEstimator
from .policy_tuning import choose_cap
from .routing import apply_policy
from .signals import Signals, page_text
from .validator import fit_cross_fitted, fit_direct, gap_features


class Bundle:
    def table(self, docs) -> pd.DataFrame:
        df = self.signals.table(docs, self.model, self.text_model, self.ensemble,
                                RulesBaseline(self.emb), self.calibrator)
        df = gap_features(df, docs, self.validator, self.emb, self.model, self.text_model, self.ensemble)
        df.attrs["oov_scan"], df.attrs["nov_new"] = self.oov_scan, self.nov_new
        return df

    def score(self, docs, budget=None):
        """Everything that happens to one unlabeled production batch."""
        df = self.table(docs)
        p_err = self.errors.predict(df)
        drift = self.drift.check(docs)
        cap = self.cap_alarm if drift["alarm"] else self.cap_normal
        routed = apply_policy(df, p_err, self.conformal.predict_sets(df["p"].values),
                              budget or self.cfg.budget, self.oov_reject, cap)
        routed["model_version"] = getattr(self, "version", "unregistered")
        return {"routed": routed, "p_err": p_err,
                "estimated_accuracy": self.estimator.predict(df, p_err),
                "drift": drift, "risk_cap": cap}


def unseen_type_tables(cfg, train, val, log):
    """Teach the error predictor what "never seen this kind of page" looks like.
    A helper model (and helper validator) is trained with two KNOWN document types
    hidden, then scored on those types. The test-time new types are never used."""
    out = []
    for f, hidden in enumerate(HOLDOUT_FOLDS):
        log(f"      unseen-type fold {f + 1}/{len(HOLDOUT_FOLDS)}: hiding {', '.join(hidden)}")
        s = cfg.seed * 1000 + 500 + f * 10
        seen = [t for t in known_types() if t not in hidden]
        tr_docs = make_type_docs(len(train), s + 1, seen, cfg.difficulty, 10_000_000)
        va_docs = make_type_docs(len(val), s + 2, seen, cfg.difficulty, 11_000_000)
        cal_docs = make_type_docs(cfg.n_calib, s + 3, seen, cfg.difficulty, 12_000_000)
        h = Bundle()
        h.emb = Embedder("tfidf").fit([page_text(p) for d in tr_docs for p in d["pages"]])
        tr, va = build_pair_table(tr_docs, h.emb), build_pair_table(va_docs, h.emb)
        h.model = XGBBoundary(h.emb, seed=cfg.seed, n_jobs=2).fit(tr, va)
        h.text_model = make_text_only_model(h.emb).fit(tr, va)
        h.ensemble = XGBEnsemble(h.emb, k=5).fit(tr, va)
        h.signals = Signals().fit(h.emb, tr_docs, cfg.seed)
        calib = build_pair_table(cal_docs, h.emb)
        h.calibrator = Calibrator().fit(h.model.predict_table(calib), calib["label"].values, cfg.seed)
        h.validator = fit_direct(cal_docs, h.emb, h.model, h.text_model, h.ensemble)
        h.oov_scan, h.nov_new = 1.0, 1.0
        out.append(h.table(make_type_docs(cfg.n_holdout, s + 4, hidden, cfg.difficulty, 13_000_000)))
    return out


def fit_trust_layer(b: Bundle, log=print) -> Bundle:
    """Everything that depends on the boundary model. Re-run after every retrain."""
    cfg, a = b.cfg, b.assets
    log("      calibration, conformal sets, input-quality limits")
    conf = a["conformal"]
    b.conformal = MondrianConformal().fit(
        b.calibrator.predict(b.model.predict_table(conf)), conf["label"].values, cfg.alpha)
    b.oov_reject = cfg.oov_reject
    b.oov_scan = b.nov_new = 1.0
    _, oov, nov, _ = b.signals.page_table(a["ref"])
    b.oov_scan = float(np.quantile(oov, 0.99))
    b.nov_new = float(np.quantile(nov, 0.95))
    log("      error predictor")
    err_table = b.table(a["error"])
    b.errors = ErrorPredictor().fit(pd.concat([err_table] + a["unseen_tables"], ignore_index=True), cfg.seed)
    cal_df = b.table(a["estimator"])
    b.estimator = AccuracyEstimator().fit(cal_df["conf"].values,
                                          (cal_df["pred"] == cal_df["label"]).values)
    log("      drift detectors")
    b.drift = DriftDetector().fit(b.signals, b.model, b.calibrator, a["ref"], a["null"],
                                  cfg.batch_docs, seed=cfg.seed)
    log("      auto-accept risk caps (development data)")
    scored = {}
    for name, docs in a["dev"].items():
        items = []
        for i in range(0, len(docs), cfg.batch_docs):
            df = b.table(docs[i:i + cfg.batch_docs])
            items.append((df, b.errors.predict(df), b.conformal.predict_sets(df["p"].values)))
        scored[name] = items
    b.cap_normal, log_n = choose_cap(b, {"stable": scored["stable"]}, cfg.policy_limit)
    b.cap_alarm, log_a = choose_cap(b, {k: v for k, v in scored.items() if k != "stable"}, cfg.policy_limit)
    b.cap_log = {"normal": log_n, "alarm": log_a}
    return b


def build(cfg: C4Config, log=print):
    s = cfg.seed * 1000
    b = Bundle()
    b.cfg = cfg
    mk = lambda n, k, sc="stable": make_docs(n, s + k, sc, cfg.difficulty, start_id=k * 100000)
    train, val = mk(cfg.n_train, 1), mk(cfg.n_val, 2)

    log("1/5 training the Capstone 3 boundary model")
    b.emb = Embedder("tfidf").fit([page_text(p) for d in train for p in d["pages"]])
    tr, va = build_pair_table(train, b.emb), build_pair_table(val, b.emb)
    b.model = XGBBoundary(b.emb, seed=cfg.seed, n_jobs=2).fit(tr, va)
    b.text_model = make_text_only_model(b.emb).fit(tr, va)
    b.ensemble = XGBEnsemble(b.emb, k=5).fit(tr, va)
    b.signals = Signals().fit(b.emb, train, cfg.seed)
    b.train_table, b.val_table = tr, va

    log("2/5 training the Capstone 3 visit validator (cross-fitted)")
    b.validator = fit_cross_fitted(train + val, b.emb, seed=cfg.seed)

    log("3/5 probability calibration")
    calib = build_pair_table(mk(cfg.n_calib, 3), b.emb)
    b.calibrator = Calibrator().fit(b.model.predict_table(calib), calib["label"].values, cfg.seed)
    b.calib_table = calib

    log("4/5 data for the trust layer")
    b.assets = {
        "conformal": build_pair_table(mk(cfg.n_conformal, 4), b.emb),
        "ref": mk(cfg.n_ref, 5),
        "error": mk(cfg.n_error, 6) + mk(cfg.n_error_noisy, 7, "mild_noise"),
        "estimator": mk(cfg.n_calib, 8),
        "null": mk(cfg.n_null, 12),
        "dev": {"stable": mk(cfg.n_dev, 13), "mild_noise": mk(cfg.n_dev, 14, "mild_noise"),
                "scan_noise": mk(cfg.n_dev, 15, "scan_noise")},
        "unseen_tables": unseen_type_tables(cfg, train, val, log),
    }
    log("5/5 trust layer")
    b.version = "v001"
    return fit_trust_layer(b, log)
