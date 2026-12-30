"""Capstone 3 visit validator, plugged into Capstone 4.

The Capstone 3 MetaValidator (rule checks, cross-model agreement, ensemble
disagreement, span consistency) scores each PREDICTED VISIT. Each page gap then
receives the score and flag of the visit(s) on its two sides. No LLM judge is used
(the Capstone 3 report dropped it for low calibration AUC).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from capstone3.features import TEXT_ONLY, build_pair_table
from capstone3.models import RulesBaseline, XGBBoundary, XGBEnsemble
from capstone3.validation import MetaValidator, build_visit_table

VALIDATOR_COLUMNS = ["v_wrong_max", "v_wrong_min", "v_flag", "v_inside_visit"]


def visit_table(docs, emb, model, text_model, ensemble, with_labels=False) -> pd.DataFrame:
    rules = RulesBaseline(emb)
    others = {"rules": (rules.predict(docs), 0.5),
              "text_only(xgb)": (text_model.predict(docs), text_model.threshold)}
    return build_visit_table(docs, model.predict(docs), model.threshold, others, None,
                             with_labels=with_labels, pair_df=build_pair_table(docs, emb, False),
                             ens=ensemble.predict(docs))


def _meta() -> MetaValidator:
    m = MetaValidator()
    m.A.set_params(et__extratreesclassifier__n_estimators=300)   # keeps the bundle small
    return m


def fit_cross_fitted(docs, emb, n_folds=3, seed=0) -> MetaValidator:
    """Same cross-fitting as Capstone 3: each visit is scored by models that never saw its document."""
    order = np.random.RandomState(seed).permutation(len(docs))
    folds = np.array_split(order, n_folds)
    tables = []
    for k, idx in enumerate(folds):
        hold = [docs[i] for i in idx]
        fit = [docs[i] for j, f in enumerate(folds) if j != k for i in f]
        cut = max(len(fit) // 8, 1)
        tr, va = build_pair_table(fit[cut:], emb), build_pair_table(fit[:cut], emb)
        model = XGBBoundary(emb, n_estimators=220, max_depth=4, n_jobs=2).fit(tr, va)
        text = XGBBoundary(emb, name="text_only", columns=TEXT_ONLY, seed=1,
                           n_estimators=160, max_depth=3, n_jobs=2).fit(tr, va)
        tables.append(visit_table(hold, emb, model, text, XGBEnsemble(emb, k=3).fit(tr, va), True))
    pooled = pd.concat(tables, ignore_index=True)
    return _meta().fit(pooled, pooled)


def fit_direct(docs, emb, model, text_model, ensemble) -> MetaValidator:
    """For helper models: `docs` were not used to train them."""
    t = visit_table(docs, emb, model, text_model, ensemble, True)
    return _meta().fit(t, t)


def gap_features(df: pd.DataFrame, docs, validator, emb, model, text_model, ensemble) -> pd.DataFrame:
    """Add the validator columns to a gap table."""
    vt = visit_table(docs, emb, model, text_model, ensemble)
    vt["p_wrong"] = validator.score(vt)
    by_page = {}
    for r in vt.itertuples():
        for page in range(r.start, r.end + 1):
            by_page[(r.doc_id, page)] = (r.p_wrong, r.start)
    left = [by_page[(d, g)] for d, g in zip(df["doc_id"], df["gap"])]
    right = [by_page[(d, g + 1)] for d, g in zip(df["doc_id"], df["gap"])]
    a, b = np.array([x[0] for x in left]), np.array([x[0] for x in right])
    df["v_wrong_max"], df["v_wrong_min"] = np.maximum(a, b), np.minimum(a, b)
    df["v_flag"] = (df["v_wrong_max"] >= validator.threshold).astype(int)
    df["v_inside_visit"] = [int(x[1] == y[1]) for x, y in zip(left, right)]
    return df
