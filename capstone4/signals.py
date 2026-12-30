"""One row per page gap with everything the later stages need: model scores,
disagreement between models, input-quality signals and embedding novelty."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from capstone3.features import TITLES, build_pair_table, parse_page

WORD = re.compile(r"[A-Za-z0-9]{2,}")


def page_text(t: str) -> str:
    return parse_page(t).body[:1500] or "empty"


class Signals:
    def fit(self, emb, train_docs, seed: int = 0) -> "Signals":
        self.emb = emb
        self.vocab = {w for d in train_docs for p in d["pages"] for w in WORD.findall(p.lower())
                      if not w.isdigit()}
        texts = [page_text(p) for d in train_docs for p in d["pages"]]
        rng = np.random.RandomState(seed)
        pick = rng.choice(len(texts), min(600, len(texts)), replace=False)
        self.bank = emb.encode([texts[i] for i in pick])
        return self

    def oov_rate(self, page: str) -> float:
        words = [w for w in WORD.findall(page.lower()) if not w.isdigit()]
        return sum(w not in self.vocab for w in words) / max(len(words), 1)

    def page_table(self, docs):
        """Per-page OOV rate, embedding and novelty (1 - mean of 10 nearest train pages)."""
        pages = [p for d in docs for p in d["pages"]]
        E = self.emb.encode([page_text(p) for p in pages])
        sim = E @ self.bank.T
        novelty = 1 - np.sort(sim, axis=1)[:, -10:].mean(1)
        oov = np.array([self.oov_rate(p) for p in pages])
        unknown_title = np.array([
            int(not any(t in p.upper() for t in TITLES)) for p in pages])
        return E, oov, novelty, unknown_title

    def table(self, docs, model, text_model, ensemble, rules, calibrator=None):
        df = build_pair_table(docs, self.emb, with_labels=all("visit_ids" in d for d in docs))
        _, oov, nov, unk = self.page_table(docs)
        start, rows = 0, {}
        for d in docs:
            rows[d["doc_id"]] = start
            start += len(d["pages"])
        i = np.array([rows[d] for d in df["doc_id"]]) + df["gap"].values
        df["oov_max"] = np.maximum(oov[i], oov[i + 1])
        df["novelty_max"] = np.maximum(nov[i], nov[i + 1])
        df["unknown_title_next"] = unk[i + 1]

        df["p_raw"] = model.predict_table(df)
        p = calibrator.predict(df["p_raw"].values) if calibrator is not None else df["p_raw"].values
        df["p"] = p
        df["conf"] = np.maximum(p, 1 - p)
        df["pred"] = (p >= 0.5).astype(int)
        P, votes = ensemble.predict_table(df)
        g = df.groupby("doc_id")["p"]
        df["p_prev"], df["p_next"] = g.shift(1), g.shift(-1)
        df["ens_mean"] = P.mean(0)
        df["ens_std"] = P.std(0)
        df["ens_disagree"] = np.abs(votes.mean(0) - df["pred"].values)
        df["text_gap"] = np.abs(text_model.predict_table(df) - p)
        rp = rules.predict(docs)
        df["rules_pred"] = [rp[d][g] for d, g in zip(df["doc_id"], df["gap"])]
        df["rules_disagree"] = (df["rules_pred"] != df["pred"]).astype(int)
        return df.reset_index(drop=True)


def error_target(df: pd.DataFrame) -> np.ndarray:
    return (df["pred"].values != df["label"].values).astype(int)
