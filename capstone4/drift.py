"""Batch-level drift detection on features and embeddings (no labels needed).

Four statistics per batch:
  feature_psi : largest Population Stability Index over key features
  score_psi   : PSI of the model's probability
  text_oov    : mean share of unknown words (scan noise)
  emb_mmd     : Maximum Mean Discrepancy between page embeddings (new content)
Alarm limits come from resampling a STABLE pool, so the false alarm rate is
controlled by construction and then measured on fresh stable batches.
"""
from __future__ import annotations

import numpy as np

FEATURES = ["emb_cos", "header_jaccard", "body_len_ratio", "novelty_max", "date_missing",
            "provider_missing", "marker_missing", "next_has_title", "next_has_full_header",
            "unknown_title_next"]


def _hist(x, edges):
    x = np.asarray(x, float)
    h = np.histogram(x[~np.isnan(x)], edges)[0].astype(float)
    h = np.append(h, np.isnan(x).sum()) + 0.5          # NaN bin + smoothing
    return h / h.sum()


class DriftDetector:
    def fit(self, signals, model, calibrator, ref_docs, null_docs, batch_docs: int,
            n_null: int = 200, seed: int = 0) -> "DriftDetector":
        self.signals, self.model, self.cal = signals, model, calibrator
        rng = np.random.RandomState(seed)
        ref = self._collect(ref_docs)
        self.edges, self.ref_hist = {}, {}
        for c in FEATURES + ["p"]:
            x = np.concatenate([d[c] for d in ref])
            q = np.unique(np.nanquantile(x, np.linspace(0, 1, 11)))
            edges = np.concatenate([[-np.inf], (q[:-1] + q[1:]) / 2 if len(q) > 1 else q, [np.inf]])
            self.edges[c] = np.unique(edges)
            self.ref_hist[c] = _hist(x, self.edges[c])
        E = np.vstack([d["E"] for d in ref])
        self.ref_E = E[rng.choice(len(E), min(500, len(E)), replace=False)]
        d2 = ((self.ref_E[:200, None] - self.ref_E[None, :200]) ** 2).sum(-1)
        self.gamma = 1.0 / np.median(d2[d2 > 0])
        self.ref_k = self._kernel(self.ref_E, self.ref_E).mean()
        pool = self._collect(null_docs)
        null = [self._stats([pool[i] for i in rng.randint(0, len(pool), batch_docs)], rng)
                for _ in range(n_null)]
        self.names = list(null[0])
        M = np.array([[s[k] for k in self.names] for s in null])
        self.mean, self.std = M.mean(0), M.std(0) + 1e-9
        worst = ((M - self.mean) / self.std).max(1)
        self.limit = float(np.quantile(worst, 0.99) * 1.15)   # margin for resampling optimism
        return self

    def _collect(self, docs):
        """Cache per-document arrays so resampling is cheap."""
        from capstone3.features import build_pair_table
        df = build_pair_table(docs, self.signals.emb, with_labels=False)
        E, oov, nov, unk = self.signals.page_table(docs)
        df["p"] = self.cal.predict(self.model.predict_table(df))
        out, start = [], 0
        groups = dict(tuple(df.groupby("doc_id")))
        for d in docs:
            n = len(d["pages"])
            g = groups[d["doc_id"]].sort_values("gap")
            i = start + g["gap"].values
            item = {c: g[c].values for c in FEATURES + ["p"] if c in g}
            item["novelty_max"] = np.maximum(nov[i], nov[i + 1])
            item["unknown_title_next"] = unk[i + 1]
            item["E"], item["oov"] = E[start:start + n], oov[start:start + n]
            out.append(item)
            start += n
        return out

    def _kernel(self, A, B):
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.exp(-self.gamma * np.maximum(d2, 0))

    def _stats(self, items, rng) -> dict:
        def psi(c):
            h = _hist(np.concatenate([d[c] for d in items]), self.edges[c])
            r = self.ref_hist[c]
            return float(np.sum((h - r) * np.log(h / r)))
        E = np.vstack([d["E"] for d in items])
        E = E[rng.choice(len(E), min(500, len(E)), replace=False)]
        mmd = self.ref_k + self._kernel(E, E).mean() - 2 * self._kernel(E, self.ref_E).mean()
        return {"feature_psi": max(psi(c) for c in FEATURES), "score_psi": psi("p"),
                "text_oov": float(np.concatenate([d["oov"] for d in items]).mean()),
                "emb_mmd": float(mmd)}

    def check(self, docs, seed: int = 0) -> dict:
        s = self._stats(self._collect(docs), np.random.RandomState(seed))
        z = (np.array([s[k] for k in self.names]) - self.mean) / self.std
        return {**s, "score": float(z.max()), "limit": self.limit, "alarm": bool(z.max() > self.limit),
                "cause": self.names[int(z.argmax())]}
