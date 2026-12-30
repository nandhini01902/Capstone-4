"""Retrain from a review_queue.csv that real people have filled in.
  python -m capstone4.apply_reviews --bundle .../bundle.pkl --data batch.jsonl --reviews review_queue.csv --out results/v2
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd

from capstone3 import synth
from capstone3.features import build_pair_table

from .data import make_docs
from .loop import accuracy, retrain
from .simulate_reviews import TAG


def load_reviews(path, docs, emb) -> pd.DataFrame:
    rv = pd.read_csv(path, dtype={"item_id": str, "human_boundary": str, "reviewer_id": str})
    rv = rv[rv["human_boundary"].notna() & (rv["human_boundary"].str.strip() != "")]
    if rv.empty:
        raise SystemExit("no filled `human_boundary` values: fill the CSV first")
    bad = rv[~rv["human_boundary"].str.strip().isin(["0", "1", "0.0", "1.0"])]
    if len(bad):
        raise SystemExit(f"human_boundary must be 0 or 1; bad items: {bad['item_id'].tolist()[:5]}")
    if rv["reviewer_id"].isna().any():
        raise SystemExit("every filled row needs a reviewer_id (audit trail)")
    labels = {i: int(float(v)) for i, v in zip(rv["item_id"], rv["human_boundary"])}
    table = build_pair_table(docs, emb, with_labels=False)
    key = table["doc_id"].astype(str) + ":" + table["gap"].astype(str)
    out = table[key.isin(labels)].copy()
    if len(out) != len(labels):
        raise SystemExit("some item_ids are not in --data: use the batch the queue was made from")
    out["label"] = key[key.isin(labels)].map(labels)
    out.attrs["reviewers"] = sorted(rv["reviewer_id"].astype(str).unique())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True, help="only load bundles you created yourself")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--reviews", type=Path, required=True)
    ap.add_argument("--holdout", type=Path, help="labeled JSONL to compare old and new model")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    with open(a.bundle, "rb") as f:
        b = pickle.load(f)
    labeled = load_reviews(a.reviews, synth.load_jsonl(a.data), b.emb)
    model, cal = retrain(b, labeled)
    if a.holdout:
        hold = synth.load_jsonl(a.holdout)
        source = str(a.holdout)
    else:
        hold, source = make_docs(300, b.cfg.seed + 999, "stable"), "synthetic stable set"
    hold_df = build_pair_table(hold, b.emb)
    reviewers = labeled.attrs["reviewers"]
    result = {"labels_used": len(labeled), "reviewers": reviewers,
              "label_source": "SIMULATED (not human)" if TAG in reviewers else "supplied by reviewers",
              "evaluated_on": source,
              "old": accuracy(b.model, b.calibrator, hold_df), "new": accuracy(model, cal, hold_df)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "retrain_report.json").write_text(json.dumps(result, indent=2))
    with open(a.out / "candidate_model.pkl", "wb") as f:
        pickle.dump({"model": model, "calibrator": cal}, f)
    print(json.dumps(result, indent=2))
    print("Candidate saved for comparison only. To gate and release a model use capstone4.registry.")


if __name__ == "__main__":
    main()
