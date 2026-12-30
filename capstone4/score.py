"""Production use: score an UNLABELED JSONL batch with a saved bundle.
  python -m capstone4.score --bundle results/capstone4/seed42/bundle.pkl --data batch.jsonl --out results/batch1
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from capstone3 import synth

from . import registry
from .routing import write_queue


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, help="only load bundles you created yourself")
    ap.add_argument("--registry", type=Path, help="score with the ACTIVE version of this registry")
    ap.add_argument("--data", type=Path, required=True, help='JSONL: {"doc_id":..., "pages":[...]}')
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if bool(a.bundle) == bool(a.registry):
        raise SystemExit("give exactly one of --bundle or --registry")
    if a.registry:
        b = registry.load(a.registry)
    else:
        with open(a.bundle, "rb") as f:
            b = pickle.load(f)
    docs = synth.load_jsonl(a.data)
    for d in docs:
        d.pop("visit_ids", None)
    r = b.score(docs)
    a.out.mkdir(parents=True, exist_ok=True)
    r["routed"].to_csv(a.out / "routing_decisions.csv", index=False,
                       columns=["doc_id", "gap", "p", "pred", "p_error", "v_flag", "decision", "reviewer", "model_version"])
    n = write_queue(r["routed"], docs, a.out / "review_queue.csv")
    summary = {"model_version": getattr(b, "version", "unregistered"), "risk_cap": r["risk_cap"],
               "drift": r["drift"], "estimated_accuracy": r["estimated_accuracy"],
               "decisions": r["routed"]["decision"].value_counts().to_dict(), "to_review": n}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
