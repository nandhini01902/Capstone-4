"""DEMO ONLY: fill a queue with the generator's true answers, clearly marked as simulated.
This is not human review and must never be reported as such.
"""
import argparse
from pathlib import Path

import pandas as pd

from capstone3 import synth

TAG = "SIMULATED_ORACLE"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="synthetic batch containing visit_ids")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    docs = {str(d["doc_id"]): d for d in synth.load_jsonl(a.data)}
    q = pd.read_csv(a.queue, dtype=str, keep_default_na=False)
    for i, item in q["item_id"].items():
        doc, gap = item.split(":")
        ids = docs[doc]["visit_ids"]
        q.loc[i, ["human_boundary", "reviewer_id"]] = [str(int(ids[int(gap)] != ids[int(gap) + 1])), TAG]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    q.to_csv(a.out, index=False)
    print(f"wrote {len(q)} SIMULATED labels to {a.out}")


if __name__ == "__main__":
    main()
