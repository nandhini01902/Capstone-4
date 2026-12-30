"""Write a demo production batch:  python -m capstone4.make_batch --scenario new_doc_types --out data/batch.jsonl"""
import argparse
from pathlib import Path

from capstone3 import synth

from .data import SCENARIOS, make_docs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="new_doc_types", choices=SCENARIOS)
    ap.add_argument("--n-docs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("data/batch.jsonl"))
    a = ap.parse_args(argv)
    synth.save_jsonl(make_docs(a.n_docs, a.seed, a.scenario), a.out)
    print(f"wrote {a.n_docs} docs to {a.out}")


if __name__ == "__main__":
    main()
