"""Full production workflow on two drifted batches, saved as evidence.
  python -m capstone4.demo --bundle results/capstone4/seed42/bundle.pkl --out results/production_demo
Review labels here are SIMULATED. For real review use `capstone4.review`.
"""
import argparse
from pathlib import Path

import json
import shutil

import pandas as pd

from . import make_batch, registry, review_page, score, simulate_reviews


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/production_demo"))
    a = ap.parse_args(argv)
    reg = a.out / "registry"
    if reg.exists():
        shutil.rmtree(reg)                      # this folder belongs to the demo
    registry.init(reg, a.bundle)
    for scenario in ("scan_noise", "new_doc_types"):
        d = a.out / scenario
        batch, holdout = str(d / "batch.jsonl"), str(d / "holdout.jsonl")
        make_batch.main(["--scenario", scenario, "--seed", "5", "--out", batch])
        make_batch.main(["--scenario", scenario, "--seed", "6001", "--n-docs", "300", "--out", holdout])
        score.main(["--registry", str(reg), "--data", batch, "--out", str(d)])
        simulate_reviews.main(["--queue", str(d / "review_queue.csv"), "--data", batch,
                               "--out", str(d / "reviews_SIMULATED.csv")])
        review_page.main(["--queue", str(d / "review_queue.csv"), "--out", str(d / "review.html")])

    d = a.out / "scan_noise"
    log = lambda *_: None  # noqa: E731
    args = (reg, d / "batch.jsonl")
    # 1) simulated labels are refused for production
    r1 = registry.candidate(*args, d / "reviews_SIMULATED.csv", d / "holdout.jsonl", log=log)
    # 2) same labels, explicitly allowed for this demonstration
    r2 = registry.candidate(*args, d / "reviews_SIMULATED.csv", d / "holdout.jsonl", allow_simulated=True, log=log)
    if r2["status"] == "accepted":
        registry.promote(reg, r2["version"])
        registry.rollback(reg, "rollback drill")
    # 3) deliberately corrupted labels must not get through
    q = pd.read_csv(d / "reviews_SIMULATED.csv", dtype=str, keep_default_na=False)
    q["human_boundary"] = q["human_boundary"].map({"0": "1", "1": "0"})
    q.to_csv(d / "reviews_CORRUPTED.csv", index=False)
    r3 = registry.candidate(*args, d / "reviews_CORRUPTED.csv", d / "holdout.jsonl", allow_simulated=True, log=log)
    state = registry.read(reg)
    for r in (r1, r2, r3):
        print(r["version"], r["status"], r["rejected_because"])
    print(json.dumps(state["history"], indent=2))


if __name__ == "__main__":
    main()
