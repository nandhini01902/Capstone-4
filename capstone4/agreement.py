"""Compare two reviewers who labelled the same items.
  python -m capstone4.agreement --a reviewer1.csv --b reviewer2.csv --out results/agreement
Writes agreement.json, disagreements.csv and agreed_labels.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .simulate_reviews import TAG


def _read(path) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(
            f"{path}: review file not found; save the reviewer's downloaded CSV in the current folder "
            "and rerun"
        )
    q = pd.read_csv(path, dtype=str, keep_default_na=False)
    q = q[q["human_boundary"].isin(["0", "1"])]
    if q.empty or (q["reviewer_id"].str.strip() == "").any():
        raise SystemExit(f"{path}: needs filled labels (0/1), each with a reviewer_id")
    return q


def compare(path_a, path_b) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    a, b = _read(path_a), _read(path_b)
    who_a, who_b = set(a["reviewer_id"]), set(b["reviewer_id"])
    if who_a & who_b:
        raise SystemExit(f"the same reviewer is in both files: {sorted(who_a & who_b)}")
    m = a.merge(b[["item_id", "human_boundary", "reviewer_id"]], on="item_id", suffixes=("", "_b"))
    if m.empty:
        raise SystemExit("the two files share no labelled items")
    same = m["human_boundary"] == m["human_boundary_b"]
    both = pd.concat([m["human_boundary"], m["human_boundary_b"]]).nunique()
    kappa = float(cohen_kappa_score(m["human_boundary"], m["human_boundary_b"])) if both > 1 else None
    report = {"reviewers": sorted(who_a | who_b), "simulated": TAG in who_a | who_b,
              "items_in_both": int(len(m)), "percent_agreement": float(same.mean()),
              "cohen_kappa": kappa, "disagreements": int((~same).sum()),
              "kappa_target_0.70_met": bool(kappa is not None and kappa >= 0.70)}
    agreed = m[same].copy()
    agreed["reviewer_id"] = agreed["reviewer_id"] + "+" + agreed["reviewer_id_b"]
    return report, m[~same], agreed[a.columns]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    x = ap.parse_args(argv)
    report, diff, agreed = compare(x.a, x.b)
    x.out.mkdir(parents=True, exist_ok=True)
    (x.out / "agreement.json").write_text(json.dumps(report, indent=2))
    diff.to_csv(x.out / "disagreements.csv", index=False)
    agreed.to_csv(x.out / "agreed_labels.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
