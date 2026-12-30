"""Label a review queue by hand in the terminal. Progress is saved after every answer.
  python -m capstone4.review --queue results/batch1/review_queue.csv --reviewer YOUR_NAME --limit 40
Keys: 1 = a new visit starts on page B, 0 = same visit, s = skip, q = quit.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def review(queue: Path, reviewer: str, limit: int | None = None, ask=input, show=print) -> int:
    q = pd.read_csv(queue, dtype=str, keep_default_na=False)
    todo = [i for i in q.index if not q.at[i, "human_boundary"].strip()][:limit]
    done = 0
    for n, i in enumerate(todo, 1):
        show(f"\n===== item {n} of {len(todo)}  ({q.at[i, 'item_id']}) =====")
        show(f"----- PAGE A -----\n{q.at[i, 'page_A']}\n----- PAGE B -----\n{q.at[i, 'page_B']}")
        answer = ""
        while answer not in ("0", "1", "s", "q"):
            answer = ask("New visit on page B? [1 = yes, 0 = no, s = skip, q = quit] ").strip().lower()
        if answer == "q":
            break
        if answer == "s":
            continue
        q.loc[i, ["human_boundary", "reviewer_id"]] = [answer, reviewer]
        q.to_csv(queue, index=False)
        done += 1
    show(f"\nsaved {done} labels to {queue}")
    return done


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--reviewer", required=True, help="your name or ID (kept for the audit trail)")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    review(a.queue, a.reviewer, a.limit)


if __name__ == "__main__":
    main()
