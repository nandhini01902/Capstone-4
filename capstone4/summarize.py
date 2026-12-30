"""Table across seeds:  python -m capstone4.summarize results/capstone4"""
import json
import sys
from pathlib import Path


def main(root="results/capstone4"):
    reps = [json.loads(p.read_text()) for p in sorted(Path(root).glob("seed*/report.json"))]
    if not reps:
        raise SystemExit(f"no report.json under {root}/seed*/")
    print("| Metric | Target | " + " | ".join(f"seed {r['seed']}" for r in reps) + " |")
    print("|---" * (len(reps) + 2) + "|")
    for k in reps[0]["targets"]:
        cells = [f"{r['targets'][k]['value']:.4f} {'PASS' if r['targets'][k]['pass'] else 'FAIL'}" for r in reps]
        print(f"| {k} | {reps[0]['targets'][k]['target']} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(*sys.argv[1:2])
