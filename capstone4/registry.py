"""Model versions, acceptance gate, promotion and rollback.

  python -m capstone4.registry init      --registry registry --bundle .../bundle.pkl
  python -m capstone4.registry candidate --registry registry --data batch.jsonl --reviews filled.csv --holdout holdout.jsonl
  python -m capstone4.registry promote   --registry registry --version v002
  python -m capstone4.registry rollback  --registry registry --reason "why"
  python -m capstone4.registry status    --registry registry
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from capstone3 import synth
from capstone3.features import build_pair_table

from .apply_reviews import load_reviews
from .data import make_docs
from .loop import accuracy, retrain
from .pipeline import fit_trust_layer
from .signals import error_target
from .simulate_reviews import TAG

MIN_LABELS = 50
TOLERANCE = 0.002       # accuracy may not fall by more than 0.2 points on any frozen set


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(root: Path) -> dict:
    return json.loads((root / "registry.json").read_text())


def _write(root: Path, reg: dict) -> None:
    tmp = root / "registry.tmp"
    tmp.write_text(json.dumps(reg, indent=2))
    tmp.replace(root / "registry.json")


def load(root: Path, version: str | None = None):
    """Load a version, refusing a file whose hash no longer matches the record."""
    reg = read(root)
    version = version or reg["active"]
    rec = reg["versions"][version]
    path = root / rec["file"]
    if _sha(path) != rec["sha256"]:
        raise SystemExit(f"{version}: file hash differs from the registry; not loading it")
    with open(path, "rb") as f:
        return pickle.load(f)


def _save(root: Path, reg: dict, bundle, record: dict) -> None:
    path = root / f"{bundle.version}.pkl"
    with open(path, "wb") as f:
        pickle.dump(bundle, f)
    reg["versions"][bundle.version] = {"file": path.name, "sha256": _sha(path), "created": _now(), **record}


def init(root: Path, bundle_path: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    if (root / "registry.json").exists():
        raise SystemExit("registry already exists")
    with open(bundle_path, "rb") as f:
        b = pickle.load(f)
    b.version = "v001"
    synth.save_jsonl(make_docs(300, b.cfg.seed * 1000 + 901), root / "frozen_stable.jsonl")
    reg = {"active": "v001", "versions": {}, "history": [{"time": _now(), "action": "init", "version": "v001"}]}
    _save(root, reg, b, {"parent": None, "status": "active"})
    _write(root, reg)


def evaluate(bundle, docs) -> dict:
    """Accuracy, calibration and ACTUAL policy error on a labeled set, batch by batch."""
    out = accuracy(bundle.model, bundle.calibrator, build_pair_table(docs, bundle.emb))
    err = n = total = 0
    for i in range(0, len(docs), bundle.cfg.batch_docs):
        r = bundle.score(docs[i:i + bundle.cfg.batch_docs])["routed"]
        auto = (r["decision"] == "auto_accept").values
        err, n, total = err + int(error_target(r)[auto].sum()), n + int(auto.sum()), total + len(r)
    out.update(policy_auto_error=err / max(n, 1), auto_accept_share=n / max(total, 1))
    return out


def gate(old: dict, new: dict, n_labels: int, simulated: bool, allow_simulated: bool) -> list[str]:
    """Returns the reasons to reject; an empty list means accept."""
    why = []
    if simulated and not allow_simulated:
        why.append("labels are SIMULATED; production promotion needs human labels")
    if n_labels < MIN_LABELS:
        why.append(f"only {n_labels} labels; at least {MIN_LABELS} are required")
    for name in new:
        o, c = old[name], new[name]
        if c["accuracy"] < o["accuracy"] - TOLERANCE:
            why.append(f"{name}: accuracy fell {o['accuracy']:.4f} -> {c['accuracy']:.4f}")
        if c["ece"] > max(0.05, o["ece"]):
            why.append(f"{name}: ECE {c['ece']:.4f} too high")
        if c["policy_auto_error"] > 0.01:
            why.append(f"{name}: policy error {c['policy_auto_error']:.4f} above 1%")
    return why


def candidate(root: Path, data: Path, reviews: Path, holdout: Path, allow_simulated=False,
              log=print) -> dict:
    reg = read(root)
    old = load(root)
    labeled = load_reviews(reviews, synth.load_jsonl(data), old.emb)
    simulated = TAG in labeled.attrs["reviewers"]
    new = copy.copy(old)
    new.version = f"v{len(reg['versions']) + 1:03d}"
    new.model, new.calibrator = retrain(old, labeled)
    new.train_table = pd.concat([old.train_table] + [labeled] * 3, ignore_index=True)
    fit_trust_layer(new, log)
    sets = {"frozen_stable": synth.load_jsonl(root / "frozen_stable.jsonl"),
            "drift_holdout": synth.load_jsonl(holdout)}
    m_old = {k: evaluate(old, v) for k, v in sets.items()}
    m_new = {k: evaluate(new, v) for k, v in sets.items()}
    why = gate(m_old, m_new, len(labeled), simulated, allow_simulated)
    record = {"parent": old.version, "status": "rejected" if why else "accepted",
              "n_labels": len(labeled), "reviewers": labeled.attrs["reviewers"],
              "label_source": "SIMULATED (not human)" if simulated else "supplied by reviewers",
              "metrics": {"parent": m_old, "candidate": m_new}, "rejected_because": why}
    _save(root, reg, new, record)
    reg["history"].append({"time": _now(), "action": record["status"], "version": new.version,
                           "reason": "; ".join(why)})
    _write(root, reg)
    return {"version": new.version, **record}


def promote(root: Path, version: str) -> None:
    reg = read(root)
    rec = reg["versions"][version]
    if rec["status"] != "accepted":
        raise SystemExit(f"{version} is '{rec['status']}'; only 'accepted' candidates can be promoted")
    if rec["parent"] != reg["active"]:
        raise SystemExit(f"{version} was compared with {rec['parent']}, not the active {reg['active']}")
    reg["versions"][reg["active"]]["status"] = "retired"
    reg["active"], rec["status"] = version, "active"
    reg["history"].append({"time": _now(), "action": "promote", "version": version})
    _write(root, reg)


def rollback(root: Path, reason: str) -> str:
    reg = read(root)
    current = reg["versions"][reg["active"]]
    previous = current["parent"]
    if previous is None:
        raise SystemExit("nothing to roll back to")
    current["status"] = "rolled_back"
    reg["versions"][previous]["status"] = "active"
    reg["active"] = previous
    reg["history"].append({"time": _now(), "action": "rollback", "version": previous, "reason": reason})
    _write(root, reg)
    return previous


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["init", "candidate", "promote", "rollback", "status"])
    ap.add_argument("--registry", type=Path, required=True, help="only use a registry you created")
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--reviews", type=Path)
    ap.add_argument("--holdout", type=Path, help="labeled JSONL from the drifted source")
    ap.add_argument("--version")
    ap.add_argument("--reason", default="not given")
    ap.add_argument("--allow-simulated", action="store_true", help="demo only")
    a = ap.parse_args(argv)
    if a.command == "init":
        init(a.registry, a.bundle)
    elif a.command == "candidate":
        r = candidate(a.registry, a.data, a.reviews, a.holdout, a.allow_simulated)
        print(json.dumps(r, indent=2))
    elif a.command == "promote":
        promote(a.registry, a.version)
    elif a.command == "rollback":
        rollback(a.registry, a.reason)
    reg = read(a.registry)
    print("active:", reg["active"], {k: v["status"] for k, v in reg["versions"].items()})


if __name__ == "__main__":
    main()
