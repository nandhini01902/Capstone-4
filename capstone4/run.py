"""Run the whole capstone:  python -m capstone4.run --seed 42 --out results/seed42"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .calibrate import ece
from .config import TARGETS, C4Config
from .data import SCENARIOS, make_docs
from .errors import COLUMNS, ErrorPredictor
from .evaluate import at_budget, aurc, error_auroc
from .policy_tuning import wilson_upper
from .validator import VALIDATOR_COLUMNS
from .loop import compare
from .pipeline import build
from .routing import write_queue
from .signals import error_target


def passed(value, target, direction) -> bool:
    return value <= target if direction == "<=" else value >= target if direction == ">=" else value > target


def policy_metrics(routed, wrong) -> dict:
    """What the ACTUAL routing decisions did (not the idealised top-20% cut)."""
    dec = routed["decision"].values
    auto = dec == "auto_accept"
    return {"auto_accept_share": float(auto.mean()), "review_share": float((dec == "review").mean()),
            "deferred_share": float((dec == "reject_deferred").mean()),
            "rescan_share": float((dec == "reject_rescan").mean()),
            "auto_accepted": int(auto.sum()), "auto_errors": int(wrong[auto].sum())}


def run(cfg: C4Config, out: Path, log=print) -> dict:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    b = build(cfg, log)
    s = cfg.seed * 1000
    mk = lambda n, k, sc="stable": make_docs(n, s + k, sc, cfg.difficulty, start_id=k * 100000)

    log("evaluating on the untouched stable test set")
    test_docs = mk(cfg.n_test, 20)
    r = b.score(test_docs)
    df, p_err = r["routed"], r["p_err"]
    wrong, y = error_target(df), df["label"].values
    budget = at_budget(p_err, wrong, cfg.budget)
    sets = b.conformal.predict_sets(df["p"].values)
    a_model = aurc(p_err, wrong)
    a_base = aurc(1 - np.maximum(df["p_raw"], 1 - df["p_raw"]).values, wrong)
    a_rand = float(wrong.mean())
    auto = df["decision"] == "auto_accept"

    log("ablation: with and without the Capstone 3 validator")
    base_cols = [c for c in COLUMNS if c not in VALIDATOR_COLUMNS]
    without = ErrorPredictor().fit(pd.concat([b.table(b.assets["error"])] + b.assets["unseen_tables"],
                                             ignore_index=True), cfg.seed, base_cols)
    ablation = {}
    for name, docs in (("stable", test_docs), ("scan_noise", mk(cfg.n_test, 40, "scan_noise")),
                       ("new_doc_types", mk(cfg.n_test, 41, "new_doc_types"))):
        d = b.table(docs)
        w = error_target(d)
        ablation[name] = {"auroc_with_validator": error_auroc(b.errors.predict(d), w),
                          "auroc_without_validator": error_auroc(without.predict(d), w),
                          "flag_share": float(d["v_flag"].mean()),
                          "error_rate_flagged": float(w[d["v_flag"] == 1].mean()) if d["v_flag"].any() else 0.0,
                          "error_rate_not_flagged": float(w[d["v_flag"] == 0].mean())}

    log("streaming batches: stable and drifted")
    batches, stream_rows = [], []
    plan = [("stable", i) for i in range(cfg.stable_batches)] + \
           [(sc, i) for sc in SCENARIOS[1:] for i in range(cfg.drift_batches)]
    for j, (sc, i) in enumerate(plan):
        docs = mk(cfg.batch_docs, 100 + j, sc)
        res = b.score(docs)
        d, pe = res["routed"], res["p_err"]
        w = error_target(d)
        true = float(1 - w.mean())
        stream_rows.append({"scenario": sc, "batch": i + 1, "true_accuracy": true,
                            "estimated_accuracy": res["estimated_accuracy"],
                            **{f"est_{k}": v for k, v in b.estimator.all(d, pe).items()},
                            "error_pts": abs(res["estimated_accuracy"] - true) * 100,
                            "error_auroc": error_auroc(pe, w),
                            **{f"budget_{k}": v for k, v in at_budget(pe, w, cfg.budget).items()},
                            **policy_metrics(d, w),
                            **res["drift"]})
    stream = pd.DataFrame(stream_rows)
    stream.to_csv(out / "stream.csv", index=False)

    g = stream.groupby("scenario")[["auto_errors", "auto_accepted"]].sum()
    policy_error = (g["auto_errors"] / g["auto_accepted"].clip(lower=1)).to_dict()
    upper = {k: wilson_upper(int(g.loc[k, "auto_errors"]), int(g.loc[k, "auto_accepted"])) for k in g.index}
    batch_rate = stream["auto_errors"] / stream["auto_accepted"].clip(lower=1)
    worst_batch = batch_rate.groupby(stream["scenario"]).max().to_dict()
    over = (batch_rate > 0.01).groupby(stream["scenario"]).sum().astype(int).to_dict()
    shares = stream.groupby("scenario")[["auto_accept_share", "review_share", "deferred_share",
                                         "rescan_share"]].mean().to_dict("index")
    far = float(stream.loc[stream.scenario == "stable", "alarm"].mean())
    delay = {}
    for sc in SCENARIOS[1:]:
        a = stream.loc[stream.scenario == sc, "alarm"].values
        delay[sc] = int(np.argmax(a)) + 1 if a.any() else 99

    log("human-in-the-loop: retraining with reviewed labels")
    loop = {}
    for k, sc in ((300, "scan_noise"), (301, "new_doc_types")):
        docs = mk(cfg.batch_docs * 2, k, sc)
        routed = b.score(docs)["routed"]
        loop[sc] = compare(b, routed, mk(cfg.n_test, k + 10, sc), cfg.seed)
        if sc == "new_doc_types":
            write_queue(routed, docs, out / "review_queue.csv")
            routed.to_csv(out / "routing_decisions.csv", index=False,
                          columns=["doc_id", "gap", "p", "p_error", "v_flag", "decision", "reviewer"])
            bundle_loop = (routed, k + 10, sc)

    values = {
        "ece": ece(df["p"].values, y),
        "aurc_gain_vs_baseline": a_base - a_model,
        "detect_batches_worst": max(delay.values()),
        "false_alarm_rate": far,
        "acc_estimate_mae_pts": float(stream.groupby("scenario")["error_pts"].mean().max()),
        "error_auroc": error_auroc(p_err, wrong),
        "auto_error_at_budget": budget["auto_error"],
        "review_yield_x_random": budget["yield_x_random"],
        "policy_auto_error_worst_scenario": max(policy_error.values()),
    }
    report = {
        "seed": cfg.seed,
        "targets": {k: {"value": v, "target": TARGETS[k][0], "pass": bool(passed(v, *TARGETS[k]))}
                    for k, v in values.items()},
        "detail": {
            "test_accuracy": float(1 - wrong.mean()),
            "test_decisions": int(len(df)),
            "calibrator": b.calibrator.method,
            "ece_before_calibration": ece(df["p_raw"].values, y),
            "conformal": b.conformal.coverage(sets, y),
            "aurc": {"error_predictor": a_model, "raw_confidence": a_base, "random": a_rand},
            "errors_caught_at_budget": budget["errors_caught"],
            "policy_shares": df["decision"].value_counts(normalize=True).to_dict(),
            "policy_auto_accept_error": float(wrong[auto].mean()) if auto.any() else 0.0,
            "estimator": b.estimator.method,
            "mae_by_scenario": stream.groupby("scenario")["error_pts"].mean().to_dict(),
            "accuracy_by_scenario": stream.groupby("scenario")["true_accuracy"].mean().to_dict(),
            "auto_error_by_scenario": stream.groupby("scenario")["budget_auto_error"].mean().to_dict(),
            "detect_batches": delay,
            "policy_error_by_scenario": policy_error,
            "policy_error_upper95_by_scenario": upper,
            "policy_worst_single_batch": worst_batch,
            "policy_batches_over_1pct": over,
            "risk_caps": {"normal": b.cap_normal, "alarm": b.cap_alarm, "selection": b.cap_log},
            "validator_ablation": ablation,
            "policy_shares_by_scenario": shares,
            "retraining": loop,
        },
        "data": "synthetic; reviewer labels in the retraining loop come from the generator, not humans",
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    _plot(stream, out / "drift_and_estimation.png")
    b.holdout_spec = bundle_loop[1:]
    with open(out / "bundle.pkl", "wb") as f:
        pickle.dump(b, f)
    log(format_report(report))
    return report


def _plot(stream, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, c) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    x = np.arange(len(stream))
    a.plot(x, stream["true_accuracy"], "k-", label="true accuracy")
    a.plot(x, stream["estimated_accuracy"], "C1--", label="estimated (no labels)")
    a.set_ylabel("accuracy")
    a.legend()
    c.plot(x, stream["score"].clip(lower=0.1), "C0.-")
    c.axhline(stream["limit"].iloc[0], color="C3", ls=":", label="alarm limit")
    c.set_yscale("log")
    c.set_ylabel("drift score (log)")
    c.set_xlabel("batch")
    c.legend()
    for sc, g in stream.groupby("scenario", sort=False):
        a.text(g.index[0], stream["true_accuracy"].min(), sc, fontsize=8)
        if g.index[0]:
            for ax in (a, c):
                ax.axvline(g.index[0] - 0.5, color="grey", lw=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def format_report(rep) -> str:
    lines = [f"\nseed {rep['seed']}", f"{'metric':34}{'value':>10}{'target':>10}  result"]
    for k, v in rep["targets"].items():
        lines.append(f"{k:34}{v['value']:>10.4f}{v['target']:>10}  {'PASS' if v['pass'] else 'FAIL'}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget", type=float, default=0.20)
    ap.add_argument("--quick", action="store_true", help="small smoke-test run")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    cfg = C4Config(seed=a.seed, budget=a.budget)
    if a.quick:
        cfg.quick()
    run(cfg, a.out or Path(f"results/capstone4/seed{a.seed}"))


if __name__ == "__main__":
    main()
