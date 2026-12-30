"""Drift, routing, review and retraining on a very small trained bundle (about a minute)."""
import json
import pickle

import numpy as np
import pandas as pd
import pytest

from capstone3 import synth
from capstone4 import registry, review_page
from capstone4.agreement import compare
from capstone4.policy_tuning import wilson_upper
from capstone4.apply_reviews import load_reviews
from capstone4.config import C4Config
from capstone4.data import HOLDOUT_FOLDS, make_docs, make_type_docs
from capstone4.loop import retrain
from capstone4.pipeline import build
from capstone4.review import review
from capstone4.routing import apply_policy, reviewer_for, write_queue


@pytest.fixture(scope="module")
def bundle():
    cfg = C4Config(seed=3).quick()
    cfg.n_train, cfg.n_error, cfg.n_error_noisy, cfg.n_holdout = 100, 100, 60, 60
    cfg.n_dev = 80
    return build(cfg, log=lambda *_: None)


@pytest.fixture(scope="module")
def scored(bundle):
    docs = make_docs(40, 77, "new_doc_types")
    return docs, bundle.score(docs)


@pytest.mark.parametrize("scenario", ["scan_noise", "new_doc_types"])
def test_drift_is_flagged(bundle, scenario):
    assert bundle.drift.check(make_docs(40, 55, scenario))["alarm"]


def test_stable_batches_rarely_alarm(bundle):
    alarms = [bundle.drift.check(make_docs(40, 200 + i))["alarm"] for i in range(10)]
    assert sum(alarms) <= 2          # loose: the tiny fixture has a tiny baseline


def _frame(n):
    return pd.DataFrame({"oov_max": 0.0, "unknown_title_next": 0, "novelty_max": 0.0,
                         "ens_disagree": 0.0, "ambiguous": False}, index=range(n))


def test_risk_cap_defers_risky_items_and_keeps_average_under_cap():
    p_err = np.linspace(0, 0.3, 100)
    sets = np.tile([True, False], (100, 1))
    out = apply_policy(_frame(100), p_err, sets, 0.2, 0.6, risk_cap=0.01)
    auto = out.decision == "auto_accept"
    assert out.p_error[auto].mean() <= 0.01
    assert (out.decision == "review").sum() == 20
    assert (out.decision == "reject_deferred").any()


def test_reviewer_roles():
    df = _frame(4)
    df.loc[0, "oov_max"] = 0.5
    df.loc[1, ["unknown_title_next", "novelty_max"]] = [1, 0.9]
    df.loc[2, "ens_disagree"] = 0.6
    assert list(reviewer_for(df)) == ["scan_quality_specialist", "clinical_coder",
                                      "senior_adjudicator", "general_reviewer"]


def test_alarm_tightens_the_policy(bundle, scored):
    _, res = scored
    routed = res["routed"]
    auto = routed[routed.decision == "auto_accept"]
    assert res["drift"]["alarm"]
    assert len(auto) == 0 or auto.p_error.mean() <= bundle.cfg.risk_cap_alarm + 1e-9


def test_manual_review_then_retrain(bundle, scored, tmp_path):
    docs, res = scored
    queue = tmp_path / "queue.csv"
    write_queue(res["routed"], docs, queue)
    answers = iter(["maybe", "1", "0", "s", "1", "q"])   # "maybe" is asked again
    assert review(queue, "tester", ask=lambda _: next(answers), show=lambda *_: None) == 3
    labeled = load_reviews(queue, docs, bundle.emb)
    assert len(labeled) == 3 and sorted(labeled.label) == [0, 1, 1]
    assert labeled.attrs["reviewers"] == ["tester"]
    model, cal = retrain(bundle, labeled)
    assert model is not bundle.model
    assert np.isfinite(cal.predict(model.predict_table(labeled))).all()


@pytest.mark.parametrize("label,who,message", [("", "x", "no filled"), ("2", "x", "must be 0 or 1"),
                                              ("1", "", "reviewer_id")])
def test_bad_review_files_are_refused(bundle, scored, tmp_path, label, who, message):
    docs, res = scored
    queue = tmp_path / "queue.csv"
    write_queue(res["routed"], docs, queue)
    q = pd.read_csv(queue, dtype=str, keep_default_na=False)
    q.loc[0, ["human_boundary", "reviewer_id"]] = [label, who]
    q.to_csv(queue, index=False)
    with pytest.raises(SystemExit, match=message):
        load_reviews(queue, docs, bundle.emb)


def test_unseen_type_simulation_never_uses_the_test_types():
    hidden = {t for fold in HOLDOUT_FOLDS for t in fold}
    text = " ".join(p for fold in HOLDOUT_FOLDS for d in make_type_docs(5, 1, fold) for p in d["pages"])
    assert hidden <= set(synth.DOC_TYPES)
    assert "PHARMACY" not in text and "PRIOR AUTHORIZATION" not in text


def test_validator_features_reach_the_error_model(bundle, scored):
    _, res = scored
    assert {"v_wrong_max", "v_flag", "v_inside_visit"} <= set(res["routed"].columns)
    assert "v_wrong_max" in bundle.errors.columns


def test_validator_veto_blocks_auto_accept():
    df = _frame(100)
    df["v_flag"] = [1] + [0] * 99
    p_err = np.zeros(100)
    p_err[0] = 0.05
    p_err[1:21] = 0.5          # fill the review budget with riskier items
    out = apply_policy(df, p_err, np.tile([True, False], (100, 1)), 0.2, 0.6, risk_cap=0.01)
    assert out.decision.iloc[0] == "reject_deferred"


def test_risk_caps_were_chosen_on_development_data(bundle):
    assert 0 < bundle.cap_alarm <= 0.01 and 0 < bundle.cap_normal <= 0.01
    assert set(bundle.assets["dev"]) == {"stable", "mild_noise", "scan_noise"}


def test_wilson_bound_is_above_the_observed_rate():
    assert wilson_upper(5, 1000) > 0.005
    assert wilson_upper(0, 0) == 1.0


def _metrics(acc=0.9, ece=0.02, err=0.005):
    return {"frozen_stable": {"accuracy": acc, "ece": ece, "policy_auto_error": err}}


def test_gate_accepts_and_rejects():
    ok = _metrics()
    assert registry.gate(ok, ok, 100, False, False) == []
    assert registry.gate(ok, ok, 100, True, False)            # simulated labels
    assert registry.gate(ok, ok, 10, False, False)            # too few labels
    assert registry.gate(ok, _metrics(acc=0.85), 100, False, False)
    assert registry.gate(ok, _metrics(err=0.02), 100, False, False)


def test_versions_promote_rollback_and_detect_tampering(bundle, tmp_path):
    path = tmp_path / "bundle.pkl"
    path.write_bytes(pickle.dumps(bundle))
    root = tmp_path / "reg"
    registry.init(root, path)
    state = registry.read(root)
    state["versions"]["v002"] = {**state["versions"]["v001"], "parent": "v001", "status": "rejected"}
    (root / "registry.json").write_text(json.dumps(state))
    with pytest.raises(SystemExit, match="only 'accepted'"):
        registry.promote(root, "v002")
    state["versions"]["v002"]["status"] = "accepted"
    (root / "registry.json").write_text(json.dumps(state))
    registry.promote(root, "v002")
    assert registry.read(root)["active"] == "v002"
    assert registry.rollback(root, "test") == "v001"
    assert registry.read(root)["versions"]["v002"]["status"] == "rolled_back"
    with open(root / "v001.pkl", "ab") as f:
        f.write(b"x")
    with pytest.raises(SystemExit, match="hash"):
        registry.load(root)


def _labels(path, ids, values, who):
    pd.DataFrame({"item_id": ids, "human_boundary": values, "reviewer_id": who}).to_csv(path, index=False)


def test_reviewer_agreement(tmp_path):
    ids = [f"1:{i}" for i in range(10)]
    _labels(tmp_path / "a.csv", ids, [1, 0] * 5, "r1")
    _labels(tmp_path / "b.csv", ids, [1, 0] * 4 + [0, 0], "r2")
    report, diff, agreed = compare(tmp_path / "a.csv", tmp_path / "b.csv")
    assert report["disagreements"] == 1 and len(diff) == 1 and len(agreed) == 9
    assert 0.7 < report["cohen_kappa"] < 1
    with pytest.raises(SystemExit, match="same reviewer"):
        compare(tmp_path / "a.csv", tmp_path / "a.csv")


def test_reviewer_agreement_missing_file_has_actionable_error(tmp_path):
    with pytest.raises(SystemExit, match="review file not found"):
        compare(tmp_path / "missing.csv", tmp_path / "other.csv")


def test_review_page_cannot_be_broken_by_page_text(tmp_path):
    queue = tmp_path / "q.csv"
    pd.DataFrame([{"item_id": "1:0", "reviewer_role": "x", "page_A": "</script><b>",
                   "page_B": "ok"}]).to_csv(queue, index=False)
    review_page.build(queue, tmp_path / "r.html")
    assert (tmp_path / "r.html").read_text().count("</script>") == 1
