import numpy as np
import pandas as pd

from capstone4.calibrate import Calibrator, MondrianConformal, ece
from capstone4.data import make_docs
from capstone4.evaluate import at_budget, aurc
from capstone4.routing import apply_policy


def test_ece_and_calibration_fix_overconfidence():
    rng = np.random.RandomState(0)
    p_true = rng.rand(6000)
    y = (rng.rand(6000) < p_true).astype(int)
    over = p_true ** 3 / (p_true ** 3 + (1 - p_true) ** 3)
    cal = Calibrator().fit(over[:3000], y[:3000])
    assert ece(cal.predict(over[3000:]), y[3000:]) < ece(over[3000:], y[3000:])


def test_conformal_covers_both_classes():
    rng = np.random.RandomState(1)
    p = rng.rand(20000)
    y = (rng.rand(20000) < p).astype(int)
    c = MondrianConformal().fit(p[:10000], y[:10000], 0.1)
    cov = c.coverage(c.predict_sets(p[10000:]), y[10000:])
    assert cov["boundary"] > 0.87 and cov["no_boundary"] > 0.87


def test_perfect_ranking_beats_random():
    wrong = np.array([1] * 5 + [0] * 95)
    assert at_budget(wrong.astype(float), wrong, 0.2)["auto_error"] == 0
    assert aurc(wrong.astype(float), wrong) < aurc(1.0 - wrong, wrong)


def test_policy_respects_budget_and_rejects_unreadable():
    df = pd.DataFrame({"oov_max": [0.9] + [0.0] * 99, "unknown_title_next": 0,
                       "novelty_max": 0.0, "ens_disagree": 0.0})
    sets = np.tile([True, False], (100, 1))
    out = apply_policy(df, np.linspace(1, 0, 100), sets, 0.2, 0.6)
    assert (out.decision == "review").sum() == 20
    assert out.decision.iloc[0] == "reject_rescan"


def test_new_doc_types_are_really_new():
    text = " ".join(p for d in make_docs(30, 0, "new_doc_types") for p in d["pages"])
    assert "PHARMACY" in text.upper() or "PHYSICAL" in text.upper()
