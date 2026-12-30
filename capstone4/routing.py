"""Auto-accept / review / reject policy, reviewer routing and the review queue CSV."""
from __future__ import annotations

import numpy as np
import pandas as pd


def apply_policy(df, p_err, sets, budget: float, oov_reject: float,
                 risk_cap: float = 1.0) -> pd.DataFrame:
    """Per batch:
      reject      : page unreadable (rescan), or uncertain but the review budget is used up
      review      : highest predicted error first, at most `budget` of the batch
      auto_accept : everything else (conformal set has exactly one label), safest first,
                    for as long as the mean predicted error stays within `risk_cap`;
                    the rest are deferred
    """
    out = df.copy()
    n = len(out)
    out["p_error"] = p_err
    ambiguous = sets.sum(1) != 1
    out["ambiguous"] = ambiguous
    out["decision"] = "auto_accept"
    unreadable = out["oov_max"].values > oov_reject
    order = np.argsort(-p_err, kind="stable")
    chosen = [i for i in order if not unreadable[i]][: int(round(budget * n))]
    out.loc[out.index[unreadable], "decision"] = "reject_rescan"
    out.loc[out.index[ambiguous & ~unreadable], "decision"] = "reject_deferred"
    out.loc[out.index[chosen], "decision"] = "review"
    rest = np.flatnonzero((out["decision"] == "auto_accept").values)
    rest = rest[np.argsort(p_err[rest], kind="stable")]
    running = np.cumsum(p_err[rest]) / np.arange(1, len(rest) + 1)
    out.loc[out.index[rest[running > risk_cap]], "decision"] = "reject_deferred"
    if "v_flag" in out:    # Capstone 3 validator veto: a flagged visit needs very low risk
        veto = (out["v_flag"] == 1) & (out["p_error"] > risk_cap) & (out["decision"] == "auto_accept")
        out.loc[veto, "decision"] = "reject_deferred"
    out["reviewer"] = np.where(out["decision"] == "review", reviewer_for(out), "")
    return out


def reviewer_for(df) -> np.ndarray:
    """Send each item to the person best placed to judge it."""
    scan = df["oov_max"] > df.attrs.get("oov_scan", 0.25)
    new_type = (df["unknown_title_next"] == 1) & (df["novelty_max"] > df.attrs.get("nov_new", 0.35))
    flagged = df["v_flag"] == 1 if "v_flag" in df else False
    hard = (df["ens_disagree"] > 0.25) | (df["ambiguous"]) | flagged
    return np.select([scan, new_type, hard],
                     ["scan_quality_specialist", "clinical_coder", "senior_adjudicator"],
                     "general_reviewer")


def write_queue(routed: pd.DataFrame, docs, path) -> int:
    """Blind CSV: the reviewer sees the two pages, never the model's answer.
    Fill `human_boundary` with 1 (new visit starts on page B) or 0 (same visit)."""
    pages = {str(d["doc_id"]): d["pages"] for d in docs}
    q = routed[routed["decision"] == "review"].sort_values("p_error", ascending=False)
    rows = [{"item_id": f"{r.doc_id}:{r.gap}", "reviewer_role": r.reviewer,
             "page_A": pages[str(r.doc_id)][r.gap], "page_B": pages[str(r.doc_id)][r.gap + 1],
             "human_boundary": "", "reviewer_id": "", "comment": ""} for r in q.itertuples()]
    pd.DataFrame(rows).to_csv(path, index=False)
    return len(rows)
