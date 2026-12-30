"""Turn a review queue into one offline HTML page that a person can label in a browser.
  python -m capstone4.review_page --queue review_queue.csv --out review.html --limit 60
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PAGE = """<!doctype html><meta charset="utf-8"><title>Page boundary review</title>
<style>body{font:15px system-ui;margin:20px;max-width:1100px}pre{white-space:pre-wrap;border:1px solid #bbb;
padding:10px;flex:1;max-height:55vh;overflow:auto}.row{display:flex;gap:12px}button{font-size:15px;padding:8px 14px;margin:4px}</style>
<h2>Does a NEW visit start on page B?</h2>
<p>Your name or ID: <input id="who"> <span id="pos"></span></p>
<div class="row"><pre id="a"></pre><pre id="b"></pre></div>
<p><button id="y">1 = Yes, new visit</button><button id="n">0 = No, same visit</button>
<button id="s">s = Skip</button><button id="back">Back</button><button id="dl">Download my labels (CSV)</button></p>
<p>Keys: 1, 0, s. Page A is on the left. Download before closing the tab.</p>
<script>
const items = __DATA__; const ans = {}; let i = 0;
const $ = id => document.getElementById(id);
function show(){ const it = items[i]; $("a").textContent = it.page_A; $("b").textContent = it.page_B;
  $("pos").textContent = "item " + (i+1) + " of " + items.length + ", labelled " + Object.keys(ans).length
  + (it.item_id in ans ? " (your answer: " + ans[it.item_id] + ")" : ""); }
function mark(v){ if(!$("who").value.trim()){ alert("Enter your name first"); return; }
  if(v !== null) ans[items[i].item_id] = v; if(i < items.length-1) i++; show(); }
const q = s => '"' + String(s).replace(/"/g,'""') + '"';
function download(){ const who = $("who").value.trim();
  const rows = ["item_id,reviewer_role,page_A,page_B,human_boundary,reviewer_id,comment"].concat(items.map(it =>
    [it.item_id, it.reviewer_role, it.page_A, it.page_B, it.item_id in ans ? ans[it.item_id] : "",
     it.item_id in ans ? who : "", ""].map(q).join(",")));
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([rows.join("\\n")], {type:"text/csv"}));
  link.download = "reviews_" + who.replace(/[^A-Za-z0-9_-]/g,"_") + ".csv"; link.click(); }
$("y").onclick = () => mark("1"); $("n").onclick = () => mark("0"); $("s").onclick = () => mark(null);
$("back").onclick = () => { if(i) i--; show(); }; $("dl").onclick = download;
document.addEventListener("keydown", e => { if(e.target.id === "who") return;
  if(e.key === "1") mark("1"); if(e.key === "0") mark("0"); if(e.key === "s") mark(null); });
show();
</script>"""


def build(queue: Path, out: Path, limit: int = 60, seed: int = 0) -> int:
    q = pd.read_csv(queue, dtype=str, keep_default_na=False)
    q = q.sample(min(limit, len(q)), random_state=seed)        # same items for every reviewer
    items = q[["item_id", "reviewer_role", "page_A", "page_B"]].to_dict("records")
    data = json.dumps(items).replace("<", "\\u003c")           # page text can never close the script
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    return len(items)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=60)
    a = ap.parse_args(argv)
    print(f"wrote {build(a.queue, a.out, a.limit)} items to {a.out}")


if __name__ == "__main__":
    main()
