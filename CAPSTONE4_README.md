# Capstone 4: Accuracy Drift Prediction and Human-in-the-Loop

Keeps the Capstone 3 page-boundary model trustworthy after deployment.

**The question the model answers:** for each pair of consecutive pages, does a new visit start on the second page?
Capstone 4 asks, for every such answer: *how sure are we, is the input changing, and should a human look?*

## 1. Run it (about 8 minutes per seed on 2 CPU cores)

You need Python 3.11 or newer. Open a terminal in the unzipped `capstone4_project` folder.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
On a Mac, if xgboost fails to import, run `brew install libomp`.

```bash
python -m pytest -q                                   # 25 tests
python -m capstone4.run --quick --seed 1 --out results/quick   # smoke test; numbers are noisy
python -m capstone4.run --seed 42                     # full run
python -m capstone4.run --seed 2024
python -m capstone4.summarize                         # results table
```

A `--quick` run is expected to show some FAILs, because it trains on a fifth of the data.

Output is in `results/capstone4/seed42/`:

| File | What it shows |
|---|---|
| `report.json` | every target with PASS/FAIL, plus detail |
| `drift_and_estimation.png` | true against estimated accuracy, and the drift alarm |
| `stream.csv` | one row per production batch |
| `routing_decisions.csv` | decision and reviewer for each item |
| `review_queue.csv` | blind sheet for human reviewers |
| `bundle.pkl` | the frozen production system (only load files you created) |

### Adding it to your Capstone 3 repository
Copy `capstone4/`, both files in `tests/`, `DESIGN.md` and `CAPSTONE4_README.md` into the repository root.
Keep your existing `capstone3/` and `README.md`, and add `*.pkl` and `registry/` to `.gitignore` (bundle files are large).

## 2. Human review (this part needs real people)

**Human review (30 December 2026):** two reviewers labelled 60 items. They agreed on 83.3%, with Cohen's kappa 0.67 (target 0.70, **not met**). After the 10 disagreements were adjudicated, a model retrained with 59 human labels was **rejected** by the acceptance gate: accuracy on the drifted test set fell from 85.68% to 84.82%. The previous model (v001) stayed active.

The saved demonstration in `results/production_demo/` still uses `SIMULATED_ORACLE` labels.

1. Send `results/production_demo/scan_noise/review.html` to **two** people. It opens in any browser and works offline.
2. Each enters their name, labels the same 60 items without discussing them, and downloads a CSV.
3. Measure agreement:
```bash
python -m capstone4.agreement --a reviews_NAME1.csv --b reviews_NAME2.csv --out results/agreement
```
4. A third person (or both together) settles `disagreements.csv`: fill `human_boundary`, set `reviewer_id`,
   and add those rows to `agreed_labels.csv`. Report the kappa from *before* this step.
5. Gate, release and, if needed, roll back:
```bash
python -m capstone4.run --seed 42          # creates the bundle (skip if already done)
python -m capstone4.registry init --registry registry --bundle results/capstone4/seed42/bundle.pkl
python -m capstone4.registry candidate --registry registry --data results/production_demo/scan_noise/batch.jsonl --reviews results/agreement/agreed_labels.csv --holdout results/production_demo/scan_noise/holdout.jsonl
python -m capstone4.registry promote --registry registry --version v002     # only works if 'accepted'
python -m capstone4.registry rollback --registry registry --reason "drill"
python -m capstone4.registry status --registry registry
```
At least 50 labels are required. A rejected candidate is a valid result: report the reason it prints.
Reviewers can also use the terminal: `python -m capstone4.review --queue ... --reviewer NAME`.

## 3. Score a new batch
```bash
python -m capstone4.score --registry registry --data your_batch.jsonl --out results/batch1
```
The JSONL has one `{"doc_id": ..., "pages": [...]}` per line. Each decision records `model_version`.
The full demonstration (simulated labels) is `python -m capstone4.demo --bundle results/capstone4/seed42/bundle.pkl`;
its saved output is in `results/production_demo/` and `results/logs/production_demo.txt`.

## 4. How it works

| Step | File | Plain explanation |
|---|---|---|
| Base model | `capstone3/` | Capstone 3 XGBoost boundary model and validator (copied unchanged; TF-IDF embeddings) |
| Visit validator | `validator.py` | Capstone 3 flags become inputs to the error predictor and routing |
| Calibration and conformal | `calibrate.py` | honest probabilities, and {boundary} / {no boundary} / both |
| Signals | `signals.py` | model disagreement, unknown words, unfamiliar content |
| Drift | `drift.py` | feature PSI, score PSI, unknown words, embedding MMD per batch |
| Accuracy without labels | `estimate.py` | 1 minus the mean predicted error |
| Error predictor | `errors.py`, `pipeline.py` | predicts where the boundary model is wrong |
| Policy | `routing.py`, `policy_tuning.py` | review the riskiest 20%; cap the risk of what is auto-accepted |
| Release | `registry.py`, `agreement.py` | versions, acceptance gate, rollback, reviewer kappa |

Policy per batch: unreadable page -> `reject_rescan`; highest error risk up to 20% -> `review`; the rest are
auto-accepted safest first while the conformal set has one label and the mean predicted error stays under the
cap; others -> `reject_deferred`. A validator-flagged item above the cap is never auto-accepted. The caps are
chosen on development data (stable, mild noise, scan noise), never on the test batches.

## 5. Measured results (synthetic data)

Seeds 31, 77 and 909 are new: they were run once, after the last change to the model and policy code.

| Metric | Target | seed 31 | seed 77 | seed 909 | seed 42 | seed 2024 |
|---|---|---|---|---|---|---|
| ECE | <= 0.05 | 0.007 | 0.008 | 0.006 | 0.009 | 0.008 |
| AURC gain over raw confidence | > 0 | 0.0019 | 0.0022 | 0.0024 | 0.0015 | 0.0021 |
| Batches to detect drift | <= 2 | 1 | 1 | 1 | 1 | 1 |
| False alarm rate | <= 0.05 | 0.025 | 0.000 | 0.025 | 0.000 | 0.000 |
| Accuracy-estimate MAE, worst scenario (points) | <= 3 | 2.33 | 1.29 | 1.36 | 2.14 | 1.00 |
| Error predictor AUROC | >= 0.85 | 0.943 | 0.955 | 0.955 | 0.953 | 0.945 |
| Auto-accepted error, ideal top-20% review | <= 1% | 0.35% | 0.21% | 0.08% | 0.30% | 0.39% |
| **Actual policy, stable** | <= 1% | 0.23% | 0.21% | 0.28% | 0.21% | 0.25% |
| **Actual policy, scan noise** | <= 1% | 0.46% | 0.35% | 0.38% | 0.09% | 0.32% |
| **Actual policy, new document types** | <= 1% | 0.12% | 0.07% | 0.24% | 0.04% | 0.25% |
| Review yield against random | >= 3x | 4.5x | 4.7x | 4.9x | 4.6x | 4.5x |

All targets pass on these five seeds. The one-sided 95% upper bound of the policy error is at most 0.8%.

**Share auto-accepted** (the price of that safety):

| Scenario | range over the five seeds |
|---|---|
| Stable | 69-76% |
| New document types | 45-56% |
| Scan noise | 10-20% |

**Effect of the Capstone 3 validator** (error predictor AUROC, without -> with): it improved all 15
seed-and-scenario comparisons, for example 0.911 -> 0.945 on stable data for seed 2024.

## 6. What you should say honestly
**All data is synthetic.** Human reviewer agreement was 0.67 (below the 0.70 target); the saved demo reviews are simulated.
- **Scan noise is mostly handled by not automating.** Only 10-20% is auto-accepted and 60-70% is deferred,
  on top of the 20% reviewed. That needs a staffed manual fallback.
- **1% is met per scenario, not guaranteed for every batch.** One of 50 scan-noise batches reached 1.11%.
- **The risk cap is tuned using simulated scan noise**, so it assumes future noise resembles the simulation.
- **Design changes followed earlier failures** (seeds 123 and 2024), which is why new seeds are reported.
- **Drift detection looks easy here** because synthetic text is very clean. Rebuild limits from real history.
**Retraining gains are modest.** In the human-label trial, the retrained model was rejected.
