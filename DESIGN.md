# End-to-end design: medical record processing across the capstones

## 1. Flow

```
scanned records
   |
   v
[Capstone 1: intake]  ->  [Capstone 2: de-identify]  ->  pages of text
                                                           |
                                                           v
                                 [Capstone 3: split into visits + validate]
                                                           |
                                                           v
                  [Capstone 4: calibrate, detect drift, estimate accuracy, route]
                        |                |                     |
                   auto-accept        review            reject / rescan
                        |                |
                        v                v
                  downstream use   human labels -> retrain -> gated release
                        ^
                        '---- re-identification (Capstone 2 key, authorised users only)
```

## 2. Stages, hand-offs and quality gates

| Stage | Input -> output | Gate to pass before the next stage | Evidence |
|---|---|---|---|
| 1. Intake | source records -> page text and images | *Proposed:* every file has a `doc_id`, ordered pages, non-empty text or an image | **no Capstone 1 results available** |
| 2. De-identification | pages -> pseudonymised pages, separate key | section 2.1 | **no Capstone 2 results available** |
| 3. Boundaries and validation | pseudonymised pages -> visit ranges, validator flags | section 2.2 | measured, synthetic |
| 4. Trust layer | scores and pages -> decisions, review queue | section 2.3 | measured, synthetic |

The Capstone 1 row is a proposal for the hand-off, not a description of the Capstone 1 project.

### 2.1 Capstone 2 gates (targets only)

| Metric | Target | Measured |
|---|---|---|
| PHI recall, overall and per category | >= 0.99 | not available |
| Precision / F2 | >= 0.90 / >= 0.97 | not available |
| Image residual PHI | 0 | not available |
| Pseudonym consistency / round trip | 100% / 100% | not available |
| k-anonymity / linkage risk | >= 5 / <= 1% | not available |
| Utility loss | <= 2 F1 points | not available |

Until these are measured and pass, real records must not flow into stages 3 and 4.

### 2.2 Capstone 3 results

Source: `FINAL_REPORT.md` in the Capstone 3 repository (nandhini01902/capstone-3_). 1,500 synthetic documents,
300 held out. These were not re-run for this document.

| Metric | Target | XGBoost | Cross-encoder |
|---|---|---|---|
| Boundary F1, exact | >= 0.90 | 0.953 | 0.960 |
| Boundary F1, +/-1 page | >= 0.95 | 0.956 | 0.962 |
| Pk | <= 0.10 | 0.048 | 0.042 |
| WindowDiff | <= 0.12 | 0.067 | 0.059 |
| Pairwise F1 | >= 0.92 | 0.925 | 0.928 |
| ARI | >= 0.90 | 0.922 | 0.926 |
| Visit exact match | >= 0.80 | 0.880 | 0.888 |

| Validator metric | Target | Ollama-judge run | Cross-encoder run (heuristic judge) |
|---|---|---|---|
| Error catch rate | >= 0.85 | 0.871 | 0.881 |
| False flag rate | <= 0.10 | **0.159, not met** | 0.080 |
| Judge-human kappa | >= 0.70 | **-0.041, not met** | **-0.007, not met** |

The kappa values use simulated reviewers, and no independent human review is recorded in that report.
Capstone 4 reuses the XGBoost model design but retrains it with TF-IDF embeddings, so its scores differ.

### 2.3 Capstone 4 gates

| Gate | Limit |
|---|---|
| Calibration error (ECE) | <= 0.05 |
| Drift detection / false alarms | <= 2 batches / <= 5% |
| Accuracy-estimate error | <= 3 points |
| Error predictor AUROC | >= 0.85 |
| Auto-accepted error, actual policy, each scenario | <= 1% |
| Review yield against random | >= 3x |
| Two-reviewer agreement | Cohen's kappa >= 0.70 |
| Model promotion | section 6 |

Measured values are in section 4 of `CAPSTONE4_README.md`. Reviewer agreement has **not** been measured.

## 3. Interface rules between stages

- De-identification runs first, so later models, logs and review sheets see no direct identifiers.
- Capstone 3 compares patient, MRN, provider and dates across pages. Pseudonyms must therefore be identical
  on every page of a file, and date shifting must use one offset per patient.
- A change in the de-identifier is itself a drift source. Re-baseline the detectors after any upgrade.
- Every record carries `doc_id`, model version, probability, error risk, decision and reviewer ID.

## 4. Capstone 4 decisions

- **Unit of decision:** one gap between two pages. A reviewer sees two pages, not the whole file.
- **Capstone 3 validator:** the MetaValidator (rule checks, cross-model agreement, ensemble disagreement,
  span consistency) is cross-fitted and scores each predicted visit. Its score and flag feed the error
  predictor. A flagged item above the risk cap is never auto-accepted and, if reviewed, goes to a senior.
  The LLM judge is not used (Capstone 3 dropped it for low calibration AUC).
- **Review budget:** 20% per batch, ranked by predicted error. Unreadable pages go to rescan.
- **Risk caps:** items are auto-accepted safest first while their mean predicted error stays under a cap.
  Two caps (normal and drift alarm) are chosen on development data as the largest value whose one-sided
  95% upper bound on auto-accepted error is within 1%. The rest are deferred.
- **Cost:** under heavy scan noise most items are deferred. They need a staffed manual fallback.

## 5. Operating runbook

| Signal | Action |
|---|---|
| No alarm | normal cap |
| Alarm, cause `text_oov` | open sample pages: bad scans (rescan) or new vocabulary (collect labels) |
| Alarm, cause `emb_mmd` or `feature_psi` | look for a new document source; collect labels for it |
| Estimated accuracy below 95% for 2 batches | stop auto-accept for that source; review more; retrain |
| Deferred share rising | add reviewers; work the deferred queue by hand |
| Error found in audit after a release | `registry rollback --reason "..."` |

## 6. Retraining, release and rollback

1. Two reviewers label the same sample; `capstone4.agreement` reports kappa; a third person settles
   disagreements. Add a random audit sample, because routed items are biased toward hard cases.
2. `registry candidate` retrains and rebuilds calibrator, conformal sets, error predictor, drift baseline
   and risk caps.
3. **Acceptance gate**, on a frozen stable set and a drifted holdout: at least 50 human labels; accuracy not
   more than 0.2 points lower; ECE not above the larger of 0.05 and the old value; actual auto-accepted
   error <= 1%. Simulated labels are refused unless a demo flag is given.
4. `registry promote` activates an accepted candidate only if it was compared with the active version.
5. `registry rollback` restores the parent version and records the reason.
6. **Version tracking:** `registry.json` holds version, parent, SHA-256, time, label source, reviewers,
   metrics and history. A file whose hash changed is not loaded. Each routing decision carries
   `model_version`.

## 7. Risks and limits

- Results come from synthetic data; no claim about clinical accuracy.
- Frozen and holdout sets in this prototype are synthetic; use human-labelled sets in production.
- Routed retraining can over-weight unusual cases.
- A registry on a local disk is not tamper-proof; production needs access control and an audit log.
- Bundles are pickle files: load only ones produced by your own pipeline.
- Real records need approval, encryption and an audit log before use.
