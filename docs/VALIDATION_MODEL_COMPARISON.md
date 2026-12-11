# Common Validation Model Comparison
**Project:** Indian Digital Bank Support Inbox Triage
**Owner:** Harsh — Data & Evaluation
**Evaluation stage:** Common validation comparison
**Document date:** 10 December 2026
**Fresh validation scoring date:** 11 December 2026

## 1. Purpose
This document compares the keyword router, TF-IDF + Logistic Regression, Mean Embedding, and BiLSTM using one common validation dataset and the official client scoring implementation.

The objective is to provide an evidence-based comparison of routing quality, fraud safety, out-of-scope handling, automation coverage, and operating cost.

This is a validation-stage comparison. It is not a frozen-test evaluation or final deployment approval.

## 2. Evaluation methodology

| Item | Common evaluation setup |
|---|---|
| Gold dataset | `data/splits/val.csv` |
| Validation messages | 2,095 |
| Banking77 messages | 1,995 |
| Out-of-scope messages | 100 |
| Fraud messages | 159 |
| Official scorer | `client/accept.py score` |
| Prediction matching | Message ID |
| Cost per ordinary misroute | ₹40 |
| Cost per human-handled message | ₹12 |
| Additional fraud-miss cost | ₹2,000 |

All four prediction files were obtained from the respective PR branches and independently scored against the same canonical validation file.

The official scorer requires one prediction per validation ID, with an `id` and `queue` column. It accepts the seven supported queues and `HUMAN`.

### Metric definitions

- **Coverage:** Percentage of messages automatically routed rather than sent to HUMAN.
- **Misroutes:** Automatically routed messages whose predicted queue differs from the gold queue.
- **Misroute rate:** Misroutes divided by auto-routed messages.
- **Fraud wrong-queue:** Gold FRAUD messages predicted to a non-FRAUD queue. Predictions of HUMAN are not counted as fraud misses.
- **OOS auto-routed:** Out-of-scope messages not sent to HUMAN.
- **Cost per 1,000:** Calculated using the official scorer's cost model.


## 3. Common validation results

All four prediction files were freshly scored on 11 December 2026 using the official `client/accept.py score` implementation against the same canonical validation dataset.

| Metric | Keyword | TF-IDF + LR | Mean Embedding | BiLSTM |
|---|---:|---:|---:|---:|
| Validation messages | 2,095 | 2,095 | 2,095 | 2,095 |
| Auto-routed | 1,522 | 1,554 | 1,590 | 1,623 |
| Coverage | 72.65% | 74.18% | 75.89% | 77.47% |
| Misroutes | 352 | 16 | 21 | 20 |
| Misroute rate | 23.13% | 1.03% | 1.32% | 1.23% |
| Fraud wrong-queue | 58 | 0 | 1 | 6 |
| OOS auto-routed | 2 | 5 | 9 | 2 |
| Human-handled | 573 | 541 | 505 | 472 |
| Cost per 1,000 | ₹65,372.79 | ₹3,404.30 | ₹4,248.21 | ₹8,813.37 |
| Validation guide checks passed | 2/5 | 5/5 | 5/5 | 4/5 |

The corresponding fresh official scorer outputs are retained in `results/val/reproducibility/`.

These acceptance checks are validation indicators only. They are not frozen-test acceptance verdicts.


## 4. Model operating points

| Model | Selected confidence threshold | Additional fraud rule |
|---|---|---|
| Keyword router | Not applicable | Not applicable |
| TF-IDF + Logistic Regression | 0.54 | Fraud threshold 0.42 |
| Mean Embedding | 0.80 | No additional fraud rule |
| BiLSTM | 0.90 | No additional fraud rule |

**Threshold evidence:**

- TF-IDF: Retained configuration and scoring evidence at commit `fbc2e48` supports a confidence threshold of 0.54 and fraud threshold of 0.42. The retained result records 1,554 auto-routed messages, 16 misroutes, zero fraud wrong-queue predictions, five OOS auto-routes, and cost of ₹3,404.30 per 1,000 messages. The separate 0.55 / 0.45 comparison result has not been reconciled to a retained prediction artifact and is not treated as the same evaluation.
- Mean Embedding: `results/neural/phase3/mean_embedding/phase3_config.json`.
- BiLSTM: `results/neural/phase3/bilstm/phase3_config.json`.

The neural configurations record `OUT_OF_SCOPE` routing to HUMAN.


## 5. Interpretation and findings

### 5.1 Keyword router

The keyword router provides 72.65% coverage but records 352 misroutes, 58 fraud wrong-queue cases, and a cost of Rs 65,372.79 per 1,000 messages.

It is substantially weaker than the learned models on the common validation set. It remains useful as a simple baseline for comparison.

### 5.2 TF-IDF + Logistic Regression

TF-IDF + Logistic Regression records:

- 74.18% coverage.
- 16 misroutes, the lowest count among the four models.
- No fraud wrong-queue cases.
- Five OOS auto-routes.
- The lowest cost: Rs 3,404.30 per 1,000 messages.

It passes all five validation guide checks and provides the strongest overall validation result in this comparison.

### 5.3 Mean Embedding

Mean Embedding records:

- 75.89% coverage.
- 21 misroutes.
- One fraud wrong-queue case.
- Nine OOS auto-routes.
- Cost of Rs 4,248.21 per 1,000 messages.

It offers higher coverage than TF-IDF while retaining relatively low misrouting and cost. It passes all five validation guide checks.

### 5.4 BiLSTM

BiLSTM records the highest coverage at 77.47%, with 20 misroutes and a 1.23% misroute rate.

However, it records six fraud wrong-queue cases, compared with the validation guide limit of two. Its cost is also higher at Rs 8,813.37 per 1,000 messages.

It passes four of the five validation guide checks. Its fraud performance requires attention before it can be considered a preferred operating point.



## 6. Overall comparison

Based on the fresh official scorer results on the common validation set:

1. **TF-IDF + Logistic Regression** has the strongest overall validation result: the lowest cost, fewest misroutes, no fraud wrong-queue cases, and all five validation guide checks passed.
2. **Mean Embedding** is a credible alternative, providing higher coverage than TF-IDF with one fraud wrong-queue case and relatively low cost. It also passes all five validation guide checks.
3. **BiLSTM** provides the highest coverage but has six fraud wrong-queue cases and higher cost. It passes four of the five validation guide checks.
4. **Keyword routing** is substantially weaker than the learned approaches and serves as the baseline.

This comparison does not by itself authorize a final model selection or deployment decision. The model owners and Product & Field Owner must complete the remaining review and integration work.



## 7. Reproducibility and provenance

The four prediction files currently tracked in the repository were freshly scored on 11 December 2026 against the canonical validation dataset (`data/splits/val.csv`) using the official scorer (`client/accept.py`).

The reproducibility package is retained in `results/val/reproducibility/`:

- `manifest.json` records the evaluation date, repository commit at evaluation, dataset and scorer checksums, prediction-file checksums, available Git provenance, scorer-output checksums, and the resulting metrics.
- `keyword_score.json`, `tfidf_lr_score.json`, `mean_embedding_score.json`, and `bilstm_score.json` contain the fresh official scorer outputs.

To repeat the scoring, run these commands from the repository root in PowerShell:

```powershell
python client/accept.py score --gold data/splits/val.csv --pred results/val/keyword.csv --out results/val/reproducibility/keyword_score.json

python client/accept.py score --gold data/splits/val.csv --pred results/val/baseline.csv --out results/val/reproducibility/tfidf_lr_score.json

python client/accept.py score --gold data/splits/val.csv --pred results/val/mean_embedding_predictions.csv --out results/val/reproducibility/mean_embedding_score.json

python client/accept.py score --gold data/splits/val.csv --pred results/val/bilstm_predictions.csv --out results/val/reproducibility/bilstm_score.json
```

### Provenance notes

- The manifest distinguishes the latest Git commit touching a prediction file from the commit value embedded in an existing scorer JSON. Neither field, by itself, establishes the original model training commit.
- The fresh scorer outputs were generated against the canonical validation dataset using the recorded scorer implementation.
- The checksums allow the retained dataset, scorer, prediction files, and scorer outputs to be checked for later changes.
- The comparison uses validation data only; no frozen-test data was used in this evaluation.
- If a prediction file, validation dataset, or scorer implementation changes, regenerate the relevant scorer output and update the manifest and comparison.


## 8. Limitations and evaluation governance

- This comparison uses the canonical validation dataset only.
- The official scorer's acceptance limits are designed for frozen-test evaluation. Results here are validation indicators, not frozen-test acceptance verdicts.
- The comparison does not authorize frozen-test evaluation.
- The documented train/frozen-test overlap issue, including the conflicting-label pair, remains subject to TA/client clarification and the approved evaluation protocol.
- Any eventual frozen-test evaluation must follow the approved v1 freeze and evaluation process, with the overlap limitation disclosed.
- No canonical dataset or split was modified during this comparison.
- The interim governance decisions recorded in `docs/DECISIONS.md` remain subject to retrospective review by the actual TA/client.

## 9. Data & Evaluation status

| Responsibility | Status |
|---|---|
| Canonical train/validation split | Completed |
| Dataset integrity and checksum audit | Completed |
| Validation leakage check | Passed |
| Duplicate and label audit | Completed |
| Reviewer agreement audit | Completed |
| Train/frozen-test overlap investigation | Completed; clarification pending |
| Common validation scoring | Completed |
| Four-model comparison | Completed |
| Threshold documentation | Completed from available artifacts |
| Provenance cleanup | Pending model-owner corrections |
| Frozen-test evaluation | Pending approval and overlap clarification |

**Current conclusion:** The common validation comparison is complete and supports TF-IDF + Logistic Regression as the strongest current validation result. Mean Embedding is a credible alternative. Final selection remains subject to outstanding PR reviews, provenance corrections, product integration, and the approved frozen-test evaluation process.
