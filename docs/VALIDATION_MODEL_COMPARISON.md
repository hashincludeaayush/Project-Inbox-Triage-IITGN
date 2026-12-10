# Common Validation Model Comparison
**Project:** Indian Digital Bank Support Inbox Triage  
**Owner:** Harsh — Data & Evaluation  
**Evaluation stage:** Common validation comparison  
**Date:** 10 December 2026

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
All figures below were independently reproduced using `client/accept.py score`.

| Metric | Keyword | TF-IDF + LR | Mean Embedding | BiLSTM |
|---|---:|---:|---:|---:|
| Validation messages | 2,095 | 2,095 | 2,095 | 2,095 |
| Auto-routed | 1,522 | 1,531 | 1,590 | 1,623 |
| Coverage | 72.65% | 73.08% | 75.89% | 77.47% |
| Misroutes | 352 | 15 | 21 | 20 |
| Misroute rate | 23.13% | 0.98% | 1.32% | 1.23% |
| Fraud wrong-queue | 58 | 0 | 1 | 6 |
| OOS auto-routed | 2 | 5 | 9 | 2 |
| Human-handled | 573 | 564 | 505 | 472 |
| Cost per 1,000 | ₹65,373 | ₹3,517 | ₹4,248 | ₹8,813 |
| Validation guide checks passed | 2/5 | 5/5 | 5/5 | 4/5 |

## 4. Model operating points

| Model | Selected confidence threshold | Additional fraud rule |
|---|---|---|
| Keyword router | Not applicable | Not applicable |
| TF-IDF + Logistic Regression | 0.55 | Fraud threshold 0.45 |
| Mean Embedding | 0.80 | No additional fraud rule |
| BiLSTM | 0.90 | No additional fraud rule |

**Threshold evidence:**

- TF-IDF: `results/val/baseline_sweep.csv` on Nisha's PR branch. The 0.55 confidence and 0.45 fraud threshold row records all five terms passing.
- Mean Embedding: `results/neural/phase3/mean_embedding/phase3_config.json`.
- BiLSTM: `results/neural/phase3/bilstm/phase3_config.json`.

The neural configurations record `OUT_OF_SCOPE` routing to HUMAN.

## 5. Interpretation and findings

### 5.1 Keyword router
The keyword router provides 72.65% coverage but records 352 misroutes, 58 fraud wrong-queue cases, and a cost of ₹65,373 per 1,000 messages.

It is substantially weaker than the learned models on the common validation set. It remains useful as a simple baseline for comparison.

### 5.2 TF-IDF + Logistic Regression
TF-IDF + Logistic Regression records:

- The lowest misroute count: 15.
- No fraud wrong-queue cases.
- The lowest cost: ₹3,517 per 1,000.
- 73.08% coverage.

It passes all five validation guide checks and provides the strongest overall validation result in this comparison.

### 5.3 Mean Embedding
Mean Embedding records:

- 75.89% coverage.
- 21 misroutes.
- One fraud wrong-queue case.
- Nine OOS auto-routes.
- Cost of ₹4,248 per 1,000.

It offers higher coverage than TF-IDF while retaining low misrouting and cost. It passes all five validation guide checks.

### 5.4 BiLSTM
BiLSTM records the highest coverage at 77.47%, with 20 misroutes and a 1.23% misroute rate.

However, it records six fraud wrong-queue cases, compared with the validation guide limit of two. Its cost is also higher at ₹8,813 per 1,000.

It passes four of the five validation guide checks. Its fraud performance requires attention before it can be considered a preferred operating point.

## 6. Overall comparison
Based on the independently reproduced validation results:

1. **TF-IDF + Logistic Regression** has the strongest overall validation performance, with the lowest cost, fewest misroutes, and no fraud wrong-queue cases.
2. **Mean Embedding** is a credible alternative, providing higher coverage with one fraud wrong-queue case and relatively low cost.
3. **BiLSTM** provides the highest coverage but has a weaker fraud-safety result and higher cost.
4. **Keyword routing** is substantially weaker than the learned approaches and serves as the baseline.

This comparison does not by itself authorize a final model selection or deployment decision. The model owners and Product & Field Owner must complete the remaining review and integration work.

## 7. Reproducibility and provenance
The four model prediction files were retrieved from the respective model-owner PR branches and independently scored by Harsh against the canonical validation dataset (`data/splits/val.csv`) using `client/accept.py score`.

The scoring was performed using temporary copies outside the project directory. The reported metric counts and costs were reproduced at the time of comparison.

**Reproducibility limitation:** The temporary prediction copies and corresponding scorer output files were not committed to this PR. Therefore, the comparison records the results of an independent scoring exercise, but does not provide a self-contained, independently reproducible artifact package.

| Model | Original source | Prediction file |
|---|---|---|
| Keyword | Nisha's PR #9 | `results/val/keyword.csv` |
| TF-IDF + LR | Nisha's PR #9 | `results/val/baseline.csv` |
| Mean Embedding | Malav's PR #14 | `results/val/mean_embedding_predictions.csv` |
| BiLSTM | Malav's PR #14 | `results/val/bilstm_predictions.csv` |

For full reproducibility, the source commit SHA, prediction-file checksum, and corresponding official scorer output should be retained for each model.

The comparison must be regenerated if any model owner changes predictions, thresholds, or evaluation code.

## 8. Limitations and evaluation governance

- The comparison uses validation data only.
- The official scorer's acceptance limits are designed for frozen-test evaluation. Their results here are validation indicators, not frozen-test acceptance verdicts.
- The neural and baseline PRs remain subject to their respective reviews and corrections.
- No frozen-test evaluation is authorized by this comparison.
- The documented train/frozen-test overlap issue, including the conflicting-label pair, remains subject to TA/client clarification.
- Frozen-test evaluation must follow the approved v1 freeze and evaluation process.
- No canonical dataset or split was modified during this comparison.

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
