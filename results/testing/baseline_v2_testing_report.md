# TF-IDF + Logistic Regression diagnostic evaluation

**Scope:** Additional labelled testing-set diagnostic only. This is not the bank's official frozen-test evaluation.

## Dataset

- Input: `data/testing_set.csv`.
- Rows evaluated: 850.
- Ground truth queue labels were validated against `client/intent_to_queue.csv`.

## Model and inference configuration

- Architecture: `TF-IDF + Logistic Regression`.
- Joblib bundle: `models/baseline_v2.joblib`.
- Bundle SHA256: `e25f4b1ab7662fe17641de4c9c0b49f3b951f4e20b9e2fda676f8c9c8fc94797`.
- TF-IDF vocabulary size: 8839.
- Logistic Regression classes: 78.
- Selected threshold: 0.54.
- Selected fraud threshold: 0.42.
- V2 OOS override: True.

## Classification results

| Metric | Intent | Queue |
|---|---:|---:|
| Accuracy | 0.6976 | 0.8659 |
| Macro precision | 0.7281 | 0.8706 |
| Macro recall | 0.6986 | 0.8458 |
| Macro F1 | 0.6905 | 0.8549 |

## Routing and business cost

| Measure | Result |
|---|---:|
| Total messages | 850 |
| Auto-routed | 439 (51.65%) |
| Sent to HUMAN | 411 |
| Misroutes among auto-routed | 11 (2.51%) |
| Fraud routed to wrong non-fraud queue | 1 |
| OOS automatically routed | 1 |
| Cost per 1,000 messages | Rs 8,672.94 |

## Exact-text overlap audit

- Unique normalized testing messages: 850 / 850.
- Testing rows overlapping any checked dataset: 0 (0.00%).

## Safeguards

- No retraining, threshold selection, or frozen-test scoring was performed.
- The joblib bundle was loaded read-only and checked before and after inference.
- The testing pipeline does not modify the saved vectorizer or classifier.

## Generated artifacts

- `results/testing/baseline_v2_testing_predictions.csv`
- `results/testing/baseline_v2_testing_metrics.json`
- `results/testing/baseline_v2_testing_report.md`
- `results/testing/baseline_v2_testing_confusion_matrix.png`
- `results/testing/baseline_v2_testing_per_intent.csv`
- `results/testing/baseline_v2_testing_per_queue.csv`
