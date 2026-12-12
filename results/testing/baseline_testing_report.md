# TF-IDF + Logistic Regression diagnostic evaluation

**Scope:** Additional labelled testing-set diagnostic only. This is not the bank's official frozen-test evaluation.

## Dataset

- Input: `data/testing_set.csv`.
- Rows evaluated: 850.
- Ground truth queue labels were validated against `client/intent_to_queue.csv`.

## Model and inference configuration

- Architecture: `TF-IDF + Logistic Regression`.
- Joblib bundle: `models/baseline_v1.joblib`.
- Bundle SHA256: `501b0ee9afc0e5f9b39d1d7f10347a7bd99de5f7bb728c658163930ac999e260`.
- TF-IDF vocabulary size: 8763.
- Logistic Regression classes: 77.
- Selected threshold: 0.44.
- Selected fraud threshold: 0.42.
- V2 OOS override: False.

## Classification results

| Metric | Intent | Queue |
|---|---:|---:|
| Accuracy | 0.6318 | 0.8035 |
| Macro precision | 0.6767 | 0.7094 |
| Macro recall | 0.6885 | 0.7606 |
| Macro F1 | 0.6588 | 0.7318 |

## Routing and business cost

| Measure | Result |
|---|---:|
| Total messages | 850 |
| Auto-routed | 569 (66.94%) |
| Sent to HUMAN | 281 |
| Misroutes among auto-routed | 23 (4.04%) |
| Fraud routed to wrong non-fraud queue | 3 |
| OOS automatically routed | 4 |
| Cost per 1,000 messages | Rs 12,108.24 |

## Exact-text overlap audit

- Unique normalized testing messages: 850 / 850.
- Testing rows overlapping any checked dataset: 0 (0.00%).

## Safeguards

- No retraining, threshold selection, or frozen-test scoring was performed.
- The joblib bundle was loaded read-only and checked before and after inference.
- The testing pipeline does not modify the saved vectorizer or classifier.

## Generated artifacts

- `results/testing/baseline_testing_predictions.csv`
- `results/testing/baseline_testing_metrics.json`
- `results/testing/baseline_testing_report.md`
- `results/testing/baseline_testing_confusion_matrix.png`
- `results/testing/baseline_testing_per_intent.csv`
- `results/testing/baseline_testing_per_queue.csv`
