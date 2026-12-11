# Mean Embedding diagnostic evaluation

**Scope:** Additional labelled testing-set diagnostic only. This is not the bank's official frozen-test evaluation.

## Dataset

- Input: `data/testing_set.csv`.
- Rows evaluated: 850.
- Columns: `id`, `text`, `queue`, `intent`, `source`.
- IDs are unique; no blank text or invalid/mismatched labels were found.
- Ground truth contains 77 Banking77 intents (10 rows each) and 80 OUT_OF_SCOPE rows.
- The provided queue labels were checked against `client/intent_to_queue.csv`; OUT_OF_SCOPE maps to the OUT_OF_SCOPE evaluation label.

## Exact-text overlap audit

Normalization follows the model's preprocessing: lowercase, replace non-alphanumeric characters with spaces, collapse whitespace, and strip. This checks exact normalized duplicates, not semantically similar messages.

- Unique normalized testing messages: 850 / 850.
- Duplicate text groups within testing data: 0; excess duplicate rows: 0.
- Testing rows overlapping any checked dataset: 0 / 850 (0.00%).

| Compared dataset | Overlapping testing rows | Unique overlapping texts |
|---|---:|---:|
| training split (`data/splits/train.csv`) | 0 | 0 |
| effective neural training data (`data/neural/train.csv`) | 0 | 0 |
| OOS training data (`data/oos_train.csv`) | 0 | 0 |
| validation split (`data/splits/val.csv`) | 0 | 0 |
| OOS validation data (`data/oos_val.csv`) | 0 | 0 |
| frozen test (`data/frozen_test.csv`) | 0 | 0 |

No dataset message contents are reproduced in this report. Exact overlap checks are not a test of semantic similarity.

## Model and inference configuration

- Checkpoint: `models/neural_mean_embedding_v1.pt` (SHA256 `0b1538a3f0f52dae10ea426d141ee1523355808c7c273baef117199c07ed1037`).
- Architecture: MeanEmbeddingNet; output classes: 78.
- Vocabulary: embedded in the selected checkpoint; 2358 entries (canonical vocabulary SHA256 `c2b5d6f1085b0267cd430e7b91e43fbac788e78a0569f9f216099da622b190ba`).
- Saved training settings: `{"batch_size": 64, "best_epoch": 20, "best_validation_loss": 0.6907289028167725, "dropout": 0.2, "embedding_dim": 128, "epochs_requested": 20, "hidden_dim": 128, "learning_rate": 0.001, "loss_function": "CrossEntropyLoss", "max_length": 64, "num_output_classes": 78, "optimizer": "Adam", "patience": 3, "seed": 42, "stopped_epoch": 20, "threshold": 0.5}`.
- Inference sequence length: 64; unknown tokens use the saved `<UNK>` vocabulary index.
- Selected validation threshold: 0.8; threshold source: `src/neural_config.py` and the retained Phase 3 config.
- Routing policy: existing `src.predict.predict_message`; sum class probabilities by the saved official queue map, route OUT_OF_SCOPE to HUMAN, and send below-threshold predictions to HUMAN. No additional fraud rule is configured.
- Device: CPU, matching the existing predictor's `map_location="cpu"` behavior.
- Evaluation code commit: `ad6c6babba136a90110029a95b1f6f6e2e302431`; script SHA256 `1a25326d961a4820b447186d6a0e4a5b5a640f04f52f5ec604343e30db18cb0e`.

## Classification results

Intent-level metrics use the model's 78-class argmax output. The OUT_OF_SCOPE label is canonicalized to `OUT_OF_SCOPE` for metric calculation; the original input label is preserved in the prediction CSV.

| Metric | Value |
|---|---:|
| Intent accuracy | 0.6765 |
| Intent macro precision / recall / F1 | 0.6995 / 0.6968 / 0.6760 |
| Intent weighted precision / recall / F1 | 0.7199 / 0.6765 / 0.6706 |

Queue-level classification maps the top predicted intent through the official intent-to-queue mapping; OUT_OF_SCOPE is retained as a separate gold/prediction class. It is distinct from the final thresholded routing decision.

| Metric | Value |
|---|---:|
| Queue accuracy | 0.8400 |
| Queue macro precision / recall / F1 | 0.8418 / 0.8140 / 0.8154 |
| Queue weighted precision / recall / F1 | 0.8481 / 0.8400 / 0.8342 |

The saved confusion-matrix image is the queue-level matrix; both the 78-class intent matrix and the queue matrix are included in the JSON.

## Routing and business cost

| Measure | Result |
|---|---:|
| Total messages | 850 |
| Auto-routed | 523 / 850 (61.53%) |
| Sent to HUMAN | 327 |
| Misroutes among auto-routed | 12 / 523 (2.29%) |
| Fraud routed to wrong non-fraud queue | 1 / 60 |
| OOS automatically routed | 0 / 80 |
| Misroute cost | Rs 480.00 |
| HUMAN routing cost | Rs 3,924.00 |
| Additional missed-fraud cost | Rs 2,000.00 |
| Total estimated cost | Rs 6,404.00 |
| Cost per 1,000 messages | Rs 7,534.12 |

Fraud-missed follows `client/accept.py`: only gold FRAUD messages sent to a non-FRAUD queue are counted; HUMAN is not a missed-fraud route. OOS auto-routing counts as a misroute.

## Reference limits (diagnostic only)

**Diagnostic comparison only — not official frozen-test acceptance.** The denominators differ from the official frozen-test denominators; no official frozen-test PASS/FAIL is claimed.

| Metric | Observed | Scaled reference | Diagnostic comparison |
|---|---:|---:|---|
| Fraud routed to a wrong non-fraud queue | 1 / 60 (1.67%) | at most 1 / 60 (1.67%) | within reference limit |
| Out-of-scope messages automatically routed | 0 / 80 (0.00%) | at most 8 / 80 (10.00%) | within reference limit |
| Misroutes among auto-routed messages | 12 / 523 (2.29%) | at most 3.00% | within reference limit |
| Messages automatically routed | 523 / 850 (61.53%) | at least 70.00% | outside reference limit |
| Cost per 1,000 messages | Rs 7,534.12 / 1,000 | below Rs 12,000 / 1,000 | within reference limit |

## Limitations and safeguards

- This is an additional diagnostic dataset, not the bank's canonical frozen test.
- Exact normalized-text overlap checks do not detect semantic similarity.
- No training, fine-tuning, vocabulary construction, threshold selection, or model selection was performed.
- The checkpoint file hash was checked before and after inference; model state tensors were checked for mutation.
- No frozen-test predictions or scoring were run. The frozen-test file was read only for exact-text overlap counts.
- No changes were made to datasets, checkpoints, validation results, or the client scorer.

## Generated artifacts

- `results/testing/neural_testing_predictions.csv`
- `results/testing/neural_testing_metrics.json`
- `results/testing/neural_testing_report.md`
- `results/testing/neural_testing_confusion_matrix.png`
- `results/testing/neural_testing_per_intent.csv`
- `results/testing/neural_testing_per_queue.csv`
