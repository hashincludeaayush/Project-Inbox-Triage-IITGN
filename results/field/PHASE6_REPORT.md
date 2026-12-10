# Phase 6 Field Sample Evaluation

## Model

- Architecture: Mean Embedding
- Threshold: 0.80
- Checkpoint: results/neural/phase2/mean_embedding/best_model.pt
- Output classes: 78

## Field A

- Size: 360
- Auto-routed: 163
- HUMAN: 197
- Coverage: 45.28%
- Misroutes: 23
- Misroute rate: 14.11%
- Fraud wrong queue: 16
- Fraud error table: results/field/field_a_fraud_errors.csv
- Fraud confusion summary: results/field/field_a_fraud_confusion_summary.csv
- Cost metrics: from the official Field A JSON score

## Field B

- Size: 40
- Raw reviewer agreement: 100.00%
- Cohen's kappa: 1.00
- Disagreements: 0
- Auto-routed: 16
- HUMAN: 24
- Coverage: 40.00%
- Misroutes: 3
- Misroute rate: 18.75%
- Fraud wrong queue: 1
- Fraud error table: results/field/field_b_fraud_errors.csv
- Fraud confusion summary: results/field/field_b_fraud_confusion_summary.csv

## Restrictions

- No training or fine-tuning was performed.
- Threshold 0.80 was not changed.
- Frozen-test labels and the frozen-test `test` scorer were not used.
- The official field `score` command was used for Field A and Field B.
