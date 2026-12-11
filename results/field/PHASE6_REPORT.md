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

## Interpretation and limitations

- Mean Embedding was selected among the neural candidates using validation
  evidence. The common cross-system validation comparison reports
  TF-IDF + Logistic Regression as its strongest overall validation result; the
  neural selection does not supersede that comparison or approve deployment.
- Validation coverage is 75.89%, with 21/1,590 misroutes (1.32%) and 1/159 fraud
  messages routed to the wrong queue. Field A and Field B have lower coverage
  and higher misroute and fraud-error rates, so validation performance does not
  establish generalisation to these field samples.
- Field B has only 40 messages, including 7 fraud messages. Its 40/40 reviewer
  agreement (kappa 1.00) does not establish objective label correctness or
  population representativeness; the 1/7 fraud error rate is especially
  uncertain.
- Field A and Field B are evaluation-only. They were not used for training,
  threshold selection, or model selection. No model or threshold change is
  justified by this report alone.
- This field evaluation is not a frozen-test evaluation and is not evidence of
  production readiness.

## Restrictions

- No training or fine-tuning was performed.
- Threshold 0.80 was not changed.
- Frozen-test labels and the frozen-test `test` scorer were not used.
- The official field `score` command was used for Field A and Field B.
