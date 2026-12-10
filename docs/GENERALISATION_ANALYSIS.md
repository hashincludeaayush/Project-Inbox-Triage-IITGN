# Generalisation Analysis — Mean Embedding Neural Classifier

## 1. Executive Summary

The selected neural model is the **Mean Embedding** 78-class classifier, with
threshold **0.80** and checkpoint
`results/neural/phase2/mean_embedding/best_model.pt`. It is a routing classifier:
Banking77 intent probabilities are aggregated into seven bank queues, the
`OUT_OF_SCOPE` probability remains separate, and the system routes to `HUMAN`
when OOS wins or the highest aggregated queue confidence is below 0.80.

The model performs materially better on validation than on field data:

- Validation coverage is **75.89%** with **21/1,590 = 1.32%** routing
  misroutes.
- Field A coverage is **45.28%** with **23/163 = 14.11%** routing misroutes.
- Field B coverage is **40.00%** with **3/16 = 18.75%** routing misroutes.

Fraud routing also deteriorates outside validation:

- Validation fraud wrong queue: **1/159**.
- Field A fraud wrong queue: **16/90**.
- Field B fraud wrong queue: **1/7**.

The field evidence does not support an immediate model replacement or a threshold
change based on these results alone. It shows that the current model should not
be considered robust across field wording and fraud-related field messages. The
current evidence supports preserving the validation and field results as a
baseline and investigating evidence-backed improvements in a later cycle.

The selection scope is limited: Mean Embedding is the selected model among the
neural candidates, not a system-wide or deployment selection. The common
cross-system validation comparison (`docs/VALIDATION_MODEL_COMPARISON.md`)
separately reports TF-IDF + Logistic Regression as its strongest overall
result. Neither validation ranking establishes field safety or production
readiness.

## 2. Model and Evaluation Setup

The implementation uses:

- A 128-dimensional embedding layer.
- Masked mean pooling over valid message tokens.
- A linear output layer producing 78 logits.
- CrossEntropyLoss training and the 78-class label mapping.
- Aggregation of 77 Banking77 intent probabilities into:
  `FRAUD`, `CARDS`, `CHARGES`, `TRANSFERS`, `TOPUPS`, `ACCOUNT`, and `CASH`.
- A separate `OUT_OF_SCOPE` probability.
- HUMAN fallback when OOS wins or the highest queue probability is below 0.80.

The confidence saved in the field prediction files is the confidence of the
selected routing outcome: the highest aggregated queue probability or the OOS
probability, as determined by the existing routing function. It is not a measured
probability of routing correctness.

Intent classification and queue routing are separate evaluations:

- A wrong intent that remains within the gold queue may not be a queue misroute.
- A wrong intent in another queue is a routing misroute.
- HUMAN is not counted as an incorrect bank queue.
- A model can therefore have a lower intent accuracy while still preserving some
  queue-level routing accuracy.

Sources:

- `src/neural.py`
- `src/neural_config.py`
- `results/neural/phase2/mean_embedding/best_model.pt`
- `results/neural/phase3/mean_embedding/phase3_config.json`
- `results/field/neural_run_manifest.json`

The run manifest records checkpoint and dataset hashes, checkpoint settings,
class order, intent-to-queue mapping hash, exact field prediction and scorer
commands, Python/PyTorch versions, and available Git metadata.

Known traceability values:

- Model implementation commit: `3e81fdf4777156b6e9daa4d007fb4c9c44c7b3e7`.
- Existing field evaluation commit: `3e81fdf4777156b6e9daa4d007fb4c9c44c7b3e7`.
- Training commit: unknown / not recoverable.
- Training timestamp: unknown / not recoverable.
- Checkpoint SHA-256:
  `0b1538a3f0f52dae10ea426d141ee1523355808c7c273baef117199c07ed1037`.

These values distinguish the source implementation/evaluation commit from the
unrecoverable training provenance. They do not claim that the checkpoint was
trained by the current worktree.

## 3. Validation vs Field Performance

| Dataset | Size | Auto-routed | HUMAN | Coverage | Correct auto | Misroutes | Misroute rate | Fraud wrong queue | OOS auto-routed | Cost per 1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 2,095 | 1,590 | 505 | 75.89% | 1,569 | 21 | 21/1,590 = 1.32% | 1/159 = 0.63% | 9/100 = 9.00% | Rs 4,248.21 |
| Field A | 360 | 163 | 197 | 45.28% | 140 | 23 | 23/163 = 14.11% | 16/90 = 17.78% | 0/360, Field A is not an OOS-labelled source | Rs 98,011.11 |
| Field B | 40 | 16 | 24 | 40.00% | 13 | 3 | 3/16 = 18.75% | 1/7 = 14.29% | 1/5 = 20.00% | Rs 60,200.00 |

The validation and field datasets are separate evidence sources and must not be
merged.

Coverage falls by:

- 30.62 percentage points from validation to Field A.
- 35.89 percentage points from validation to Field B.

The misroute rate rises by:

- 12.79 percentage points from validation to Field A.
- 17.43 percentage points from validation to Field B.

Fraud wrong-queue routing rises from 1/159 on validation to 16/90 on Field A
and 1/7 on Field B. Field B is too small for a stable fraud-rate estimate.

Sources:

- `results/val/mean_embedding_predictions.json`
- `results/val/model_comparison.csv`
- `results/field/field_evaluation_summary.csv`
- `results/field/field_a_scores.json`
- `results/field/field_b_scores.json`

## 4. Queue-Level Generalisation Patterns

### Field A

The 23 Field A routing misroutes are concentrated in five gold-to-predicted
queue pairs:

| Gold queue | Predicted queue | Count |
|---|---|---:|
| FRAUD | ACCOUNT | 7 |
| FRAUD | CARDS | 5 |
| FRAUD | TRANSFERS | 4 |
| ACCOUNT | TRANSFERS | 5 |
| CARDS | ACCOUNT | 2 |

The pattern is concentrated rather than broadly distributed: all 23 misroutes
fall within these five pairs.

The resulting incorrect traffic at the receiving queues is:

- ACCOUNT receives 7 FRAUD misroutes and 2 CARDS misroutes.
- TRANSFERS receives 5 ACCOUNT misroutes and 4 FRAUD misroutes.
- CARDS receives 5 FRAUD misroutes.

The most important observed pattern is that account-locking, card-loss, and
transaction-bogus language from Field A is not consistently routed to FRAUD.
Examples include account freezing, lost-card reporting, and a transaction
described as bogus.

### Field B

Field B has only three misroutes:

| Gold queue | Predicted queue | Count |
|---|---|---:|
| ACCOUNT | TOPUPS | 1 |
| FRAUD | CASH | 1 |
| OUT_OF_SCOPE | CASH | 1 |

These are small-sample observations. The only firm recurring conclusion is that
the small sample has an FRAUD/CASH error and an OOS/CASH error, while the
Field A sample shows a much larger and more concentrated FRAUD-routing problem.

### Confidence and queue concentration

Field A has no predicted TOPUPS or CASH routes in the custom queue distribution.
This is an observed result, not evidence that those queues are fundamentally
unreachable. It reflects the present checkpoint, threshold and field sample.

Sources:

- `results/field/field_a_misroute_matrix.csv`
- `results/field/field_b_misroute_matrix.csv`
- `results/field/field_a_misroutes.csv`
- `results/field/field_b_misroutes.csv`
- `results/field/field_a_queue_distribution.csv`
- `results/field/field_b_queue_distribution.csv`

## 5. Fraud Routing Analysis

Fraud routing performance is materially weaker in the fields:

| Dataset | Fraud wrong queue | Fraud wrong-queue rate |
|---|---:|---:|
| Validation | 1/159 | 0.63% |
| Field A | 16/90 | 17.78% |
| Field B | 1/7 | 14.29% |

In Field A, the 16 wrong fraud routes are concentrated as:

- 7 to ACCOUNT.
- 5 to CARDS.
- 4 to TRANSFERS.

This includes clear account-locking and lost-card expressions. Sending these
messages to a non-FRAUD queue can delay fraud containment or card security
handling and expose the bank to the additional cost of an expensive missed
fraud event.

In Field B, the one fraud message about an unauthorized ATM withdrawal was
routed to CASH. This is also business-significant, although it is only one
example.

Field A and validation do not establish a direct frozen-test result. They show
that the model's validation-selected fraud routing does not generalise to Field
A and Field B.

Sources:

- `results/val/mean_embedding_predictions.json`
- `results/field/field_a_scores.json`
- `results/field/field_b_scores.json`
- `results/field/field_a_misroutes.csv`
- `results/field/field_b_misroutes.csv`
- `results/field/field_a_fraud_errors.csv`
- `results/field/field_b_fraud_errors.csv`
- `results/field/field_a_fraud_confusion_summary.csv`
- `results/field/field_b_fraud_confusion_summary.csv`

Field A fraud routing is concentrated:

- FRAUD to ACCOUNT: 7.
- FRAUD to CARDS: 5.
- FRAUD to TRANSFERS: 4.

All 16 Field A fraud wrong-queue decisions passed the 0.80 threshold. Several
wrong decisions had confidence above 0.90, including account-freezing examples
and "transaction is bogus" (A285). This is confirmed high-confidence wrong
routing, not an inference-time threshold failure.

The detailed fraud table records:

- Gold and predicted intent.
- Gold and predicted queue.
- Queue confidence.
- Aggregated FRAUD probability.
- Highest and second-highest queue probabilities.
- OOS probability.
- Threshold-passed status.
- Concise wording evidence.

Field B contains one fraud wrong-queue decision:

- B06, an Hinglish unauthorized ATM-withdrawal report, was routed to CASH.
- Its queue confidence was 0.968976.
- Its aggregated FRAUD probability was 0.002207.
- It passed 0.80.

Confirmed observations are supported by the row-level prediction and probability
tables. It is plausible that field vocabulary and domain shift contribute,
but the evidence does not establish which unobserved vocabulary item caused the
CONFUSION. There is no evidence of a mapping inconsistency in these rows:
the official intent-to-queue file maps the Banking77 fraud intents to FRAUD.

## 6. OOS and HUMAN Behaviour

The validation set contains 100 OOS messages; **9** were auto-routed.

Field A contains no gold OOS queue, so OOS auto-routing is not applicable.

Field B contains 5 OOS messages; **1** was auto-routed to CASH. The remaining
OOS messages were either routed within the permitted banks queues or handled
as non-OOS under the model's rule.

Human handoff coverage is substantial in the field evaluations:

- Field A: 197/360 HUMAN decisions, 54.72% human handoff.
- Field B: 24/40 HUMAN decisions, 60.00% human handoff.

At threshold 0.80, the routing code sends a message to HUMAN when:

- `OUT_OF_SCOPE` has the highest probability, or
- the highest aggregated banking queue probability is below 0.80.

This creates high human coverage but did not prevent:

- 23/163 Field A misroutes.
- 3/16 Field B misroutes.

It is therefore not evidence that 0.80 reliably separates unfamiliar messages
from supported banking requests.

## 7. Confidence Analysis

The available field and validation predictions allow separate summaries for
correct auto-routed, incorrect auto-routed, and HUMAN decisions.

| Dataset / group | Count | Mean | Median | Minimum | Maximum | P25 | P75 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation correct auto | 1,569 | 0.961244 | 0.985764 | 0.801319 | 1.000000 | 0.941047 | 0.997450 |
| Validation incorrect auto | 21 | 0.886973 | 0.878714 | 0.816884 | 0.987027 | 0.844154 | 0.927398 |
| Validation HUMAN | 505 | 0.566301 | 0.581443 | 0.211722 | 0.886181 | 0.446495 | 0.698513 |
| Field A correct auto | 140 | 0.923197 | 0.926735 | 0.805106 | 0.999743 | 0.877799 | 0.969363 |
| Field A incorrect auto | 23 | 0.877747 | 0.880902 | 0.801633 | 0.975437 | 0.828092 | 0.913264 |
| Field A HUMAN | 197 | 0.548042 | 0.546640 | 0.189697 | 0.798311 | 0.437253 | 0.679486 |
| Field B correct auto | 13 | 0.924066 | 0.943194 | 0.819848 | 0.995000 | 0.843682 | 0.982093 |
| Field B incorrect auto | 3 | 0.915679 | 0.956385 | 0.821677 | 0.968976 | 0.889031 | 0.962680 |
| Field B HUMAN | 24 | 0.499343 | 0.528564 | 0.240804 | 0.623648 | 0.342386 | 0.623648 |

Two observations follow from the artifact values:

- Incorrect Field A auto-routes can receive confidence from 0.801633 to
  0.975437, so the model sometimes makes a wrong field routing decision with
  high confidence.
- Field HUMAN decisions are lower on average than correct or incorrect
  auto-routes, but the threshold alone does not eliminate wrong queues.

The field confidence values are not evidence that confidence is calibrated.
They measure the existing model's aggregated queue or OOS confidence only.

Source:

- `results/val/mean_embedding_predictions.csv`
- `results/neural/phase3/mean_embedding/validation_probabilities.csv`
- `results/field/field_a_predictions.csv`
- `results/field/field_b_predictions.csv`
- `results/field/field_a_confidence_summary.csv`
- `results/field/field_b_confidence_summary.csv`

## 8. Intent-Level vs Queue-Level Errors

The Phase 5 diagnostic reconciliation reports:

- Correct intent predictions: 1,745/2,095.
- Incorrect intent predictions: 350/2,095.
- Correctly routed auto predictions: 1,569.
- Queue-level misroutes: 21.
- HUMAN decisions: 505.
- Intent-only errors with a correct auto-routed queue: 122.

The relation is not one-to-one:

- 122 intent-only errors remained in the correct queue and are not queue
  misroutes.
- An incorrect intent in a different queue can be a routing misroute.
- OOS-to-banking decisions are queue misroutes under the project definition.
- HUMAN is not an incorrect routing queue.

The project brief's R5 rule is represented locally by
`predicted_queue != gold_queue` among auto-routed messages. This source produced
21 genuine validation misroutes, not 30. The existing error sheet therefore
contains 21 unique rows and does not invent or duplicate examples.

Sources:

- `results/val/phase5_diagnostic_counts.csv`
- `results/val/phase5_r5_audit.md`
- `docs/ERROR_SHEET.csv`
- `client/accept.py`

## 9. Possible Causes of Generalisation Gap

The following are hypotheses, not proven explanations. They are separated from
observed field facts.

### Different vocabulary and expressions

**Observed:** Validation misroute rate is 1.32%; Field A is 14.11%; Field B is
18.75%.

**Potential support:** Field B contains Indian English and Hinglish phrases,
including the `ATM se ... but I was not at the ATM` fraud example and the
Hinglish weather/OOS example.

**Missing evidence:** A direct vocabulary-overlap audit between training,
validation and field text was not inspected as part of this report.

**Conclusion:** Plausible hypothesis, not confirmed cause.

### Different sentence structures or message lengths

**Observed:** Field examples include direct operational questions such as
"freeze my account" and "unlock my bank account."

**Potential support:** These formulations may differ from Banking77 phrasing
enough to expose routing ambiguity.

**Missing evidence:** A field-versus-training sentence-length and syntax
analysis was not available.

**Conclusion:** Hypothesis.

### Banking77-to-field source difference

**Observed:** Field A is an evaluation-only data source with 360 banking/card
messages. Field B is a 40-message real-writer sample.

**Potential support:** Banking77 and public field data sources may use different
wording and contexts.

**Missing evidence:** No controlled source-ablation or frozen-test comparison
was performed.

**Conclusion:** Plausible contributor, not proven.

### CLINC150-to-bank-queue mapping limitations in Field A

**Observed:** Field A is 360 messages with 90 gold FRAUD and a 17.78% fraud
wrong-queue rate.

**Potential support:** Field A is mapped or derived from a field source with
intent and queue concepts that may not fully align with Banking77.

**Missing evidence:** The report did not run a mapping-quality audit or inspect
every source label beyond the existing gold queue file.

**Conclusion:** Hypothesis until a label-quality review is approved.

### OOS distribution difference

**Observed:** Validation OOS auto-route is 9/100. Field B OOS auto-route is
1/5.

**Potential support:** Training has 100 OOS examples and field OOS sources may
have unfamiliar topics or unusual phrasing.

**Missing evidence:** Field B has only five OOS examples, and no controlled
vocabulary-distribution comparison is available.

**Conclusion:** A small-sample concern, not a confirmed generalisation cause.

### Confidence behaviour

**Observed:** Field incorrect auto-predictions can have high confidence. Field
A mean incorrect confidence is 0.877747 and Field B mean incorrect confidence
is 0.915679.

**Potential support:** Aggregated confidence is not calibrated to routing
correctness in these field sets.

**Missing evidence:** No calibration curve or reliability analysis was
inspected.

**Conclusion:** Strongly suggested by the field distributions, but calibration
was not formally measured.

## 10. Field B Reviewer Agreement

Field B contains 40 messages independently labelled by two reviewers:

- Matching labels: 40/40.
- Raw agreement: 100%.
- Cohen's kappa: 1.00.
- Disagreements: 0.

This establishes consistency between the two reviewer labels. It does not prove
that every gold queue label is objectively correct.

Source:

- `results/field/field_b_agreement.txt`
- `results/field/field_b_agreement.json`
- `client/accept.py agree --file data/field_b.csv`

## 11. Current Limitations

- Field A coverage is 45.28%, below the validation 75.89%.
- Field A misroute rate is 14.11%, above the validation 1.32%.
- Field B coverage is 40.00%, with a small 40-message sample.
- Field B misroute rate is 18.75%, with only 16 auto-routes.
- Fraud wrong-queue routing rises sharply to 16/90 on Field A.
- Field B contains only 7 fraud examples and 5 OOS examples.
- Field A contains no gold OOS examples.
- The project brief PDF was not present in the repository; this report relies on
  available Markdown, JSON, CSV and scorer artifacts.
- Confidence is not a demonstrated probability of correctness.
- A 30-row Phase 5 queue-misroute sheet could not be produced because only 21
  genuine routing misroutes existed in validation.
- No frozen-test result is included.

## 12. Improvement Areas for the Next Phase

No model or data change is implemented here.

### Fraud routing

Evidence:

- Field A 16/90 fraud wrong queue.
- Field B 1/7 fraud wrong queue.
- Concentration in FRAUD to ACCOUNT/CARDS/TRANSFERS for Field A.

Later investigation could examine fraud language coverage and whether a
reviewed, narrowly scoped safeguard is justified.

### FRAUD, ACCOUNT, CARDS and TRANSFERS confusion

Evidence:

- Field A has 7 FRAUD to ACCOUNT, 5 FRAUD to CARDS, 4 FRAUD to TRANSFERS,
  5 ACCOUNT to TRANSFERS and 2 CARDS to ACCOUNT.

Later work could inspect which text features distinguish these routes.

### OOS detection

Evidence:

- 9/100 validation OOS messages auto-routed.
- 1/5 Field B OOS messages auto-routed.

Later work could test OOS threshold or representation changes on validation
only; no field sample should be used for threshold selection.

### Confidence and threshold behaviour

Evidence:

- Wrong field predictions sometimes exceed 0.80 and can reach 0.975437 or
  0.968976.
- Field human coverage is 197/360 and 24/40.

Later work could perform calibration or threshold studies only on validation,
without using field samples to tune.

### Training vocabulary and expression coverage

Evidence:

- Field rates are much worse than validation.
- Field B includes Indian English and Hinglish.

Later work could compare vocabulary coverage and sentence patterns. It must
distinguish training coverage from the true effect of field domain shift.

### Field dataset and intent-to-queue quality

Evidence:

- Field A and Field B use separate sources and small or moderate labels.
- Field B reviewer agreement is perfect but does not prove objective correctness.

Later work could audit mapping and label quality without changing canonical
datasets during model development.

## 13. Final Conclusion

The Mean Embedding model performs its intended queue-routing task much better on
validation than on Field A and Field B. It has 75.89% validation coverage,
1.32% routing misroutes and 1/159 fraud wrong-queue routes. By comparison,
Field A reaches 45.28% coverage with 14.11% misroutes and 16/90 fraud wrong
routes. Field B reaches 40.00% coverage with 18.75% misroutes and 1/7 fraud
wrong routes.

The field results reveal fraud-routing and low-coverage problems that validation
did not expose. The most concerning observed pattern is incorrect FRAUD routing
in Field A, including routing 16 of 90 fraud messages to ACCOUNT, CARDS or
TRANSFERS. OOS and HIGH-confidence wrong predictions also show that the 0.80
threshold is not sufficient evidence of safe generalisation.

The current evidence does not justify changing the checkpoint or threshold
immediately. The validation and field evaluations should be preserved as baselines
for future improvements. Any later change should be evidence-backed, tested
against validation first, and kept outside frozen-test tuning.
