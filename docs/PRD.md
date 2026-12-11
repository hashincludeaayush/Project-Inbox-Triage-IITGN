# Product requirements and field assessment: support inbox triage

**Owner:** Aayush (@hashincludeaayush), Product and Field Owner

**Version/date:** 3, 11 December 2026

**Status:** Evidence-backed product assessment; proposed internal margins still require team ratification. This is a teaching prototype, not a production banking system.

## T: Task and user journey

Route each support message to FRAUD, CARDS, CHARGES, TRANSFERS, TOPUPS, ACCOUNT, CASH, or HUMAN. Empty, out-of-scope, ambiguous, or unsafe messages should be handed to a person. The customer submits a message; triage checks fraud risk and scope; a clear, safe request goes to its queue, while uncertain cases go to HUMAN. The fraud desk acts on FRAUD messages, and operations monitors routing quality and cost.

The teaching cost model assigns Rs 12 per human-handled message, Rs 40 per misroute, and an additional Rs 2,000 per fraud message sent to a non-fraud queue. These are invented project figures, not bank or vendor data.

## R: Risks

| Wrong call | Customer/operations impact | Teaching cost model | Unmodelled impact |
|---|---|---|---|
| Fraud routed to a non-fraud queue | Fraud response may be delayed | Rs 40 + Rs 2,000 per missed fraud | Financial loss, distress, and trust |
| Ordinary cross-queue misroute | Delay and rework | Rs 40 per misroute | Repeat contact and service impact |
| Out-of-scope message auto-routed | Irrelevant response and wasted capacity | Rs 40 per misroute | Frustration and reputational impact |
| Clear banking message sent to HUMAN | Avoidable human workload and customer wait | Rs 12 per message | Wait time and staffing impact |

## I: Inputs and evidence limits

- The project uses Banking77, CLINC150, the supplied queue map, fixed train/validation splits, and small evaluation-only field samples. Sources and licences are recorded in `data/README.md`.
- The data audit records 20 normalized-text overlaps between training and frozen test: 19 with matching labels and one conflicting pair (`B77-03735` / `T0804`). The frozen-test file currently fails the scorer's expected-client-copy hash check on Windows CRLF checkouts. Actual TA/client authorization and a documented evaluation protocol are still required; frozen-test scoring remains on hold.
- Field A contains 360 messages and Field B 40. Field B labels match on all 40 examples (100% raw agreement, Cohen's kappa 1.00). Agreement measures reviewer consistency, not model correctness.
- Field samples are diagnostic and must not be used for training, threshold selection, or model tuning.

## Scope and non-goals

- In scope: compare routing quality and the teaching cost model; hand unsafe or uncertain input to HUMAN.
- Out of scope: live bank integration, real customer data, or taking account/card actions.
- This project does not establish production performance across Indian languages, bank products, or representative customer traffic.

## Success measures

The client limits and the tighter internal margins are distinct. The internal margins below were proposed for validation but have not been team-ratified.

| Measure | Client acceptance limit | Proposed internal validation guide |
|---|---:|---:|
| Fraud messages sent to a non-fraud queue | At most 4/240 (about 1.67%) | At most 1% |
| Out-of-scope messages auto-routed | At most 30/300 (10%) | At most 8% |
| Misroutes among auto-routed messages | At most 3% | At most 2.4% |
| Messages auto-routed | At least 70% | At least 75% |
| Cost per 1,000 messages | Below Rs 12,000 | At most Rs 10,800 |

## Validation results

All results below use the 2,095-message canonical validation split and the official scorer. They are validation indicators, not frozen-test results.

| Model / operating point | Auto-routed | Misroutes | Fraud wrong-queue | OOS auto-routed | Cost / 1,000 | Client terms |
|---|---:|---:|---:|---:|---:|---:|
| Keyword router (`results/val/keyword.json`) | 72.65% | 352 / 1,522 (23.13%) | 58 / 159 | 2 / 100 | Rs 65,372.79 | 2 / 5 |
| TF-IDF + LR `baseline_v1`, 0.44 / fraud 0.42 (`results/val/baseline.json`) | 81.81% | 30 / 1,714 (1.75%) | 2 / 159 | 7 / 100 | Rs 4,664.44 | 5 / 5 |
| TF-IDF + LR `baseline_v2`, 0.54 / fraud 0.42 (`results/val/baseline_v2.json`) | 74.08% | 15 / 1,552 (0.97%) | 0 / 159 | 4 / 100 | Rs 3,396.66 | 5 / 5 |
| Mean Embedding, 0.80 (`results/val/mean_embedding_predictions.json`) | 75.89% | 21 / 1,590 (1.32%) | 1 / 159 | 9 / 100 | Rs 4,248.21 | 5 / 5 |
| BiLSTM, 0.90 (`results/val/bilstm_predictions.json`) | 77.47% | 20 / 1,623 (1.23%) | 6 / 159 | 2 / 100 | Rs 8,813.37 | 4 / 5 |

The `baseline_v2` result (implementing approved `DG-002` + R5 in `DEC-007`) cuts misroutes from 30 to 15, fraud wrong-queue from 2 to 0, OOS auto-routes from 7 to 4, and cost from Rs 4,664.44 to Rs 3,396.66 per 1,000 messages (`docs/cost_model.csv`), passing all five client validation terms (though its 74.08% coverage is just below the proposed 75% internal guide). Mean Embedding also passes all five client validation terms, while its 9/100 OOS auto-routes exceed the proposed 8% internal guide. BiLSTM fails the client validation fraud term. None of these results establishes frozen-test acceptance.

## Field results and product decision

Both the TF-IDF baselines (`src/evaluate_field_baseline.py`) and the selected Mean Embedding model (`src/evaluate_neural_phase6.py`) were evaluated on the evaluation-only field samples via `client/accept.py score`:

| Model / sample | Messages | Auto-routed | Misroutes among auto-routed | Fraud wrong-queue | OOS auto-routed | Cost / 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF `baseline_v1` (0.44 / 0.42) — Field A (`a_baseline.json`) | 360 | 168 (46.67%) | 20 / 168 (11.90%) | 9 / 90 (10.0%) | — | Rs 58,622.22 |
| TF-IDF `baseline_v2` (0.54 / 0.42) — Field A (`a_baseline_v2.json`) | 360 | 96 (26.67%) | 3 / 96 (3.13%) | 1 / 90 (1.1%) | — | Rs 14,688.89 |
| Mean Embedding (0.80) — Field A (`field_a_scores.json`) | 360 | 163 (45.28%) | 23 / 163 (14.11%) | 16 / 90 (17.8%) | — | Rs 98,011.11 |
| TF-IDF `baseline_v1` (0.44 / 0.42) — Field B (`b_baseline.json`) | 40 | 18 (45.00%) | 4 / 18 (22.22%) | 2 / 7 (28.6%) | 0 / 5 | Rs 110,600.00 |
| TF-IDF `baseline_v2` (0.54 / 0.42) — Field B (`b_baseline_v2.json`) | 40 | 14 (35.00%) | 4 / 14 (28.57%) | 2 / 7 (28.6%) | 0 / 5 | Rs 111,800.00 |
| Mean Embedding (0.80) — Field B (`field_b_scores.json`) | 40 | 16 (40.00%) | 3 / 16 (18.75%) | 1 / 7 (14.3%) | 1 / 5 | Rs 60,200.00 |

**Product recommendation (11 December 2026, `DEC-008`): NO-GO for real-bank or customer use.** Every evaluated model fails field automation and safety: `baseline_v2` improves Field A fraud safety to 1/90 (Rs 14,688.89/1,000) but drops to 26.67% coverage, and both `baseline_v1` and `baseline_v2` miss 2/7 Hinglish fraud messages on Field B (`B05` SIM-swap transfer fraud routed to `TRANSFERS`, `B06` ATM cash fraud routed to `CASH`; `results/field/b_baseline_v2_fraud_errors.csv`), while Mean Embedding misses 16/90 on Field A and 1/7 on Field B. Keep the predictor as a teaching demo only; reconsider deployment only after representative multilingual/domain field evidence, Hinglish fraud guardrails, and authorized frozen-test gates.

## Guardrails and frozen-test gate

- The saved-model demo hands empty and all-out-of-vocabulary messages to HUMAN and uses the validation-selected Mean Embedding threshold of 0.80.
- Do not use frozen-test results for training, tuning, threshold selection, or model selection.
- Do not run frozen-test scoring until the official dataset copy is verified, actual TA/client disposition is recorded, and the evaluation protocol and reporting treatment are documented. Report the 20 overlaps and the conflicting-label pair if an authorized evaluation is later performed.
- Any Field B fraud message routed to a non-fraud queue remains a review blocker; field samples are diagnostic and do not replace the frozen-test protocol.
