# Product requirements and field assessment: support inbox triage

**Owner:** Aayush (@hashincludeaayush), Product and Field Owner

**Version/date:** 2, 11 December 2026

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
- The data audit records 20 normalized-text overlaps between training and frozen test: 19 with matching labels and one conflicting pair (`B77-03735` / `T0804`). The frozen-test file currently fails the scorer's expected-client-copy hash check. Actual TA/client authorization and a documented evaluation protocol are still required; frozen-test scoring remains on hold.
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
| Keyword router | 72.65% | 352 / 1,522 (23.13%) | 58 / 159 | 2 / 100 | Rs 65,372.79 | 2 / 5 |
| TF-IDF + Logistic Regression, 0.54 / fraud 0.42 | 74.18% | 16 / 1,554 (1.03%) | 0 / 159 | 5 / 100 | Rs 3,404.30 | 5 / 5 |
| Mean Embedding, 0.80 | 75.89% | 21 / 1,590 (1.32%) | 1 / 159 | 9 / 100 | Rs 4,248.21 | 5 / 5 |
| BiLSTM, 0.90 | 77.47% | 20 / 1,623 (1.23%) | 6 / 159 | 2 / 100 | Rs 8,813.37 | 4 / 5 |

The TF-IDF result passes all five client validation terms, but its 74.18% automation is below the proposed 75% internal guide. Mean Embedding also passes all client validation terms, but its 9/100 OOS auto-routes exceed the proposed 8% internal guide. BiLSTM fails the client validation fraud term. None of these results establishes frozen-test acceptance.

## Field results and product decision

The selected Mean Embedding model was evaluated on both field samples:

| Sample | Messages | Auto-routed | Misroutes among auto-routed | Fraud wrong-queue | Cost / 1,000 |
|---|---:|---:|---:|---:|---:|
| Field A | 360 | 163 (45.28%) | 23 / 163 (14.11%) | 16 / 90 (17.8%) | Rs 98,011.11 |
| Field B | 40 | 16 (40.00%) | 3 / 16 (18.75%) | 1 / 7 (14.3%) | Rs 60,200.00 |

**Product recommendation (11 December 2026): NO-GO for real-bank or customer use.** The neural model's field results show material fraud-routing and cost risks. The TF-IDF baseline has not been evaluated on these field samples, so its validation result is not enough to establish field safety. Keep the predictor as a teaching demo only; reconsider deployment only after representative field evaluation and the required governance gates.

## Guardrails and frozen-test gate

- The saved-model demo hands empty and all-out-of-vocabulary messages to HUMAN and uses the validation-selected Mean Embedding threshold of 0.80.
- Do not use frozen-test results for training, tuning, threshold selection, or model selection.
- Do not run frozen-test scoring until the official dataset copy is verified, actual TA/client disposition is recorded, and the evaluation protocol and reporting treatment are documented. Report the 20 overlaps and the conflicting-label pair if an authorized evaluation is later performed.
- Any Field B fraud message routed to a non-fraud queue remains a review blocker; field samples are diagnostic and do not replace the frozen-test protocol.
