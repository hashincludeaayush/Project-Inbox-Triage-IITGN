# Product requirements: support inbox triage for the bank

Day 1 draft for team review. Validation targets below are the Product and Field Owner's proposed margins, not measured results; ratify them with the team before using them to choose a model.

| Owner | Reviewed by | Version and date | Pull request |
|---|---|---|---|
| Product and Field Owner (member name to add) | Two teammates (review pending) | v1 draft, Mon 7 Dec 2026 | Add after PR is opened |

## T: Task. The problem in the client's money

The bank pays Rs 12 for each message handled by a person, Rs 40 to correct a misroute, and an extra Rs 2,000 when a fraud message waits in a non-fraud queue. These are invented teaching figures, not Freshworks or bank data. For every message, the system must send it to one of seven queues or HUMAN when it is unsafe or uncertain to auto-route.

**Users and their journey.** The customer writes in; triage checks for possible fraud and whether the request is in scope and clear; a safe, clear request goes to its queue agent, while uncertain, empty, or out-of-scope input goes to a person. The fraud desk acts on FRAUD messages; the operations lead monitors service and cost.

```mermaid
flowchart LR
  A[Customer message arrives] --> B{Possible fraud?}
  B -- Yes and clear --> C[FRAUD queue / fraud desk]
  B -- Yes but uncertain --> H[HUMAN triage]
  B -- No --> D{In scope and sufficiently clear?}
  D -- Yes --> E[Relevant queue agent]
  D -- No / empty / out of scope --> H
  E --> O[Operations lead monitors outcomes]
  C --> O
  H --> O
```

## R: Risk. What each wrong call costs

| Wrong call | Who is hurt, and how | Cost in the client's model | Cost the model leaves out |
|---|---|---|---|
| Fraud routed to a non-fraud queue | Customer may wait while the fraud desk could freeze the card | Rs 40 misroute + Rs 2,000 extra per missed fraud | Further loss, distress, and trust impact |
| Misroute between ordinary queues | Customer and queue agents face delay and rework | Rs 40 per misroute | Delay and repeat contact |
| Out-of-scope message auto-routed | Customer gets an irrelevant response; queue capacity is wasted | Rs 40 per misroute | Frustration and reputational impact |
| Clear banking message handed to a person | Customer waits; operations team handles avoidable work | Rs 12 per human-handled message | Wait-time and staffing impact |

## I: Inputs. What you have and what you lack

- The project uses Banking77 and CLINC150, with the client's official intent-to-queue map; the team builds fixed train/validation splits. Source details and licences are listed in the README and `data/README.md`.
- The data audit is not yet complete. The main risk to test is domain and language mismatch with Indian-bank messages; quantify missing payment terms, currencies, languages, and request types in `docs/DATA_AUDIT.md` rather than assuming coverage.
- Field sample B targets 40 messages (30 for a team of three), with each member collecting 10 from people outside the team. Two members label each message independently later; remove personal details and use invented details. The sample is evaluation-only, not for training or threshold selection.

## Scope and non-goals

- In scope: choose one of FRAUD, CARDS, CHARGES, TRANSFERS, TOPUPS, ACCOUNT, CASH, or HUMAN for each message; test routing and cost against the client's stated terms.
- Not in scope this week: resolving customer requests or taking account/card actions; integrating with a live bank inbox or using real customer data.
- Not in scope this week: proving production performance for every Indian language or regional payment product.

## Success measures linked to the client terms

| Client term | How we measure it | Proposed validation target | Evidence file |
|---|---|---|---|
| Fraud messages auto-routed to a wrong queue | `client/accept.py`; fraud-missed / fraud | At most 1% (client limit: 4/240, about 1.67%) | `results/val/*.json` |
| Out-of-scope messages auto-routed | `client/accept.py`; out-of-scope auto / out-of-scope | At most 8% (client limit: 30/300 = 10%) | `results/val/*.json` |
| Misroutes among auto-routed messages | `client/accept.py`; misroutes / auto-routed | At most 2.4% (client limit: 3%) | `results/val/*.json` |
| Messages auto-routed | `client/accept.py`; auto-routed / all | At least 75% (client minimum: 70%) | `results/val/*.json` |
| Cost per 1,000 messages | `client/accept.py`; cost model in `docs/cost_model.csv` | At most Rs 10,800 (client limit: below Rs 12,000) | `results/val/*.json` |

These are proposed validation targets with margin against the client's limits; they are not results, and the team should confirm them before comparing systems.

## A: Alternatives. Compare when validation evidence exists

| Option | What it is | Evidence for | Evidence against | Deciding number | Status |
|---|---|---|---|---|---|
| Client keyword router | Existing ordered rules; first match wins | Supplied, interpretable starting point | Fixed rules may miss varied wording | Pending scorer output | Score on validation |
| TF-IDF + logistic regression | Learned text baseline | Tests a lightweight learned approach | May miss context and domain shift | Pending scorer output | Evaluate on validation |
| PyTorch classifier | Neural text model | Tests a more expressive learned approach | More training complexity and data sensitivity | Pending scorer output | Evaluate on validation |

No option is selected or eliminated until validation results and alternatives are recorded in `docs/DECISIONS.md`.

## G: Guardrails. When the system refuses and hands over

- Empty or whitespace-only input -> HUMAN; verify through the prediction command.
- Nonsense or non-banking input -> HUMAN; verify with an out-of-scope example.
- Ambiguous, unsupported, or below the validation-selected confidence threshold -> HUMAN; test representative cases.
- Possible fraud that is not confidently classified -> HUMAN; a fraud message must never go to a non-fraud queue.

## E: Evidence that would change the decision

- Refuse to ship if the frozen-test run misses more than 4 of 240 fraud messages to a non-fraud queue.
- Refuse to ship if more than 30 of 300 out-of-scope messages are auto-routed, misroutes exceed 3% of auto-routed messages, auto-routing is below 70%, or cost is Rs 12,000 or more per 1,000.
- Treat any field-sample-B example of possible fraud sent to a non-fraud queue as a blocker for review; the small field sample is diagnostic, not a substitute for the frozen-test terms.

## Risks to the project this week

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| Training data may not represent Indian-bank wording | High; audit pending | Domain-shift errors | Quantify gaps in data audit; collect de-identified field sample B | Data and Evaluation Owner / Product and Field Owner |
| Field sample B collection is delayed or contains personal details | Medium | Missing or unsafe field evidence | Recruit outside writers early; use invented details; remove identifiers before saving | Product and Field Owner |
| Provisional validation targets are not agreed | Medium | Teams compare systems against different goals | Confirm targets in a reviewed PR before operating-point decisions | Product and Field Owner / team |
