# Support inbox triage for an Indian digital bank

This teaching prototype routes each support message to one of seven bank queues or to HUMAN when it is empty, unfamiliar, uncertain, or below the selected confidence threshold. It compares a keyword router and learned text classifiers using public intent datasets and small field samples. The client, bank, and all business costs are invented for teaching; this is not a production banking system.

## Evaluation status and product recommendation

Validation and field reports are committed, but these are not frozen-test results or production evidence. The table below reports the current official-scorer results on the 2,095-message validation split.

| Model | Operating point | Auto-routed | Misroutes | Fraud wrong-queue | OOS auto-routed | Cost / 1,000 | Client validation terms |
|---|---|---:|---:|---:|---:|---:|---:|
| Keyword router | Client rules | 72.65% | 352 / 1,522 (23.13%) | 58 / 159 | 2 / 100 | Rs 65,372.79 | 2 / 5 |
| TF-IDF + Logistic Regression | 0.54; fraud 0.42 | 74.18% | 16 / 1,554 (1.03%) | 0 / 159 | 5 / 100 | Rs 3,404.30 | 5 / 5 |
| Mean Embedding | 0.80 | 75.89% | 21 / 1,590 (1.32%) | 1 / 159 | 9 / 100 | Rs 4,248.21 | 5 / 5 |
| BiLSTM | 0.90 | 77.47% | 20 / 1,623 (1.23%) | 6 / 159 | 2 / 100 | Rs 8,813.37 | 4 / 5 |

These are validation indicators only. Per-term client-limit results are in the scorer JSON files under `results/val/`; passing validation terms does not establish frozen-test acceptance.

### Validation verdict by client term

These are official-scorer verdicts on validation data, not frozen-test acceptance verdicts.

| Client term | Keyword router | TF-IDF + Logistic Regression | Mean Embedding | BiLSTM |
|---|---|---|---|---|
| Fraud messages sent to a wrong queue | FAIL | PASS | PASS | FAIL |
| Out-of-scope messages auto-routed | PASS | PASS | PASS | PASS |
| Misroutes among auto-routed messages | FAIL | PASS | PASS | PASS |
| Messages auto-routed | PASS | PASS | PASS | PASS |
| Cost per 1,000 messages | FAIL | PASS | PASS | PASS |

### Model-selection scope and field limitations

Mean Embedding at epoch 20 and threshold 0.80 is selected only among the neural
experiments; it is not the overall validation winner or a deployment approval.
The common validation comparison identifies TF-IDF + Logistic Regression as
the strongest overall validation result. That baseline has not been evaluated
on the field samples, so its field performance is unknown.

- **Field A (360 messages):** 45.28% coverage; 23/163 auto-routed messages
  misrouted (14.11%); 16/90 fraud messages sent to a wrong queue (17.8%); cost
  Rs 98,011.11 per 1,000.
- **Field B (40 messages):** 40.00% coverage; 3/16 auto-routed messages
  misrouted (18.75%); 1/7 fraud messages sent to a wrong queue (14.3%); cost
  Rs 60,200 per 1,000. The 40/40 reviewer agreement measures label consistency,
  not label correctness or population representativeness.

Field A and Field B were evaluation-only; they were not used for training or
model/threshold selection. Their results are not evidence of field safety or
production readiness.

**Product recommendation: no-go for real-bank or customer use.** The field results show material fraud-routing risk; the baseline has not been evaluated on these field samples. Keep the saved-model CLI as a teaching demo only until a candidate has adequate representative field evidence and the data-governance/frozen-test gates are resolved.

The canonical frozen test remains unchanged at 3,380 examples, including all 20 documented train/test overlaps: 19 matching-label pairs and the conflicting-label pair B77-03735 / T0804. If separately authorized, the official evaluation must score the full dataset and disclose both overlap types; it must not be presented as completely unseen-message generalization. Frozen-test examples and results must not be used for training, threshold tuning, or model selection. A supplementary sensitivity analysis excluding the 20 overlaps may be reported only if separately authorized, alongside—not instead of—the official full-dataset result.

Frozen-test scoring remains on hold: the checker currently rejects `data/frozen_test.csv` as the expected client copy, and actual TA/client disposition plus a pre-registered evaluation protocol are still required. No `v1-freeze` tag or `results/final/` scores are present.

## Known limitations

- The validation data and small field samples do not establish performance on representative bank traffic. The Mean Embedding model had 16/90 Field A and 1/7 Field B fraud messages routed to a non-fraud queue.
- The TF-IDF baseline has not been evaluated on the field samples.
- Frozen-test scoring is blocked by dataset-copy verification and pending actual TA/client authorization and protocol. The overlaps are a reportable evaluation limitation, not a reason to change the canonical test data.
- The current comparison is validation-only; do not treat it as a deployment decision.

## Run the saved-model demo

From the repository root, route one message without training:

```bash
python src/predict.py --message "I think I was charged twice for a transfer"
```

The command prints the selected queue (or `HUMAN`) and confidence. Empty input and all-out-of-vocabulary messages are handed to HUMAN; other inputs use the selected model checkpoint and operating threshold. The predictor, neural implementation, and checkpoint are included on this branch.

Install the project dependencies first with `bash setup.sh`.

See [src/README.md](src/README.md) for predictor details and [models/README.md](models/README.md) for saved-model requirements.


## Architecture

```mermaid
flowchart LR
  A[Incoming message] --> B[Tokenize and encode]
  B --> C[Saved Mean Embedding model]
  C --> D{Queue confidence at least 0.80?}
  D -- Yes --> E[Predicted bank queue]
  D -- No --> F[HUMAN]
  A --> G{Empty or all tokens unknown?}
  G -- Yes --> F
```

The saved checkpoint and shared model configuration are included on this branch. Run `bash setup.sh` to install the dependencies before using the demo. Empty and all-unknown messages are explicitly handed off; remaining routing depends on the saved model and its routing helper.

## Team and roles

| Member | GitHub | Role | Main video chapter |
|---|---|---|---|
| Harsh | @harshavardhanraj197-tech | Data and Evaluation Owner | Not recorded |
| Nisha | @Nisha-Kherala | Baseline and Operating-Point Owner | Not recorded |
| Malav | @MalavIITGN | Neural Model Owner | Not recorded |
| Aayush | @hashincludeaayush | Product and Field Owner | Not recorded |

See [docs/CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md) for the evidence map. Video files and chapter timings are not yet recorded; see [video/README.md](video/README.md) for the requirements.

## Data sources and licences

- Banking77: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI. CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- CLINC150: Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CC BY 3.0. https://github.com/clinc/oos-eval
- Field sample B: project evaluation messages from people outside the team; personal details are removed or replaced with invented details.

The files in `client/` come from the client and are used unchanged.
