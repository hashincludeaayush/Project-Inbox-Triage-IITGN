# Support inbox triage for an Indian digital bank

This teaching prototype routes each support message to one of seven bank queues or to HUMAN when it is empty, unfamiliar, uncertain, or below the selected confidence threshold. It compares a keyword router and learned text classifiers using public intent datasets and small field samples. The client, bank, and all business costs are invented for teaching; this is not a production banking system.

## Evaluation status

Validation and field-evaluation artifacts are present; the frozen-test evaluation
has not been run and remains deferred. The selected epoch-20 Mean Embedding checkpoint at
threshold 0.80 is the preferred model within the neural experiments, not a
system-wide or deployment approval. The common validation comparison separately
reports TF-IDF + Logistic Regression as its strongest overall validation result
([comparison](docs/VALIDATION_MODEL_COMPARISON.md)). Formal peer sign-off on the
neural decisions remains pending.

Field performance is substantially weaker than validation: Field A coverage is
45.28% with a 14.11% misroute rate and 16/90 fraud messages routed to the wrong
queue; Field B coverage is 40.00% with an 18.75% misroute rate and 1/7 fraud
messages routed to the wrong queue. Field B contains only 40 messages, so its
perfect reviewer agreement does not establish generalisation or label
correctness. Field samples were evaluation-only and were not used to tune the
model or threshold. These results do not support a claim of field safety or
production readiness. See [the field report](results/field/PHASE6_REPORT.md),
[the generalisation analysis](docs/GENERALISATION_ANALYSIS.md), and
[the decision log](docs/DECISIONS.md).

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
  C --> D{Queue confidence above configured threshold?}
  D -- Yes --> E[Predicted bank queue]
  D -- No --> F[HUMAN]
  A --> G{Empty or all tokens unknown?}
  G -- Yes --> F
```

The saved checkpoint and shared model configuration are included on this branch. Run `bash setup.sh` to install the dependencies before using the demo. Empty and all-unknown messages are explicitly handed off; remaining routing depends on the saved model and its routing helper.

## Team and roles

| Member | GitHub | Role | Main video chapter |
|---|---|---|---|
| Harsh | To be confirmed | Data and Evaluation Owner | Not recorded |
| Nisha | To be confirmed | Baseline and Operating-Point Owner | Not recorded |
| Malav | To be confirmed | Neural Model Owner | Not recorded |
| Aayush | @hashincludeaayush | Product and Field Owner | Not recorded |

See [docs/CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md) for the evidence map. Video files and chapter timings are not yet recorded; see [video/README.md](video/README.md) for the requirements.

## Data sources and licences

- Banking77: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI. CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- CLINC150: Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CC BY 3.0. https://github.com/clinc/oos-eval
- Field sample B: project evaluation messages from people outside the team; personal details are removed or replaced with invented details.

The files in `client/` come from the client and are used unchanged.
