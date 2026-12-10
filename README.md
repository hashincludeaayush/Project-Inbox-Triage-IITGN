# Support inbox triage for an Indian digital bank

This teaching prototype routes each support message to one of seven bank queues or to HUMAN when it is empty, unfamiliar, uncertain, or below the selected confidence threshold. It compares a keyword router and learned text classifiers using public intent datasets and small field samples. The client, bank, and all business costs are invented for teaching; this is not a production banking system.

## Evaluation status

This branch does not contain integrated, reviewed validation or field scoring artifacts, frozen-test results, or a `v1-freeze` tag. Add result tables and a ship recommendation only after the model changes and their evidence are integrated and reviewed.

## Run the saved-model demo

From the repository root, route one message without training:

```bash
python src/predict.py --message "I think I was charged twice for a transfer"
```

The command prints the selected queue (or `HUMAN`) and confidence. Empty input and all-out-of-vocabulary messages are handed to HUMAN; other inputs use the selected model checkpoint and operating threshold. This branch contains the Product Owner predictor, but not its neural implementation or checkpoint, so the command is not runnable until those dependencies are integrated.

See [src/README.md](src/README.md) for the predictor dependency note and [models/README.md](models/README.md) for saved-model requirements.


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

The predictor expects a saved checkpoint and shared model configuration, neither of which is included on this branch. Empty and all-unknown messages are explicitly handed off; remaining routing depends on the integrated model and its routing helper.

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
