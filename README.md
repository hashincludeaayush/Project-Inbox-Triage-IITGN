# Support inbox triage for an Indian digital bank

This teaching prototype routes each support message to one of seven bank queues or to HUMAN when it is empty, unfamiliar, uncertain, or below the selected confidence threshold. It compares a keyword router and learned text classifiers using public intent datasets and small field samples. The client, bank, and all business costs are invented for teaching; this is not a production banking system.

## Evaluation status and product recommendation

Validation and field reports are committed, but these are not frozen-test results or production evidence. The table below reports the current official-scorer results on the 2,095-message validation split.

| Model | Operating point | Auto-routed | Misroutes | Fraud wrong-queue | OOS auto-routed | Cost / 1,000 | Client validation terms |
|---|---|---:|---:|---:|---:|---:|---:|
| Keyword router (`results/val/keyword.json`) | Client rules | 72.65% | 352 / 1,522 (23.13%) | 58 / 159 | 2 / 100 | Rs 65,372.79 | 2 / 5 |
| TF-IDF + LR `baseline_v1` (`results/val/baseline.json`) | 0.44; fraud 0.42 | 81.81% | 30 / 1,714 (1.75%) | 2 / 159 | 7 / 100 | Rs 4,664.44 | 5 / 5 |
| TF-IDF + LR `baseline_v2` (`results/val/baseline_v2.json`) | 0.54; fraud 0.42 + OOS | 74.08% | 15 / 1,552 (0.97%) | 0 / 159 | 4 / 100 | Rs 3,396.66 | 5 / 5 |
| Mean Embedding (`results/val/neural.json` / `mean_embedding_predictions.json`) | 0.80 | 75.89% | 21 / 1,590 (1.32%) | 1 / 159 | 9 / 100 | Rs 4,248.21 | 5 / 5 |
| BiLSTM (`results/val/bilstm_predictions.json`) | 0.90 | 77.47% | 20 / 1,623 (1.23%) | 6 / 159 | 2 / 100 | Rs 8,813.37 | 4 / 5 |

These are validation indicators only. Per-term client-limit results are in the scorer JSON files under `results/val/`; passing validation terms does not establish frozen-test acceptance. (`baseline_v1` at `0.54/0.42` is also preserved in `results/val/reproducibility/tfidf_lr_score.json`: `74.18%` auto, `16` misroutes, `0` fraud missed, `5` OOS, `Rs 3,404.30`.)

### Validation verdict by client term

These are official-scorer verdicts on validation data, not frozen-test acceptance verdicts.

| Client term | Keyword router | TF-IDF `baseline_v1` | TF-IDF `baseline_v2` | Mean Embedding | BiLSTM |
|---|---|---|---|---|---|
| Fraud messages sent to a wrong queue | FAIL | PASS | PASS | PASS | FAIL |
| Out-of-scope messages auto-routed | PASS | PASS | PASS | PASS | PASS |
| Misroutes among auto-routed messages | FAIL | PASS | PASS | PASS | PASS |
| Messages auto-routed | PASS | PASS | PASS | PASS | PASS |
| Cost per 1,000 messages | FAIL | PASS | PASS | PASS | PASS |

### Model-selection scope and field limitations

Mean Embedding at epoch 20 and threshold 0.80 is selected only among the neural
experiments; it is not the overall validation winner or a deployment approval.
On validation, TF-IDF `baseline_v2` (`0.54/0.42` with `DG-002` OOS training in `DEC-007`) achieves the lowest cost (`Rs 3,396.66` per 1,000) and `0/159` fraud wrong-queue. Both the TF-IDF baselines (`src/evaluate_field_baseline.py`) and Mean Embedding (`src/evaluate_neural_phase6.py`) have now been evaluated on Field A and Field B:

- **Field A (360 messages):**
  - **TF-IDF `baseline_v1` (`0.44/0.42`, `results/field/a_baseline.json`):** 46.67% coverage; 20/168 misrouted (11.90%); 9/90 fraud wrong-queue; cost Rs 58,622.22 per 1,000.
  - **TF-IDF `baseline_v2` (`0.54/0.42`, `results/field/a_baseline_v2.json`):** 26.67% coverage; 3/96 misrouted (3.13%); 1/90 fraud wrong-queue (PASS); cost Rs 14,688.89 per 1,000.
  - **Mean Embedding (`0.80`, `results/field/field_a_scores.json`):** 45.28% coverage; 23/163 misrouted (14.11%); 16/90 fraud wrong-queue (17.8%); cost Rs 98,011.11 per 1,000.
- **Field B (40 messages):** Field B agreement between the two labellers: `100%` raw agreement, Cohen's kappa `1.00` (`results/field/field_b_agreement.json`). Agreement measures label consistency, not label correctness or population representativeness.
  - **TF-IDF `baseline_v1` (`0.44/0.42`, `results/field/b_baseline.json`):** 45.00% coverage; 4/18 misrouted (22.22%); 2/7 fraud wrong-queue; 0/5 OOS auto-routed; cost Rs 110,600.00 per 1,000.
  - **TF-IDF `baseline_v2` (`0.54/0.42`, `results/field/b_baseline_v2.json`):** 35.00% coverage; 4/14 misrouted (28.57%); 2/7 fraud wrong-queue; 0/5 OOS auto-routed; cost Rs 111,800.00 per 1,000.
  - **Mean Embedding (`0.80`, `results/field/field_b_scores.json`):** 40.00% coverage; 3/16 misrouted (18.75%); 1/7 fraud wrong-queue (14.3%); 1/5 OOS auto-routed; cost Rs 60,200.00 per 1,000.

Field A and Field B were evaluation-only; they were not used for training or
model/threshold selection. Their results are not evidence of field safety or
production readiness.

**Product recommendation (`DEC-008`): no-go for real-bank or customer use.** Every evaluated model fails field automation and Hinglish/out-of-domain fraud safety (`baseline_v2` still misses 2/7 Hinglish fraud messages on Field B, and drops to 26.67% coverage on Field A; Mean Embedding misses 16/90 on Field A and 1/7 on Field B). Keep the saved-model CLI as a teaching demo only until representative field evidence, Hinglish fraud handling, and data-governance/frozen-test gates are resolved.

Frozen-test scoring remains on hold: the checker currently rejects `data/frozen_test.csv` as the expected client copy on Windows CRLF checkouts, the audit records 20 normalized-text train/test overlaps including one conflicting-label pair (plus 6 validation/test overlaps), and actual TA/client approval plus a pre-registered evaluation protocol are still required. No `v1-freeze` tag or `results/final/` scores are present.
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

### Neural training and stopping rule

- **Training setup (`src/neural_config.py`, `src/neural.py`):** 78-class `CrossEntropyLoss`, `Adam` (`lr = 0.001`), `BATCH_SIZE = 64`, `MAX_LENGTH = 64`, `SEED = 42`, trained on `data/neural/train.csv` (`8,006` Banking77 + `100` `OUT_OF_SCOPE` rows from `data/oos_train.csv`).
- **Stopping rule / early stopping:** Validation loss is evaluated every epoch; the checkpoint with the lowest validation loss (`val_loss < best_val_loss`) is retained, and early stopping halts training if validation loss does not improve for `PATIENCE = 3` consecutive epochs (up to `MAX_EPOCHS = 20`), restoring the best validation-loss weights.
- **Logged runs & artifacts:** Mean Embedding trained all `20` epochs (`best_epoch = 20`, `best_validation_loss = 0.6907`, `stopped_early = false`; `results/neural/phase2/mean_embedding/loss_history.csv` & `loss_curve.png`, `results/neural_mean_embedding_loss.png`); BiLSTM early-stopped at epoch `13` (`best_epoch = 10`, `best_validation_loss = 0.6545`, `stopped_early = true`; `results/neural/phase2/bilstm/loss_history.csv` & `loss_curve.png`, `results/neural_bilstm_loss.png`). The selected neural validation result is scored in `results/val/neural.json` (and `results/val/mean_embedding_predictions.json`).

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
