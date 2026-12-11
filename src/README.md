# Source code

You write all of it. No model code is supplied. The layout below is a suggestion that keeps ownership clear; change it if you have a better reason, and record the reason in `docs/DECISIONS.md`.

| Module | Owner | What it must do | Serves |
|---|---|---|---|
| `data.py` | Data and Evaluation Owner | Load the sources, apply the official map, normalise text by the rule in your data audit, build and save the split with ids and a fixed seed, run the leak check | R1 |
| `keyword_router.py` | Baseline and Operating-Point Owner | Implement the client's router from `client/keyword_rules.csv` (ordered rules, first match wins, no match means HUMAN) and write a predictions file for any input file | R2 |
| `baseline.py` | Baseline and Operating-Point Owner | Train TF-IDF plus logistic regression, save the model, write queue probabilities and a predictions file at a given operating point | R2, R4 |
| `neural.py` | Neural Model Owner | Train a PyTorch text classifier, log train and validation loss every epoch, apply the stopping rule, save the best model and its vocabulary | R3, R4 |
| `predict.py` | Product and Field Owner | Route one message from the command line with a saved model and its operating point, without retraining; print the queue or HUMAN and the confidence; send empty or nonsense input to HUMAN | R7, D1 to D3 |
| `chart.py` (or similar) | Baseline and Operating-Point Owner | Regenerate the threshold trade-off chart from saved results with one command | R4, D5 |

## Rules for this folder

- Settings that change results (thresholds, any fraud rule, paths, seeds) live in one settings file, not scattered through the code.
- Every script that produces a number writes a predictions file in the format `client/accept.py` reads; the scorer, never your own code, produces the numbers you report.
- Fix every random seed and write it down.
- Never name a file after a Python standard library module, such as `keyword.py`, `random.py` or `json.py`: Python would import your file in its place and break libraries that depend on the original.
- Notebooks are welcome for exploring, but the pipeline must run from scripts, so that the README commands reproduce every result.
- Keep functions short enough that their owner can explain each line, because they will be asked to.

## Phase 3 threshold evaluation

Regenerate validation probabilities and independent threshold sweeps without
retraining either saved checkpoint:

```bash
python src/evaluate_neural_phase3.py --architecture all
```

The command writes separate probability, threshold, configuration, and chart
outputs for Mean Embedding and BiLSTM under
`results/neural/phase3/<architecture>/`. It reads only the approved validation
split and the saved Phase 2 checkpoints.

## Phase 4 model comparison

Generate queue-level validation predictions and intent-level diagnostic F1
artifacts from the saved Phase 2 checkpoints:

```bash
python src/evaluate_neural_phase4.py
```

The command uses Mean Embedding threshold 0.80 and BiLSTM threshold 0.90.
It writes `results/val/mean_embedding_predictions.csv`,
`results/val/neural.csv` (alias for the selected Mean Embedding predictions),
`results/val/bilstm_predictions.csv`, and per-intent F1 files under
`results/val/`. Official queue routing metrics must be confirmed with:

```bash
python client/accept.py score --gold data/splits/val.csv --pred results/val/mean_embedding_predictions.csv --out results/val/mean_embedding_predictions.json
python client/accept.py score --gold data/splits/val.csv --pred results/val/neural.csv --out results/val/neural.json
python client/accept.py score --gold data/splits/val.csv --pred results/val/bilstm_predictions.csv --out results/val/bilstm_predictions.json
```

The current Phase 4 evidence selects Mean Embedding among the neural
architectures. It has lower cost and safer fraud routing on validation, while
BiLSTM has lower validation loss, higher coverage and better macro F1. This is
not a system-wide selection: the common cross-system validation comparison
reports TF-IDF + Logistic Regression as its strongest overall result.

## Phase 5 validation error analysis

Recreate the Mean Embedding Phase 5 audit:

```bash
python src/analyze_neural_phase5.py
```

The audit has 21 genuine routing misroutes. It does not fabricate 30 rows.
It writes `docs/ERROR_SHEET.csv`, cause-summary and before/after evidence under
`results/val/`. No routing rule or threshold change is made because the 21
examples do not support one reliably. The selected threshold remains 0.80.

The R5 reconciliation audit is written to
`results/val/phase5_r5_audit.md` and
`results/val/phase5_diagnostic_counts.csv`. It distinguishes 350 intent-level
errors from 21 queue-level misroutes.

## Phase 6 field sample evaluation

Evaluate the saved Mean Embedding checkpoint at threshold 0.80 on Field A
and, when present, Field B:

```bash
python src/evaluate_neural_phase6.py
```

The command writes all field predictions, official scores, distributions,
confidence summaries, misroutes and the report under `results/field/`.
It does not train or tune models and does not run frozen-test evaluation.
The resulting Field A and Field B metrics show lower coverage and higher
misroute and fraud-error rates than validation. These are separate, limited
evaluation samples (Field B contains only 40 messages), not evidence of
production readiness; they were not used for model or threshold tuning. See
`results/field/PHASE6_REPORT.md` and `docs/GENERALISATION_ANALYSIS.md`.

For traceability, the rerun also creates
`results/field/neural_run_manifest.json`, with checkpoint and dataset hashes,
Git commit information, selected configuration, and exact prediction/scorer
commands. It creates separate fraud-error tables:

- `results/field/field_a_fraud_errors.csv`
- `results/field/field_b_fraud_errors.csv`

## Neural implementation style

For future neural-model work, keep code in the old-fashioned Kaggle style:

- Use plain functions, basic loops, and simple `if` statements.
- Use pandas DataFrames and NumPy arrays for dataset and tensor preparation.
- Use explicit `nn.Module` classes for PyTorch networks.
- Use argparse for command-line settings.
- Avoid generators, dataclasses, advanced decorators, and heavily nested abstractions when a simple loop or function is clearer.
- Put result-affecting settings in `src/neural_config.py`.
## Single-message saved-model demo

Route one message with the Product Owner predictor, without retraining:

```bash
python src/predict.py --message "I think I was charged twice for a transfer"
```

The predictor loads the included Mean Embedding checkpoint and uses the
validation-selected threshold in `src/neural_config.py`, not the training
threshold saved in the checkpoint. Empty input and messages containing only
out-of-vocabulary tokens go to HUMAN; the shared routing helper handles
out-of-scope and below-threshold predictions. Install the project dependencies
with `bash setup.sh` before running the predictor.
