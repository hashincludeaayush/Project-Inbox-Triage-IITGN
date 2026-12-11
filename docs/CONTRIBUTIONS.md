# Who did what

Marks are individual. Each member's marks rest on that member's own commits, reviews, answers and chapter in the main video. A member whose contribution is thin can score lower than the team. This file is the map that points to that evidence; the evidence itself is the git history.

## Rules every member follows

1. Commit under your own GitHub account, with the name and email of that account.
2. Every change lands through a pull request reviewed by a named teammate. Nobody merges their own pull request.
3. Work done in a pair carries a `Co-authored-by:` line in the commit message for the second person.
4. Every member has a chapter in the main video and explains their own part in it.
5. Any member may be asked about any part of the project, so read every pull request your team merges.

## Roles

| Role | Owns in code | Owns as a decision |
|---|---|---|
| Data and Evaluation Owner | `src/data.py`, the split, the leak check, the final frozen-test runs | What counts as a fair test |
| Baseline and Operating-Point Owner | `src/baseline.py`, the trade-off chart | The threshold and any fraud rule |
| Neural Model Owner | `src/neural.py`, the loss log and curve | The stopping rule and the model choice |
| Product and Field Owner | `src/predict.py`, field sample B scoring, the cost chart, `docs/PRD.md` | Whether to ship, in the client's money |

Team of four: Aayush is the Product and Field Owner, alongside the Data, Baseline, and Neural Model Owners listed below.

## Named role owners

| Member | GitHub | Role |
|---|---|---|
| Harsh | @harshavardhanraj197-tech | Data and Evaluation Owner |
| Nisha | @Nisha-Kherala | Baseline and Operating-Point Owner |
| Malav | @MalavIITGN | Neural Model Owner |
| Aayush | @hashincludeaayush | Product and Field Owner |

## Members

Copy one block per member. Each member fills and commits their own block.

### Harsh (@harshavardhanraj197-tech)

| Field | Entry |
|---|---|
| Role | Data and Evaluation Owner |
| Files I own | `src/data.py`, `data/splits/train.csv`, `data/splits/val.csv`, `docs/DATA_AUDIT.md`, `docs/OOS_TRAINING_AND_VALIDATION_DECISION.md`, `docs/DECISIONS.md` (data-governance records), `docs/VALIDATION_MODEL_COMPARISON.md`, `results/val/reproducibility/` |
| Pull requests I authored | #3, #7, #8, #10, #12, #15, #18 (merged; merge commits in repository history) |
| Open pull requests | #22 — OPEN/PENDING (`1e30d9f`; not merged) |
| Pull requests I reviewed | PENDING CONFIRMATION — merge history shows Harsh merged #4 and #5, but does not establish reviewer identity; no separate review record was found |
| Decisions I own | `DEC-001`, `DEC-002`; `DG-001`–`DG-003` (interim proxy decisions); `DG-004` (reported verbal overlap disposition only, not execution authorization) |
| The one number I will defend, and its file | 20 normalized-text overlaps between canonical training and frozen test (`docs/DATA_AUDIT.md`; DG-001) |
| My chapter in the main video (start time) | |

### Nisha (@Nisha-Kherala)

| Field | Entry |
|---|---|
| Role | Baseline and Operating-Point Owner |
| Files I own | `src/keyword_router.py`, `src/baseline.py`, `src/baseline_v2.py`, `src/config.py`, `src/chart.py`, `docs/ERROR_SHEET_baseline.csv`, `tests/test_baseline_predictions.py` |
| Pull requests I authored | #6, #9, #20 |
| Pull requests I reviewed | `DEC-008` is explicitly recorded as reviewed by Nisha in `docs/DECISIONS.md`; separate review of the baseline field-evaluation artifacts is PENDING CONFIRMATION |
| Decisions I own | `DEC-003`, `DEC-004`, `DEC-005`, `DEC-006`, `DEC-007` (`baseline_v2` implementing `DG-002` OOS training + `0.54/0.42` operating point) |
| The one number I will defend, and its file | `Rs 3,396.66` per 1,000 messages (`0/159` fraud missed, `4/100` OOS auto-routed, `15/1,552` misroutes) for `baseline_v2` (`results/val/baseline_v2.json`), down from `Rs 4,664.44` (`2/159` fraud missed, `30/1,714` misroutes) in `baseline_v1` (`results/val/baseline.json`) |
| My chapter in the main video (start time) | Not recorded |

### Malav (@MalavIITGN)

| Field | Entry |
|---|---|
| Role | Neural Model Owner |
| Files I own | `src/neural.py`, `src/neural_config.py`, `src/prepare_neural_data.py`, `src/evaluate_neural_phase3.py`, `src/evaluate_neural_phase4.py`, `src/analyze_neural_phase5.py`, `src/evaluate_neural_phase6.py`, `models/neural_mean_embedding_v1.pt`, `models/neural_bilstm_v1.pt`, `docs/ERROR_SHEET.csv`, `docs/GENERALISATION_ANALYSIS.md`, `tests/test_neural_data.py` |
| Pull requests I authored | #5, #14, #19, #21 |
| Pull requests I reviewed | PENDING CONFIRMATION — #9 (branch sync) and #17 are listed, but no reviewer-specific record was found in the repository |
| Decisions I own | `DEC-010`, `DEC-011`, `DEC-012`, `DEC-013`, `DEC-014`, `DEC-015` |
| The one number I will defend, and its file | `1 of 159` fraud wrong-queue (`75.89%` coverage, `21/1,590` misroutes = `1.32%`, `9/100` OOS auto-routed, `Rs 4,248.21`/1,000) for Mean Embedding at threshold `0.80` (`results/val/neural.json` / `results/val/mean_embedding_predictions.json`), alongside `16/90` Field A and `1/7` Field B fraud wrong-queue (`results/field/field_a_scores.json`, `results/field/field_b_scores.json`) |
| My chapter in the main video (start time) | Not recorded |

### Aayush (@hashincludeaayush)

| Field | Entry |
|---|---|
| Role | Product and Field Owner |
| Files I own | `src/predict.py`, `src/evaluate_field_baseline.py`, Field B scoring, `docs/cost_model.csv`, `docs/PRD.md` |
| Pull requests I authored | #2, #4, #11, #13, #16, #17 |
| Pull requests I reviewed | PENDING CONFIRMATION — no verified human review record was found for PRs #9 or #21 in the queried evidence. Verified: Aayush submitted APPROVED reviews on PRs #19 and #20. Repository records document post-merge sign-off for #14 (not a formal GitHub APPROVED review at merge), peer review of `DEC-004`, `DEC-007`, `DEC-010`–`DEC-015` and `docs/ERROR_SHEET.csv`, plus the `DEC-006` review entry (applicability to the current CSV revision is indeterminate); `DEC-015` records review of the Field A/B fraud breakdowns |
| Decisions I own | `DEC-008` — No-go for real-bank or customer use based on field fraud and coverage failures across both TF-IDF baselines and Mean Embedding; reassess only after representative field evidence and governance gates |
| The one number I will defend, and its file | `2 of 7` Field B fraud messages missed by `baseline_v2` (`results/field/b_baseline_v2.json`, `Rs 111,800`/1,000) and `1 of 7` by Mean Embedding (`results/field/field_b_scores.json`, `Rs 60,200`/1,000) |
| My chapter in the main video (start time) | Not recorded; video work excluded from this update |
