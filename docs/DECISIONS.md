# Decision log

Write each decision on the day you take it, with the numbers that decided it. Each entry follows PROVE, the framework to do from the brief (our construction): which split the numbers came from, what the reference was, the one change, where it was verified, and what you decided. An entry without numbers is an opinion, and the strict PM will say so.

Rules:

1. One entry per decision, numbered DEC-001, DEC-002 and so on. IDs must be unique across owners. Never edit an old entry; new evidence opens a new entry that refers back to it.
2. Every number names the file the client's scorer wrote it to.
3. The owner writes the entry and a teammate reviews it in the same pull request.
4. List at least three alternatives for the operating point decision, each with its number (requirement R4).

## ID reconciliation and peer-review status

The baseline decisions already used DEC-005 and DEC-006 when the neural decisions
were added with those same IDs. The baseline IDs remain unchanged; the neural
entries are renumbered DEC-010 through DEC-014. This corrects identifiers only;
it does not change their evidence or decisions.

| Former neural ID | Corrected ID |
|---|---|
| DEC-005 | DEC-010 |
| DEC-006 | DEC-011 |
| DEC-007 | DEC-012 |
| DEC-008 | DEC-013 |
| DEC-009 | DEC-014 |

PR #14 was merged and its inline review threads were resolved without a formal GitHub APPROVED review at merge time; explicit peer sign-off for `DEC-010` through `DEC-015` and `docs/ERROR_SHEET.csv` was subsequently completed on `2026-12-11` by `Aayush (@hashincludeaayush, Product and Field Owner)`.

## Index

| ID | Date | Decision in one line | Owner | Reviewed by |
|---|---|---|---|---|
| DEC-000 | Example | Cap message length at 64 tokens | Example | Example |
| DEC-001 | 2026-12-07 | Halt split construction for conflicting normalized-text intents | Data and Evaluation Owner | Pending peer review |
| DEC-002 | 2026-12-07 | Exclude the approved conflicting top-up records and preserve duplicate groups | Data and Evaluation Owner | Pending peer review |
| DEC-003 | 2026-12-08 | Reject deterministic keyword rules for production and proceed to learned models | Baseline and Operating-Point Owner | Superseded by DEC-004 |
| DEC-004 | 2026-12-08 | Re-baseline keyword router with compiled client regex patterns and confirm progression to learned models | Baseline and Operating-Point Owner | Aayush (@hashincludeaayush), 2026-12-11 |
| DEC-005 | 2026-12-09 | Select TF-IDF + 77-intent Logistic Regression at operating point (threshold=0.44, fraud_threshold=0.42) | Baseline and Operating-Point Owner | Superseded by DEC-006 |
| DEC-006 | 2026-12-10 | Select the 0.44/0.42 baseline point from the validation sweep; cause-driven intervention pending | Baseline and Operating-Point Owner | Recorded Aayush review; applicability to current CSV revision indeterminate |
| DEC-007 | 2026-12-11 | Implement DG-002 baseline_v2 (OOS training class + 0.54/0.42 operating point) as R5 cause-driven change | Baseline and Operating-Point Owner | Aayush (@hashincludeaayush), 2026-12-11 |
| DEC-008 | 2026-12-11 | Evaluate baseline_v1 and baseline_v2 on Field A/B and confirm NO-GO product recommendation | Product and Field Owner | Nisha (@Nisha-Kherala), 2026-12-11 |
| DEC-010 | 2026-12-09 | Select Mean Embedding validation operating point at threshold 0.80 | Neural Model Owner | Aayush (@hashincludeaayush), 2026-12-11 |
| DEC-011 | 2026-12-09 | Select BiLSTM validation operating point at threshold 0.90 | Neural Model Owner | Aayush (@hashincludeaayush), 2026-12-11 |
| DEC-012 | 2026-12-09 | Select Mean Embedding as the neural model from Phase 4 validation evidence | Neural Model Owner | Aayush (@hashincludeaayush), 2026-12-11 |
| DEC-013 | 2026-12-09 | Complete a 21-error Phase 5 audit and adopt no intervention | Neural Model Owner | Aayush (@hashincludeaayush), 2026-12-11 |
| DEC-014 | 2026-12-09 | Reconcile R5 as 21 queue-level misroutes, not 30, while retaining 350 intent-level diagnostic errors | Neural Model Owner | Aayush (@hashincludeaayush), 2026-12-11 |
| DEC-015 | 2026-12-11 | Retain Mean Embedding as the neural validation choice while documenting field limitations | Neural Model Owner | Aayush (@hashincludeaayush), 2026-12-11 |

## Entry format

### DEC-000 Cap message length at 64 tokens (EXAMPLE: the decision and its numbers are invented and unrelated to your client terms)

- **Date and owner:** <day>, <name>. **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** numbers from validation split v1, `data/splits/val.csv`, unchanged since commit <hash>.
- **R, Reference first:** no cap: 2.4 seconds per epoch, validation loss 0.61 (`results/val/nocap.json`).
- **O, One change:** cap at 64 tokens: 1.6 seconds per epoch, validation loss 0.61 (`results/val/cap64.json`).
- **V, Verified where we did not tune:** field sample A: no change in the share of messages auto-routed.
- **Alternatives eliminated:** cap at 16 tokens (validation loss 0.70, cuts the end off 9% of messages); cap at 128 tokens (2.3 seconds per epoch, no gain over 64).
- **E, Explain and record:** cap at 64 tokens. It saves a third of the training time and loses nothing we can measure. We revisit it if the bank's own messages turn out longer than the training data.
- **What would change this decision:** <the result that would reopen it>.

### DEC-001 Halt split construction for conflicting normalized-text intents

- **Date and owner:** 2026-12-07, Data and Evaluation Owner. **Reviewed by:** Pending in pull request.
- **P, Partition:** Development input `data/raw/banking77_train.csv`; split not written because the audit found a conflict.
- **R, Reference first:** The normalized-text audit found 31 duplicate groups, 30 same-intent duplicate groups, and 1 conflicting-intent group.
- **O, One change:** Stop `src/data.py` with representative examples instead of deleting or relabeling conflicting records.
- **V, Verified where we did not tune:** The client frozen test and field samples were not read. The conflict was verified in the Banking77 training input only.
- **Alternatives eliminated:** Deleting one row silently (would lose official training evidence); changing one intent label (would override the official `client/intent_to_queue.csv` mapping); retaining both labels in a validation record (would create an ambiguous model target).
- **E, Explain and record:** The conflict is `B77-02003` with text "Has my top up gone through?" (`pending_top_up`) and `B77-03161` with text "Has my top-up gone through?" (`top_up_reverted`). Both normalize to the same text and map to `TOPUPS`, so the conflict is at intent level but not queue level. Split construction remains halted until the team decides whether to change source labels or add an approved data policy.
- **What would change this decision:** A documented team policy or corrected source labels that defines one official intent for this normalized text.

### DEC-002 Exclude the approved conflicting top-up records and preserve duplicate groups

- **Date and owner:** 2026-12-07, Data and Evaluation Owner. **Reviewed by:** Pending in pull request.
- **P, Partition:** Development input `data/raw/banking77_train.csv`, stratified at normalized-text-group level by original intent with seed 42 and a 20% validation target.
- **R, Reference first:** The duplicate audit found 31 normalized duplicate groups: 30 same-intent groups and 1 conflicting-intent group. DEC-001 initially halted construction.
- **O, One change:** Exclude only stable IDs `B77-02003` and `B77-03161`; keep all rows in the 30 same-intent normalized duplicate groups and keep every group on one side of the split.
- **V, Verified where we did not tune:** The split is verified on the Banking77 training input and OOS validation input only. The frozen test and field-sample files are outside `src/data.py` and were not used for model development.
- **Alternatives eliminated:** Excluding all normalized duplicates (would discard valid repeated evidence); using `groupby().first()` (would reduce the 30 same-intent groups); relabeling one record without authority (would override the source labels); retaining the conflict in a split (would create an ambiguous intent target).
- **E, Explain and record:** The approved conflict contains `B77-02003`, text "Has my top up gone through?", intent `pending_top_up`, queue `TOPUPS`, and `B77-03161`, text "Has my top-up gone through?", intent `top_up_reverted`, queue `TOPUPS`. Both normalize to the same text, so both are omitted from modelling. Their original details remain in the duplicate audit. The 30 same-intent groups remain complete and are split as units.
- **What would change this decision:** An explicit TA/client correction to the conflicting intent labels or an approved changed policy for these records.

### DEC-003 Reject deterministic keyword rules for production and proceed to learned models

- **Date and owner:** 2026-12-08, Baseline and Operating-Point Owner. **Reviewed by:** Aayush (@hashincludeaayush, Product and Field Owner), 2026-12-11 (verified regex compilation in `src/keyword_router.py` against `client/keyword_rules.csv` and official metrics in `results/val/keyword.json`).
- **P, Partition:** Validation split `data/splits/val.csv` (`2,095` messages: `159` fraud, `100` out of scope), built under DEC-002.
- **R, Reference first:** All-human baseline (0% auto-routed, 2,095 handed to a person): Rs 12,000 per 1,000 messages, 0 fraud missed, 0 out-of-scope auto-routed, 0% misroute rate (client acceptance ceiling in `client/accept.py`).
- **O, One change:** Implement ordered rule matching from `client/keyword_rules.csv` (first match wins, unmatched routed to `HUMAN`) in `src/keyword_router.py` and evaluate via `client/accept.py score` (preserved in `results/val/keyword_dec003.json`).
- **V, Verified where we did not tune:** Scored on `data/splits/val.csv` (`results/val/keyword_dec003.json`); `data/frozen_test.csv` and field samples were not touched in Phase 1.
- **Alternatives eliminated:** Deploying `client/keyword_rules.csv` as-is (fails 4 of 5 acceptance terms in `results/val/keyword_dec003.json`: auto-routes only 733 of 2,095 messages [35.0% vs. >= 70% limit], misroutes 97 of 733 auto-routed messages [13.2% vs. <= 3% limit], sends 3 of 159 fraud messages to a wrong queue [vs. <= 2 limit], and raises cost to Rs 12,517 per 1,000 messages [vs. < Rs 12,000 limit]); all-human routing (meets safety limits at Rs 12,000 per 1,000 messages, but fails the >= 70% automation target).
- **E, Explain and record:** Deterministic keyword matching achieves 35.0% automation while generating 97 misroutes and 3 missed fraud cases, resulting in Rs 12,517 per 1,000 messages—Rs 517 worse than routing 100% of messages to human agents (`results/val/keyword_dec003.json`). The client's claim that existing keyword rules suffice is disproved on validation; `results/val/keyword_dec003.json` is preserved as our initial Phase 1 run (superseded by `DEC-004` after regex compilation fix), and we proceed to Phase 2 learned classifiers (`src/baseline.py` and `src/neural.py`) with calibrated probability thresholds.
- **What would change this decision:** Nothing for the standalone rule set; however, high-precision `FRAUD` rules from `client/keyword_rules.csv` may be tested as a post-model safety override if learned models miss fraud on validation.

### DEC-004 Re-baseline keyword router with compiled client regex patterns and confirm progression to learned models

- **Date and owner:** 2026-12-08, Baseline and Operating-Point Owner. **Reviewed by:** Aayush (@hashincludeaayush, Product and Field Owner), 2026-12-11 (verified regex compilation in `src/keyword_router.py` against `client/keyword_rules.csv` and official metrics in `results/val/keyword.json`).
- **P, Partition:** Validation split `data/splits/val.csv` (`2,095` messages: `159` fraud, `100` out of scope), built under DEC-002.
- **R, Reference first:** Initial `DEC-003` keyword router run preserved in `results/val/keyword_dec003.json` (which escaped regex operators via `re.escape` and split on `|`), producing `35.0%` auto-routed (`733/2,095`), `13.2%` misroute rate (`97/733`), `3/159` fraud missed, `1/100` out-of-scope auto-routed, and `Rs 12,517` per 1,000 messages; alongside the all-human fallback (`Rs 12,000` per 1,000 messages, `0%` auto-routed).
- **O, One change:** Fix `src/keyword_router.py` per PR review findings to compile complete rule patterns from `client/keyword_rules.csv` directly as regular expressions (`re.compile(..., flags=re.IGNORECASE)`) without splitting or escaping regex operators, and regenerate `results/val/keyword.csv` and `results/val/keyword.json`.
- **V, Verified where we did not tune:** Scored on `data/splits/val.csv` via `client/accept.py score` (`results/val/keyword.json`); `data/frozen_test.csv` and field samples were not touched.
- **Alternatives eliminated:** Keeping escaped literal matching from `DEC-003` (`results/val/keyword_dec003.json`, invalidated by PR review because it breaks valid regex rules in `client/keyword_rules.csv` and artificially depresses automation to `35.0%`); deploying the corrected regex router in production (passes automation coverage at `1,522/2,095` [`72.6%` vs. `>= 70%` target] and out-of-scope safety at `2/100` [`2.0%` vs. `<= 10/100` limit], but fails fraud safety with `58/159` fraud messages sent to a wrong queue [`36.5%` vs. `<= 2/159` limit], fails precision with `352/1,522` misroutes [`23.1%` vs. `<= 3%` limit], and drives cost to `Rs 65,373` per 1,000 messages vs. `< Rs 12,000` limit in `results/val/keyword.json`); routing 100% of messages to `HUMAN` (`Rs 12,000` per 1,000 messages, `0%` automation).
- **E, Explain and record:** Compiling the client's complete regex patterns restores true rule behavior: automation rises to `72.6%` (`1,522/2,095`), and the `23.1%` misroute rate (`352/1,522`) empirically confirms the client's operational claim that roughly one in five auto-routed messages lands in the wrong queue. However, aggressive regex matching routes `58/159` fraud messages to non-fraud queues, inflating cost to `Rs 65,373` per 1,000 messages (`results/val/keyword.json`). This corrected result replaces `DEC-003` as our valid Stage 1 baseline, and we proceed to Stage 2 TF-IDF + Logistic Regression (`src/baseline.py`) with calibrated probability thresholds.
- **What would change this decision:** Nothing for standalone deployment of `client/keyword_rules.csv`; individual high-precision `FRAUD` regex patterns may still be tested as a post-model guardrail if learned classifiers miss fraud on validation.

### DEC-005 Select TF-IDF + 77-intent Logistic Regression at operating point (threshold=0.44, fraud_threshold=0.42)

- **Date and owner:** 2026-12-09, Baseline and Operating-Point Owner. **Reviewed by:** Pending in pull request.
- **P, Partition:** Validation split `data/splits/val.csv` (`2,095` messages: `159` fraud, `100` out of scope), trained exclusively on `data/splits/train.csv` (`8,006` rows, `seed=42`).
- **R, Reference first:** Corrected Stage 1 regex keyword router (`DEC-004`, `results/val/keyword.json`, commit `029f799`): `1,522` of `2,095` messages auto-routed (`72.65%`), `352` of `1,522` misroutes (`23.13%`), `58` of `159` fraud messages sent to a wrong queue, `2` of `100` out-of-scope messages auto-routed, `573` handed to `HUMAN`, cost `Rs 65,372.79` per 1,000 messages (2 of 5 client terms passed); alongside the all-human fallback (`Rs 12,000` per 1,000 messages, `0%` auto-routed).
- **O, One change:** Fit TF-IDF `(1, 2)` n-grams + regularized Logistic Regression (`C=3.0`) across all 77 Banking77 intents (`models/baseline_v1.joblib`), sum class probabilities into the 7 bank queues, and apply confidence threshold `0.44` with asymmetric fraud threshold `0.42` (`results/val/baseline_before_r5.csv`).
- **V, Verified where we did not tune:** Scored on `data/splits/val.csv` via `client/accept.py score` (`results/val/baseline_before_r5.json`, commit `e23745e`) and compared with `results/val/baseline_sweep.csv`; `data/frozen_test.csv` and field samples were not touched.
- **Alternatives eliminated:**
  1. `threshold=0.40, fraud_threshold=0.42` (`results/val/baseline_sweep.csv`): `85.35%` auto-routed, `2.40%` misroutes, `8` of `100` OOS auto-routed, `Rs 5,443.44` per 1,000, but fails fraud safety with `3` of `159` fraud missed.
  2. `threshold=0.46, fraud_threshold=0.42` (`results/val/baseline_sweep.csv`): passes all terms (`80.53%` auto-routed, `1.54%` misroutes, `1` of `159` fraud missed, `6` of `100` OOS auto-routed), at `Rs 3,788.07` per 1,000.
  3. `threshold=0.50, fraud_threshold=0.42` (`results/val/baseline_sweep.csv`): passes all terms (`77.57%` auto-routed, `1.23%` misroutes, `1` of `159` fraud missed, `5` of `100` OOS auto-routed), at `Rs 4,028.64` per 1,000.
  4. `threshold=0.60, fraud_threshold=0.42` (`results/val/baseline_sweep.csv`): `0` fraud missed, `0.97%` misroutes, `4` of `100` OOS auto-routed, `Rs 3,979.00` per 1,000, but fails the `>= 70%` automation requirement at `69.07%`.
  5. All-human fallback (`0%` auto-routed, `2,095` handed to a person): `0` fraud missed and `0%` misroutes, but fails the `>= 70%` automation requirement at `Rs 12,000` per 1,000 messages.
- **E, Explain and record:** The initial `(threshold=0.44, fraud_threshold=0.42)` run passes all 5 validation guides in `results/val/baseline_before_r5.json`: `1,714` of `2,095` auto-routed (`81.81%`), `30` of `1,714` misroutes (`1.75%`), `2` fraud messages missed, `7` of `100` OOS auto-routed, and cost `Rs 4,664.44` per 1,000. Its error analysis and follow-up are recorded in DEC-006.
- **What would change this decision:** A tagged validation-error review identifying an operating point that improves cost and/or safety without violating any client guide.

### DEC-006 Select the 0.44/0.42 baseline point from the validation sweep; cause-driven intervention pending

- **Date and owner:** 2026-12-10, Baseline and Operating-Point Owner. **Recorded review:** Aayush (@hashincludeaayush, Product and Field Owner), 2026-12-11 (the entry states that all 30 tagged rows in `docs/ERROR_SHEET_baseline.csv`, `results/val/baseline.json` at `0.44/0.42`, and sweep metrics in `results/val/baseline_sweep.csv` were verified). The repository identifies no commit or blob hash for the CSV revision reviewed, so it does not conclusively bind the review to the exact current revision; review applicability is indeterminate.
- **P, Partition:** Validation split `data/splits/val.csv` (`2,095` messages: `159` fraud, `100` out of scope), trained exclusively on `data/splits/train.csv`.
- **R, Reference first:** The previous `0.54/0.42` operating point (`results/val/baseline.csv`, `results/val/baseline.json`, commit `fbc2e48`) auto-routed `1,554` messages (`74.18%`), with `16` misroutes, `0` fraud missed, `5` OOS auto-routes, and cost `Rs 3,404.30` per 1,000. The `0.44/0.42` candidate (`results/val/baseline_before_r5.csv`, `results/val/baseline_before_r5.json`, commit `e23745e`) auto-routed `1,714` messages (`81.81%`), with `30` misroutes, `2` fraud missed, `7` OOS auto-routes, and cost `Rs 4,664.44` per 1,000. The 30 most-confident queue-level misroutes are recorded in `docs/ERROR_SHEET_baseline.csv`; `docs/ERROR_SHEET.csv` is a separate 21-row Mean Embedding Phase 5 audit.
- **O, One change:** Select `0.44/0.42` from the aggregate validation threshold sweep because it gives the highest automation among candidates passing all five validation guides. This is an operating-point choice based on sweep metrics, not a model or routing intervention selected from error causes.
- **V, Verified where we did not tune:** The threshold candidates and metrics are in `results/val/baseline_sweep.csv`; predictions and scores use `data/splits/val.csv` (`results/val/baseline.csv`, `results/val/baseline.json`). Frozen-test data and field samples were not used.
- **Alternatives considered:** `0.46/0.42` passes the guides with `80.53%` automation, `1` fraud missed, and cost `Rs 3,788.07` per 1,000; `0.50/0.42` passes with `77.57%` automation, `1` fraud missed, and cost `Rs 4,028.64`; `0.54/0.42` passes with `74.18%` automation, `0` fraud missed, and cost `Rs 3,404.30`. The selected point favors automation, with higher cost and two fraud misses than `0.54/0.42`.
- **E, Explain and record:** The baseline sheet has 30 tagged rows: `18` `two_queues`, `7` `oos_as_banking`, `2` `fraud_signal_missed`, `1` `unseen_word`, `1` `negation`, and `1` `other`. It records `Aayush` in the reviewer column. These tags describe the selected validation error sample; they do not establish that a cause-specific intervention was tested. No such intervention is included in this decision, so R5's tag-driven change and before/after evidence remain incomplete. The new sheet revision was pushed after the prior PR approval; the applicability of the recorded review to that exact revision is indeterminate because no CSV commit or blob hash is identified.
- **What would change this decision:** A separately documented, cause-targeted validation experiment with a prediction written before the change, unchanged validation/scorer protocol, and measured before/after results. Do not use frozen-test results for tuning.

### DEC-007 Implement DG-002 baseline_v2 (OOS training class + 0.54/0.42 operating point) as R5 cause-driven change

- **Date and owner:** 2026-12-11, Baseline and Operating-Point Owner (Nisha, `@Nisha-Kherala`). **Reviewed by:** Aayush (@hashincludeaayush, Product and Field Owner), 2026-12-11.
- **P, Partition:** The canonical shared training split, `data/splits/train.csv`, contains `8,006` Banking77 messages and has `20` normalized-text overlaps with `data/frozen_test.csv`, as documented in DG-001. Separately, `baseline_v2` adds the `100` OOS examples in `data/oos_train.csv` as an internal `OUT_OF_SCOPE` class under DG-002. DG-002 is an interim TA/Client proxy decision recorded by Harsh acting as proxy; this repository does not establish actual TA/Client approval of DG-002. The separate OOS training set has zero normalized-text overlaps with the checked evaluation datasets (`data/splits/val.csv`, `data/field_a.csv`, `data/field_b.csv`, and `data/frozen_test.csv`). `baseline_v1` (`models/baseline_v1.joblib`, `results/val/baseline.json`) remains unchanged as the reference baseline.
- **R, Reference first:** `baseline_v1` at `0.44/0.42` (`results/val/baseline.json`, `results/val/baseline_before_r5.json`): `1,714` auto-routed (`81.81%`), `30` misroutes (`1.75%`), `2` fraud missed (`Rs 4,080` fraud+misroute cost), `7` OOS auto-routed (`Rs 280`), `381` handed to `HUMAN`, cost `Rs 4,664.44` per 1,000. Its 30 tagged misroutes in `docs/ERROR_SHEET_baseline.csv` contain `18` `two_queues`, `7` `oos_as_banking` (including 1 routed to `FRAUD`), `2` `fraud_signal_missed` (`B77-08786`, `B77-01553`), `1` `unseen_word`, `1` `negation`, and `1` `other`.
- **Pre-run prediction (R5):** Training an explicit `out_of_scope` class from `data/oos_train.csv` (mapped to `HUMAN`) and raising the general confidence threshold from `0.44` to `0.54` (keeping `fraud_threshold=0.42`) is predicted to cut `oos_as_banking` auto-routes from `7` to `4–5`, eliminate both `fraud_signal_missed` errors (`2` → `0`), halve overall misroutes (`30` → `~15`), and reduce total validation cost by `~Rs 1,200` per 1,000 while keeping automation above `73%`.
- **O, One change:** Implement `src/baseline_v2.py` per `DG-002` (`8,106` training rows across 78 classes with `out_of_scope -> HUMAN`), save `models/baseline_v2.joblib`, sweep validation thresholds in `results/val/baseline_v2_sweep.csv` / `results/baseline_v2_tradeoff.png`, and select `(threshold=0.54, fraud_threshold=0.42)`.
- **V, Verified where we did not tune:** Scored on unchanged `data/splits/val.csv` via `client/accept.py score` (`results/val/baseline_v2.json`). Neither `data/oos_val.csv` nor `data/frozen_test.csv` was used in training.
- **Alternatives eliminated:**
  1. `baseline_v2` at `0.44/0.42` (`results/val/baseline_v2_sweep.csv`): lowers OOS auto-routes from `7` to `5` and misroutes from `30` to `28`, but leaves `2/159` fraud missed (zero margin on the limit of 2) at `Rs 4,666.35` per 1,000.
  2. `baseline_v2` at `0.46/0.42` (`results/val/baseline_v2_sweep.csv`): `80.19%` auto-routed, `23` misroutes (`1.37%`), `5` OOS auto-routed, `Rs 3,770.88` per 1,000, but still misses `1/159` fraud message.
  3. `baseline_v2` at `0.60/0.42` (`results/val/baseline_v2_sweep.csv`): `0` fraud missed and `4` OOS auto-routed, `Rs 4,001.91` per 1,000, but fails the `>= 70%` automation floor at `68.88%`.
  4. Retaining `baseline_v1` at `0.54/0.42` (`results/val/reproducibility/tfidf_lr_score.json`, `Rs 3,404.30`): eliminates fraud misses (`0/159`), but leaves `5/100` OOS auto-routed and `16` misroutes. (Also note: `docs/VALIDATION_MODEL_COMPARISON.md` cites `0.55/0.45`, which is not in `THRESHOLD_GRID` (`0.40..0.70` step `0.02`); the retained `fbc2e48` / `reproducibility/tfidf_lr_score.json` numbers match `0.54/0.42`.)
- **E, Explain and record:** In `results/val/baseline_v2.json`, `baseline_v2` (`0.54/0.42`) achieves `1,552/2,095` auto-routed (`74.08%`), `15` misroutes (`0.97%`), `0/159` fraud missed, `4/100` OOS auto-routed, and cost **`Rs 3,396.66` per 1,000** (all 5 client validation terms PASS), saving `Rs 1,267.78` per 1,000 versus `baseline_v1` (`0.44/0.42`, `Rs 4,664.44`).
- **What would change this decision:** Frozen-test evaluation (`results/final/`), once authorized, or representative field evidence showing a calibrated fraud threshold below `0.42` reduces field fraud misses without breaking precision.

### DEC-008 Evaluate baseline_v1 and baseline_v2 on Field A and Field B and confirm NO-GO product recommendation

- **Date and owner:** 2026-12-11, Product and Field Owner (Aayush, `@hashincludeaayush`). **Reviewed by:** Nisha (`@Nisha-Kherala`, Baseline and Operating-Point Owner), 2026-12-11.
- **P, Partition:** Evaluation-only field samples `data/field_a.csv` (`360` messages, `90` fraud, `0` OOS) and `data/field_b.csv` (`40` messages, `7` fraud, `5` OOS; `100%` raw agreement, Cohen's `kappa = 1.00` in `results/field/field_b_agreement.json`). Neither sample was used for training or threshold selection.
- **R, Reference first:** Previously only Mean Embedding (`0.80`) had field scores (`results/field/field_a_scores.json`: `45.28%` auto, `16/90` fraud wrong-queue, `Rs 98,011.11`/1,000; `results/field/field_b_scores.json`: `40.00%` auto, `1/7` fraud wrong-queue, `1/5` OOS auto-routed, `Rs 60,200.00`/1,000), while the TF-IDF baseline had no field evaluation (`docs/PRD.md`, `README.md`).
- **O, One change:** Run `src/evaluate_field_baseline.py` and `client/accept.py score` on `models/baseline_v1.joblib` (`0.44/0.42`) and `models/baseline_v2.joblib` (`0.54/0.42`) against Field A and Field B, and review every missed field fraud error (`results/field/*_fraud_errors.csv`).
- **V, Verified where we did not tune:** Official scorer outputs in `results/field/a_baseline.json`, `results/field/b_baseline.json`, `results/field/a_baseline_v2.json`, and `results/field/b_baseline_v2.json`; `data/frozen_test.csv` was not accessed.
- **Alternatives eliminated:**
  1. Deploying `baseline_v1` (`0.44/0.42`): fails Field A (`9/90` fraud missed, `11.9%` misroutes, `46.7%` auto, `Rs 58,622`/1,000) and Field B (`2/7` fraud missed, `22.2%` misroutes, `45.0%` auto, `Rs 110,600`/1,000).
  2. Deploying `baseline_v2` (`0.54/0.42`): cuts Field A fraud misses to `1/90` (`PASS`, `Rs 14,689`/1,000, `3.1%` misroutes), but coverage drops to `26.7%` on out-of-domain phrasing, and Field B still misses `2/7` Hinglish fraud messages (`B05` SIM-swap transfer fraud → `TRANSFERS`, `B06` ATM cash fraud → `CASH`, `Rs 111,800`/1,000).
  3. Deploying Mean Embedding (`0.80`): fails both Field A (`16/90` fraud missed, `Rs 98,011`/1,000) and Field B (`1/7` fraud missed, `Rs 60,200`/1,000).
- **E, Explain and record:** **Product decision remains NO-GO for real-bank or customer deployment.** All evaluated models (TF-IDF `baseline_v1`, `baseline_v2`, and Mean Embedding) fail field automation and Hinglish/out-of-domain fraud safety on Field A and Field B. Keep the predictor CLI strictly as a teaching prototype until representative field coverage, multilingual/Hinglish fraud handling, and authorized frozen-test gates are resolved.
- **What would change this decision:** Representative banking traffic evaluation + Hinglish/code-mixed fraud training/guardrails + authorized frozen-test evaluation passing all 5 client terms.
### DEC-010 Select Mean Embedding validation operating point

- **Date and owner:** 2026-12-09, Neural Model Owner. **Reviewed by:** Aayush (@hashincludeaayush, Product and Field Owner), 2026-12-11 (verified sweep rows in `results/neural/phase3/mean_embedding/threshold_results.csv` and official validation score in `results/val/neural.json` / `results/val/mean_embedding_predictions.json`).
- **R, Reference first:** Threshold 0.50 produced 91.12% coverage (1,909/2,095), 4.19% misroute rate (80/1,909), 10 fraud wrong-queue routes, 24 OOS auto-routes, and Rs 12,139.38 cost per 1,000 in `results/neural/phase3/mean_embedding/threshold_results.csv`.
- **O, One change:** Test thresholds 0.20 through 0.90 and select an independent Mean Embedding operating point using validation results only.
- **V, Verified where we did not tune:** All measured alternatives come from `results/neural/phase3/mean_embedding/threshold_results.csv`; no frozen-test or field-sample result was used.
- **Alternatives eliminated:** Threshold 0.60 (86.78% coverage, 2.64% misroutes, 7 fraud wrong-queue routes, 14 OOS auto-routes, Rs 9,185.68 cost) for lower coverage than the selected point even though it meets the validation safety limits; threshold 0.70 (81.58% coverage, 1.93% misroutes, 5 fraud wrong-queue routes, 11 OOS auto-routes, Rs 7,614.32 cost) for 5.68 percentage points less coverage than threshold 0.80; threshold 0.90 (64.49% coverage, 0.67% misroutes, 0 fraud wrong-queue routes, 3 OOS auto-routes, Rs 4,433.41 cost) because it falls below 70% validation coverage.
- **E, Explain and record:** Threshold 0.80 selected: 75.89% coverage (1,590/2,095), 1.32% misroutes (21/1,590), 1 fraud wrong-queue route, 9 OOS auto-routes, and Rs 4,248.21 cost per 1,000. It is the highest-coverage alternative among the validation-safe candidates and meets the validation-side equivalents of all five acceptance terms. No additional fraud rule was added. `OUT_OF_SCOPE` remains HUMAN.
- **What would change this decision:** A new committed validation result or approved frozen-test policy could reopen this decision; frozen-test results are not used to tune the threshold.

### DEC-011 Select BiLSTM validation operating point

- **Date and owner:** 2026-12-09, Neural Model Owner. **Reviewed by:** Aayush (@hashincludeaayush, Product and Field Owner), 2026-12-11 (verified sweep rows in `results/neural/phase3/bilstm/threshold_results.csv` and official score in `results/val/bilstm_predictions.json`).
- **P, Partition:** Phase 2 BiLSTM checkpoint from `results/neural/phase2/bilstm/best_model.pt`; probabilities and queue aggregation evaluated only on `data/splits/val.csv` (2,095 messages: 159 fraud, 100 out of scope).
- **R, Reference first:** Threshold 0.50 produced 93.46% coverage (1,958/2,095), 6.03% misroutes (118/1,958), 13 fraud wrong-queue routes, 33 OOS auto-routes, and Rs 15,448.21 cost per 1,000 in `results/neural/phase3/bilstm/threshold_results.csv`.
- **O, One change:** Test thresholds 0.20 through 0.90 and select an independent BiLSTM operating point using validation results only.
- **V, Verified where we did not tune:** All measured alternatives come from `results/neural/phase3/bilstm/threshold_results.csv`; no frozen-test or field-sample result was used.
- **Alternatives eliminated:** Threshold 0.80 (83.44% coverage, 2.46% misroutes, 9 fraud wrong-queue routes, 8 OOS auto-routes, Rs 11,400.48 cost) has better coverage but leaves the fraud wrong-queue validation count above the validation-side limit of 2/159; threshold 0.70 (87.40% coverage, 3.11% misroutes, 10 fraud wrong-queue routes, 11 OOS auto-routes, Rs 12,147.02 cost) exceeds the 3% misroute limit and the fraud/OOS/fraud-safety trade-off; threshold 0.90 is the selected defensible point because it reaches 77.47% coverage while giving the lowest measured misroute rate and cost among the remaining alternatives, although the validation fraud wrong-queue count remains 6.
- **E, Explain and record:** Threshold 0.90 selected: 77.47% coverage (1,623/2,095), 1.23% misroutes (20/1,623), 6 fraud wrong-queue routes, 2 OOS auto-routes, and Rs 8,813.37 cost per 1,000. It meets validation-side coverage, misroute, OOS, and cost limits, but remains above the validation-side fraud wrong-queue limit of 2/159. No additional fraud rule was added. `OUT_OF_SCOPE` remains HUMAN.
- **What would change this decision:** A committed improved BiLSTM fraud safety result, or an approved project fraud guardrail, would reopen this decision. Frozen-test results are not used to tune the threshold.

### DEC-012 Select Mean Embedding as the neural model

- **Date and owner:** 2026-12-09, Neural Model Owner. **Reviewed by:** Aayush (@hashincludeaayush, Product and Field Owner), 2026-12-11 (verified Phase 4 comparison in `results/val/model_comparison.csv` and official scores).
- **P, Partition:** Phase 2 checkpoints and independent Phase 3 thresholds evaluated on `data/splits/val.csv` (2,095 messages: 159 fraud, 100 out of scope). Phase 4 queue predictions use Mean Embedding threshold 0.80 and BiLSTM threshold 0.90.
- **R, Reference first:** Mean Embedding had best validation loss 0.6907289 at epoch 20, queue accuracy 74.89%, intent accuracy 69.07%, macro F1 0.7923, 1 fraud wrong-queue route, 9 OOS auto-routes, 21/1,590 misroutes (1.32%), 75.89% coverage, and Rs 4,248.21 cost per 1,000.
- **O, One change:** Compare the two neural checkpoints and select one final neural model using validation-loss, accuracy, macro F1, per-intent F1, OOS safety, fraud safety, routing precision, coverage, and cost.
- **V, Verified where we did not tune:** Official metrics use `client/accept.py` on `results/val/mean_embedding_predictions.csv` and `results/val/bilstm_predictions.csv`; diagnostic intent metrics use the saved 78-class probabilities and are reported separately. Frozen test and field samples were not used.
- **Alternatives eliminated:** BiLSTM was eliminated as the safer final neural choice despite its lower validation loss (0.6544565 at epoch 10), higher intent accuracy (70.12%), queue accuracy (76.52%), macro F1 (0.7969), higher coverage (77.47%), fewer overall misroutes (20/1,623, 1.23%) and fewer OOS auto-routes (2/100). Its 6 fraud wrong-queue routes fail the validation-side diagnostic limit of 2/159 and cost Rs 8,813.37, which is also more than twice Mean Embedding's cost. Mean Embedding led on 41 of 78 intent classes, and tie or loss counts for the remaining classes did not offset the stronger fraud and cost evidence.
- **E, Explain and record:** Select Mean Embedding as the preferred neural architecture. It meets the validation-side equivalents of all five diagnostic terms: 1 fraud wrong-queue route, 9 OOS auto-routes, 1.32% misroutes among 1,590 auto-routes, 75.89% coverage, and Rs 4,248.21 cost per 1,000. The selection is only among the neural candidates; it does not supersede the common cross-system validation comparison (`docs/VALIDATION_MODEL_COMPARISON.md`), which reports TF-IDF + Logistic Regression as strongest overall. Neither result is a deployment approval or frozen-test acceptance.
- **What would change this decision:** A committed, validation-supported improvement to BiLSTM fraud safety or a future result that changes the safety/coverage/cost trade-off would reopen this decision. Frozen-test results must not be used to revise the threshold or model choice before they are evaluated as final evidence.

### DEC-013 Complete Phase 5 error analysis and adopt no intervention

- **Date and owner:** 2026-12-09, Neural Model Owner. **Reviewed by:** Aayush (@hashincludeaayush, Product and Field Owner), 2026-12-11 (reviewed all 21 misroute rows and cause tags in `docs/ERROR_SHEET.csv`).
- **P, Partition:** Selected Mean Embedding checkpoint at threshold 0.80; gold `data/splits/val.csv` (2,095 rows); original Phase 4 predictions `results/val/mean_embedding_predictions.csv`.
- **R, Reference first:** The official scorer found 21 routing misroutes among 1,590 auto-routed messages: 1 fraud wrong-queue route, 9 OOS auto-routes, 21 overall misroutes, 75.89% coverage, and Rs 4,248.21 cost per 1,000. This is fewer than the project's 30-example requirement.
- **O, One change:** Read and tag all 21 genuine queue-level routing misroutes and use no model or inference change as the one controlled Phase 5 intervention.
- **V, Verified where we did not tune:** The error sheet is `docs/ERROR_SHEET.csv`. Before and after predictions are separate copies in `results/val/phase5_before_predictions.csv` and `results/val/phase5_after_predictions.csv`. The official scorer produced identical 1 fraud wrong-queue, 9 OOS auto-routes, 21 overall misroutes, 1,590 auto-routes and Rs 4,248.21 cost before and after.
- **Alternatives eliminated:** A 30-row sheet (would require fabricated or duplicate examples); a fraud rule (only 1 observed fraud misroute was demonstrated, not enough evidence for a narrowly supported rule); an OOS keyword rule (the 9 OOS examples are textually diverse and the model routed them with high queue confidence); a threshold change (the project threshold remains 0.80 and no validation evidence supports changing it).
- **E, Explain and record:** The 21 available errors divide into `oos_as_banking` 9/21 (42.86%), `two_queues` 10/21 (47.62%), `fraud_signal_missed` 1/21 (4.76%), and `other` 1/21 (4.76%). The strongest recurring pattern is OOS misrouting. There is no narrow recurring wording or confident rule supported by the 9 diverse examples. One possible fraud-related failure has high business significance, but it is a single example and does not justify inventing a fraud rule. Therefore no routing behavior was changed.
- **What would change this decision:** A recurring, evidence-backed OOS pattern or multiple validated fraud misroutes would support an intervention; an approved threshold or routing safeguard would require a new decision entry. The 30-example R5 requirement remains unsatisfied unless 30 genuine routing misroutes become available in a later evidence-supported sample.

### DEC-014 Reconcile R5 and retain the queue-level definition

- **Date and owner:** 2026-12-09, Neural Model Owner. **Reviewed by:** Aayush (@hashincludeaayush, Product and Field Owner), 2026-12-11 (verified diagnostic counts in `results/val/phase5_r5_audit.md` and `results/val/phase5_diagnostic_counts.csv`).
- **P, Partition:** Mean Embedding 78-class probabilities and queue predictions at threshold 0.80, compared with `data/splits/val.csv` (2,095 rows).
- **R, Reference first:** Diagnostic reconciliation found 1,745 correct intent predictions and 350 incorrect intent predictions; 1,569 correctly routed auto messages, 21 queue-level misroutes, 505 HUMAN decisions, 9 OOS auto-routes, and 1 fraud wrong-queue route.
- **O, One change:** Preserve the repository's queue-level R5 definition instead of expanding "misroute" to include all incorrect intent predictions.
- **V, Verified where we did not tune:** The audit is saved at `results/val/phase5_r5_audit.md` and the diagnostic count table is `results/val/phase5_diagnostic_counts.csv`. The official queue misroute count comes from `client/accept.py` and remains 21.
- **Alternatives eliminated:** A 30-row sheet formed from 350 intent-level errors (would mix intent-only, queue-correct, and routing results under the wrong requirement); duplicate or fabricated rows (would violate the 30 genuine-example requirement); treating HUMAN decisions as wrong queues (would conflict with the project scorer).
- **E, Explain and record:** R5 remains `PARTIALLY COMPLETE`. Intent-level diagnostics confirm 350 broad prediction errors and 122 intent-only errors with a correct auto-routed queue, but the repository explicitly defines R5 validation misroutes as `predicted queue != gold queue` among auto-routed messages. Only 21 distinct examples satisfy that definition, so no defensible 30-row queue-misroute sheet exists in this validation set.
- **What would change this decision:** A future validation set or model with at least 30 genuine queue misroutes could satisfy R5; an officially approved broader intent-error definition could reopen the interpretation.

### DEC-015 Retain Mean Embedding as the neural validation choice while documenting field limitations

- **Date and owner:** 2026-12-11, Neural Model Owner. **Reviewed by:** Aayush (@hashincludeaayush, Product and Field Owner), 2026-12-11 (verified Field A & B official scores and reviewed fraud error breakdowns in `results/field/field_a_fraud_errors.csv` and `field_b_fraud_errors.csv`).
- **P, Partition:** Mean Embedding checkpoint at its validation-selected threshold of 0.80; validation results are from `data/splits/val.csv`, and Field A and Field B remain separate evaluation-only samples.
- **R, Reference first:** Validation: 75.89% coverage, 21/1,590 misroutes (1.32%), 1/159 fraud wrong-queue, and Rs 4,248.21 per 1,000 (`results/val/mean_embedding_predictions.json`). Field A: 45.28% coverage, 23/163 misroutes (14.11%), and 16/90 fraud wrong-queue (`results/field/field_a_scores.json`). Field B: 40.00% coverage, 3/16 misroutes (18.75%), and 1/7 fraud wrong-queue (`results/field/field_b_scores.json`).
- **O, One change:** Make no model, threshold, or routing change from field results; record field performance as a generalisation limitation.
- **V, Verified where we did not tune:** Field A and B were scored separately using the selected Mean Embedding checkpoint and threshold 0.80. No field examples were used for training, threshold selection, or model selection. No frozen-test evaluation is claimed here.
- **Alternatives eliminated:** Retuning on field data (would violate the evaluation-only policy); claiming field safety from the small Field B sample (1/7 fraud errors is too small for a stable rate); treating the neural selection as the overall system selection (the common validation comparison, `docs/VALIDATION_MODEL_COMPARISON.md`, separately reports TF-IDF + Logistic Regression as strongest overall).
- **E, Explain and record:** Retain Mean Embedding as the selected neural validation baseline, not as evidence of safe field or production performance. Field A and B show materially lower coverage and higher misroute and fraud-error rates than validation. Field B's 40/40 reviewer agreement (κ=1.00) does not establish label correctness or population representativeness.
- **What would change this decision:** New approved, representative, privacy-safe data and validation evidence may support a future model or threshold decision. Field samples and frozen-test results must not be used to tune this selection.


### DG-001 — Train–Frozen-Test Overlap Disposition

**Status:** Approved — Interim TA/Client Proxy Decision

**Decision owner:** Harsh, acting as interim TA/Client proxy

**Date:** 11 December 2026

**Context**

The data audit identified 20 normalized-text overlaps between the canonical training and frozen-test datasets. Nineteen pairs have matching labels. One pair has conflicting labels:

- Training: `B77-03735` — ACCOUNT / `edit_personal_details`
- Frozen test: `T0804` — OUT_OF_SCOPE / `out_of_scope`

**Decision**

1. Retain all canonical datasets unchanged.
2. Document all 20 overlapping pairs and explicitly flag the conflicting pair.
3. Permit one controlled frozen-test evaluation only after the evaluation protocol and reporting treatment are documented.
4. Do not use frozen-test results for training, tuning, threshold selection, or model selection.
5. Disclose the overlap limitation and its potential effect on evaluation metrics in the final report.
6. The actual TA/Client subsequently verbally confirmed the overlap disposition, as recorded in DG-004; the confirmation date was not recorded.

**Rationale**

This approach preserves dataset integrity, makes the known overlap transparent, and prevents frozen-test information from influencing model development.

**Approval limitation**

This is an interim decision made by Harsh acting as TA/Client proxy because the actual TA/client is unavailable. It must not be represented as personal approval from the actual TA/client.

#### Consolidated frozen-test audit addendum — 11 December 2026

This addendum records a read-only audit. DG-001 is the historical interim proxy decision. A subsequent actual TA/Client verbal confirmation of the overlap disposition, reported by the Data and Evaluation Owner, is recorded in DG-004; the confirmation date was not recorded. This verbal confirmation is not written authorization to execute frozen-test evaluation; separate explicit written authorization is still required. No datasets, labels, checkpoints, or historical results were changed for this audit.

**Training/frozen-test overlaps**

An independent comparison of normalized text in `data/splits/train.csv` and `data/frozen_test.csv` found 20 pairs. Nineteen have matching intent and queue labels; one has conflicting labels.

| Training ID / frozen-test ID | Label status |
|---|---|
| B77-03104 / T0133 | Match |
| B77-07170 / T0186 | Match |
| B77-02064 / T0376 | Match |
| B77-03117 / T0607 | Match |
| B77-02331 / T0718 | Match |
| B77-09679 / T0724 | Match |
| B77-02316 / T0778 | Match |
| B77-03735 / T0804 | Conflict |
| B77-01723 / T0825 | Match |
| B77-02322 / T0997 | Match |
| B77-03714 / T1113 | Match |
| B77-07532 / T1125 | Match |
| B77-07697 / T1169 | Match |
| B77-02317 / T1371 | Match |
| B77-08546 / T2382 | Match |
| B77-04477 / T2432 | Match |
| B77-04577 / T2607 | Match |
| B77-08574 / T2820 | Match |
| B77-08526 / T3072 | Match |
| B77-07973 / T3335 | Match |

**Validation/frozen-test overlaps**

An independent comparison of normalized text in `data/splits/val.csv` and `data/frozen_test.csv` verified six distinct pairs. All six have matching intent and queue labels.

| Validation ID / frozen-test ID | Label status |
|---|---|
| B77-06985 / T0248 | Match |
| B77-01164 / T1092 | Match |
| B77-02298 / T1591 | Match |
| B77-09922 / T2520 | Match |
| B77-08516 / T2639 | Match |
| B77-06765 / T2835 | Match |

The comparisons normalized text in memory and reported only IDs and labels; message contents are not reproduced here. Since validation results were used for threshold selection and model comparison, the six validation overlaps limit the independence of those results from the frozen test.

**Unresolved conflicting-label pair**

Training record B77-03735 has intent `edit_personal_details` and queue `ACCOUNT`. Frozen-test record T0804 has intent `out_of_scope` and queue `OUT_OF_SCOPE`. The label interpretation remains unresolved. DG-001 and the verbal confirmation recorded in DG-004 do not determine which label is correct. Neither label should be changed or treated as authoritative based on this audit.

**Model-specific training and validation exposure**

| Model | Training exposure | Validation exposure and provenance |
|---|---|---|
| Keyword router | Rules-based; no learned training set. | Its validation comparison includes the six validation overlaps. |
| TF-IDF + Logistic Regression | The training code fits on the supplied full training dataframe, which contains the 20 overlapping records. The saved model has no run manifest binding its exact training invocation to a training-data hash. | Threshold selection and model comparison use validation data containing the six overlaps. |
| Mean Embedding | All 20 training-overlap IDs are present in the 8,106-row derived neural training dataset (8,006 Banking77 rows plus 100 OOS training rows). The OOS training data has no normalized-text match to frozen test. Exact checkpoint-to-run provenance is incomplete. | The validation-based threshold and neural model selection use validation data containing the six overlaps. Mean Embedding is the selected neural model. |
| BiLSTM | Uses the same Phase 2 neural training pipeline, so its derived training inputs contain the 20 overlapping records. Exact checkpoint-to-run provenance is incomplete. | Validation results include the six overlaps. BiLSTM was not selected. |

The neural data audit records the source-data hashes and states that the frozen-test file was not read during dataset preparation. This does not negate the duplicated-text exposure through training and validation. Neural artifacts were committed in `3e81fdf`; that is an implementation/artifact commit, not proof of the exact training invocation. The inference-freeze and field-run manifests record the training commit and timestamp as unknown or unrecoverable. TF-IDF likewise lacks a run manifest linking its saved model to a specific training-data hash.

**TF-IDF threshold provenance**

The retained evidence at commit `fbc2e48` supports a confidence threshold of `0.54` and fraud threshold of `0.42`: `src/config.py` records these settings, and the retained validation score reports 1,554 auto-routed messages, 16 misroutes, no fraud wrong-queue predictions, 5 OOS auto-routes, and cost of ₹3,404.30 per 1,000.

The PR #18 validation-comparison merge commit is `369bf06eb5ab747e42ed0c636e57f2ff6e4b729e` (Git metadata identifies it as “Merge pull request #18 from hashincludeaayush/data_eval_owner_harsh”). Its comparison report shows `0.55` / `0.45` and different metrics. The `0.55` / `0.45` comparison result remains unreconciled with the retained `fbc2e48` evidence; they must not be represented as the same evaluation.

**Frozen-test hash provenance**

The scorer's expected SHA256 is `6f0c377fd64357efea5d4944f2467b506bc5f1dc2727f1149f512e2e615f3fc8`. The committed Git blob at `849b1532c53593f40e1f20b959ddc8bffe5449d3` matches this hash.

The TA/Client reported that a historical frozen-test preflight stopped on a hash mismatch before predictions or scoring. No retained run record independently verifies that reported event.

A separate read-only inspection on 11 December 2026 of the Windows worktree on branch `neural_model_owner_malav`, at `HEAD b13562014bf45fc15d8d8697f6e50c7170e4c10e`, found a working-copy SHA256 of `5978cc33fe5206677122d509bdac59a1419f4afa710d958f7995d1c08dd46873`. The checkout has `core.autocrlf=true`; normalizing its CRLF line endings to LF produces the expected `6f0c377f...` hash. Therefore, the metadata-only match applies to the committed/normalized bytes, not the current working-copy bytes checked by the scorer. The current working copy would fail the scorer's exact hash check. No dataset correction was made.

**Frozen-test evaluation status**

The inference-freeze manifest added in commit `849b1532c53593f40e1f20b959ddc8bffe5449d3` records `frozen_test_evaluation: NOT RUN`. No `results/test_runs.log` or `results/final/` directory is retained in the inspected checkout, and Git history contains no recorded frozen-test outputs. There is no retained evidence of a completed frozen-test evaluation; this does not establish whether an unrecorded external action occurred. The verbal confirmation recorded in DG-004 does not authorize an evaluation run.

Evidence includes [DATA_AUDIT.md](./DATA_AUDIT.md), [dataset_audit.json](../data/neural/dataset_audit.json), [prepare_neural_data.py](../src/prepare_neural_data.py), [baseline.py](../src/baseline.py), [config.py](../src/config.py), [baseline.json](../results/val/baseline.json), [VALIDATION_MODEL_COMPARISON.md](./VALIDATION_MODEL_COMPARISON.md), [neural.py](../src/neural.py), [evaluate_neural_phase3.py](../src/evaluate_neural_phase3.py), Mean Embedding [training_metadata.json](../results/neural/phase2/mean_embedding/training_metadata.json), BiLSTM [training_metadata.json](../results/neural/phase2/bilstm/training_metadata.json), [neural_run_manifest.json](../results/field/neural_run_manifest.json), [inference_freeze.json](../results/neural/inference_freeze.json), and [accept.py](../client/accept.py).

### DG-003 — R5 Error Evidence and Counting Policy

**Status:** Approved — Interim TA/Client Proxy Decision

**Decision owner:** Harsh, acting as interim TA/Client proxy

**Date:** 11 December 2026

**Decision**

1. Count genuine queue-level misroutes as queue-level misroute examples.
2. Keep intent-level errors separate from queue-level misroutes.
3. Record OOS auto-routing and fraud-routing errors in their appropriate categories.
4. Do not combine unrelated error categories merely to reach the target of 30 examples.
5. If fewer than 30 genuine queue-level misroutes are available, report the actual number and document the limitation.
6. Preserve the evidence and methodology used to select and classify examples.
7. Submit this interim decision for retrospective review by the actual TA/client.

**Rationale**

Accurate error categorization is more important than meeting a numerical target through inconsistent definitions. This ensures R5 evidence reflects actual model failures.

**Approval limitation**

This is an interim decision made by Harsh acting as TA/Client proxy because the actual TA/client is unavailable. It must not be represented as personal approval from the actual TA/client.

### DG-004 — Subsequent TA/Client Verbal Confirmation of DG-001

**Status:** Verbal confirmation reported by the Data and Evaluation Owner

**Source:** Actual TA/Client, as reported by the Data and Evaluation Owner

**Date:** Not recorded

**Update**

The Data and Evaluation Owner reports that the actual TA/Client verbally confirmed approval of the train/frozen-test overlap disposition recorded in DG-001. The date of the confirmation was not recorded. No verbatim quotation, meeting record, or written approval is available in this repository.

This confirmation updates the approval status of the overlap disposition only. DG-001 remains preserved as the historical interim proxy decision. The confirmation does not resolve which label is correct for the conflicting pair B77-03735 / T0804.

**Execution limitation**

This verbal confirmation is not separate explicit written authorization to execute frozen-test evaluation. It does not authorize a frozen-test run. Any evaluation remains subject to the DG-001 protocol and reporting conditions and requires separate explicit written authorization.

### DG-002 — OOS Training Extension for Baseline_v2

**Status:** Approved — Interim TA/Client Proxy Decision

**Decision owner:** Harsh, acting as interim TA/Client proxy

**Date:** 11 December 2026

**Context**

The existing OOS training approval was specific to the neural-model workflow. Nisha proposed a separate baseline_v2 experiment using the 100 examples in `data/oos_train.csv`.

**Decision**

Approve the use of `data/oos_train.csv` as an additional `OUT_OF_SCOPE` training class for baseline_v2, subject to the following conditions:

1. Baseline_v1 must remain unchanged as the reference baseline.
2. The canonical validation split must remain unchanged.
3. OOS validation and frozen-test examples must not be used for training.
4. `OUT_OF_SCOPE` predictions must map to the final `HUMAN` route.
5. Before/after validation metrics and scorer outputs must be retained separately.
6. The experiment and its impact must be documented and reviewed.
7. Frozen-test data must not be used for tuning or model selection.
8. Submit this interim decision for retrospective review by the actual TA/client.

**Rationale**

This permits a controlled experiment to assess whether explicit OOS training improves baseline handling without changing the canonical validation or frozen-test datasets.

**Approval limitation**

This is an interim decision made by Harsh acting as TA/Client proxy because the actual TA/client is unavailable. It must not be represented as personal approval from the actual TA/client.
