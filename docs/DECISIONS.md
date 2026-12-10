# Decision log

Write each decision on the day you take it, with the numbers that decided it. Each entry follows PROVE, the framework to do from the brief (our construction): which split the numbers came from, what the reference was, the one change, where it was verified, and what you decided. An entry without numbers is an opinion, and the strict PM will say so.

Rules:

1. One entry per decision, numbered DEC-001, DEC-002 and so on. Never edit an old entry; new evidence opens a new entry that refers back to it.
2. Every number names the file the client's scorer wrote it to.
3. The owner writes the entry and a teammate reviews it in the same pull request.
4. List at least three alternatives for the operating point decision, each with its number (requirement R4).

## Index

| ID | Date | Decision in one line | Owner | Reviewed by |
|---|---|---|---|---|
| DEC-000 | Example | Cap message length at 64 tokens | Example | Example |
| DEC-001 | 2026-12-07 | Halt split construction for conflicting normalized-text intents | Data and Evaluation Owner | Pending peer review |
| DEC-002 | 2026-12-07 | Exclude the approved conflicting top-up records and preserve duplicate groups | Data and Evaluation Owner | Pending peer review |
| DEC-003 | 2026-12-08 | Reject deterministic keyword rules for production and proceed to learned models | Baseline and Operating-Point Owner | Superseded by DEC-004 |
| DEC-004 | 2026-12-08 | Re-baseline keyword router with compiled client regex patterns and confirm progression to learned models | Baseline and Operating-Point Owner | Pending peer review |
| DEC-005 | 2026-12-09 | Select TF-IDF + 77-intent Logistic Regression at operating point (threshold=0.44, fraud_threshold=0.42) | Baseline and Operating-Point Owner | Superseded by DEC-006 |
| DEC-006 | 2026-12-10 | Re-select the baseline operating point after reviewing 30 validation misroutes | Baseline and Operating-Point Owner | Pending peer review |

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

- **Date and owner:** 2026-12-08, Baseline and Operating-Point Owner. **Reviewed by:** Pending in pull request.
- **P, Partition:** Validation split `data/splits/val.csv` (`2,095` messages: `159` fraud, `100` out of scope), built under DEC-002.
- **R, Reference first:** All-human baseline (0% auto-routed, 2,095 handed to a person): Rs 12,000 per 1,000 messages, 0 fraud missed, 0 out-of-scope auto-routed, 0% misroute rate (client acceptance ceiling in `client/accept.py`).
- **O, One change:** Implement ordered rule matching from `client/keyword_rules.csv` (first match wins, unmatched routed to `HUMAN`) in `src/keyword_router.py` and evaluate via `client/accept.py score` (preserved in `results/val/keyword_dec003.json`).
- **V, Verified where we did not tune:** Scored on `data/splits/val.csv` (`results/val/keyword_dec003.json`); `data/frozen_test.csv` and field samples were not touched in Phase 1.
- **Alternatives eliminated:** Deploying `client/keyword_rules.csv` as-is (fails 4 of 5 acceptance terms in `results/val/keyword_dec003.json`: auto-routes only 733 of 2,095 messages [35.0% vs. >= 70% limit], misroutes 97 of 733 auto-routed messages [13.2% vs. <= 3% limit], sends 3 of 159 fraud messages to a wrong queue [vs. <= 2 limit], and raises cost to Rs 12,517 per 1,000 messages [vs. < Rs 12,000 limit]); all-human routing (meets safety limits at Rs 12,000 per 1,000 messages, but fails the >= 70% automation target).
- **E, Explain and record:** Deterministic keyword matching achieves 35.0% automation while generating 97 misroutes and 3 missed fraud cases, resulting in Rs 12,517 per 1,000 messages—Rs 517 worse than routing 100% of messages to human agents (`results/val/keyword_dec003.json`). The client's claim that existing keyword rules suffice is disproved on validation; `results/val/keyword_dec003.json` is preserved as our initial Phase 1 run (superseded by `DEC-004` after regex compilation fix), and we proceed to Phase 2 learned classifiers (`src/baseline.py` and `src/neural.py`) with calibrated probability thresholds.
- **What would change this decision:** Nothing for the standalone rule set; however, high-precision `FRAUD` rules from `client/keyword_rules.csv` may be tested as a post-model safety override if learned models miss fraud on validation.

### DEC-004 Re-baseline keyword router with compiled client regex patterns and confirm progression to learned models

- **Date and owner:** 2026-12-08, Baseline and Operating-Point Owner. **Reviewed by:** Pending in pull request.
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

### DEC-006 Re-select the baseline operating point after reviewing 30 validation misroutes

- **Date and owner:** 2026-12-10, Baseline and Operating-Point Owner. **Reviewed by:** Pending in pull request.
- **P, Partition:** Validation split `data/splits/val.csv` (`2,095` messages: `159` fraud, `100` out of scope), trained exclusively on `data/splits/train.csv`.
- **R, Reference first:** DEC-005's `(threshold=0.44, fraud_threshold=0.42)` run (`results/val/baseline_before_r5.json`): `1,714` auto-routed, `30` misroutes, `2` fraud missed, `7` OOS auto-routed, and `Rs 4,664.44` per 1,000 messages. The 30 most confident validation misroutes are listed and tagged in `docs/ERROR_SHEET.csv`.
- **O, One change:** Increase the general confidence threshold from `0.44` to `0.54`, keeping the asymmetric fraud threshold at `0.42` (`src/config.py`).
- **V, Verified where we did not tune:** Refit and score only on validation (`results/val/baseline.csv`, `results/val/baseline.json`, `results/val/baseline_sweep.csv`); `data/frozen_test.csv` and field samples were not touched.
- **Alternatives eliminated:** `threshold=0.46, fraud_threshold=0.42` costs `Rs 3,788.07` per 1,000 with `1` fraud missed; `0.50/0.42` costs `Rs 4,028.64` with `1` fraud missed; `0.56/0.42` costs `Rs 3,621.96` with no fraud missed but lower automation (`72.36%`) than `0.54`.
- **E, Explain and record:** The tagged review found `17` overlapping-queue cases, `7` OOS messages treated as banking, `2` possible fraud signals routed elsewhere, `1` likely spelling/OOV issue, and `3` apparent false-fraud predictions. Before regenerating the selected-point run, the existing sweep predicted that `0.54/0.42` would reduce misroutes from `30` to `16`, fraud missed from `2` to `0`, and cost from `Rs 4,664.44` to `Rs 3,404.30` per 1,000 while keeping automation above `70%`. The scored after result (`results/val/baseline.json`) confirms those predicted changes: `16` of `1,554` misroutes (`1.03%`), no fraud missed, `5` OOS auto-routes, `Rs 3,404.30` per 1,000, and `74.18%` automation. The sheet records an AI-assisted review; independent peer review remains pending.
- **What would change this decision:** A separate reviewed validation run that reduces cost or errors while preserving all five client acceptance guides.