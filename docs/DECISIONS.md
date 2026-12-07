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
