# Rough plan for the week

## Evidence-based project status snapshot (11 December 2026)

This snapshot reflects evidence retained in the repository; it does not claim that every project requirement is fulfilled or establish undocumented external actions. Counts below cover the 27 checklist items only.

- **Complete (12):** Core data/split and validation artifacts, model evaluation records, field results, and the validation verdict table.
- **In progress (5):** Data-audit verification, chart reproducibility, error-sheet alignment, and contribution records.
- **Pending confirmation (2):** Per-member contribution/role records and evidence that each member has a merged pull request.
- **Not started (1):** Main video and chapter assignments.
- **Blocked (2):** `v1-freeze` and frozen-test results; frozen-test execution is not authorized and requires separate explicit written authorization and a documented protocol. The frozen-test label conflict remains unresolved.
- **Future (5):** Top-up video and its change log, post-freeze no-rerun gate, and proposed `v2-improved` deliverables.

The canonical splits, official validation outputs, neural loss artifacts, field A/B results, and common validation comparison are present. The 30-row baseline error sample (`docs/ERROR_SHEET_baseline.csv`) remains distinct from the 21-row neural misroute sample (`docs/ERROR_SHEET.csv`). No frozen-test performance is claimed.

### Status legend

- `[x] COMPLETE` — repository evidence supports completion.
- `[ ] IN PROGRESS` — work exists but the stated task is not fully evidenced.
- `[ ] PENDING CONFIRMATION` — requires confirmation from a teammate or TA/Client.
- `[ ] NOT STARTED` — no adequate completion evidence exists.
- `[ ] BLOCKED` — a stated dependency or authorization prevents progress.
- `[ ] FUTURE` — scheduled for a later project stage or deadline.

A starting plan, rough on purpose. Adjust the tasks, keep the gates. Durations are estimates for planning; write your own beside them and compare at the end of each day. Every gate closes at 23:59 IST and is checked by the strict PM the next morning.

Role short names used below: **DE** Data and Evaluation Owner, **BO** Baseline and Operating-Point Owner, **NM** Neural Model Owner, **PF** Product and Field Owner. A team of three spreads PF's tasks as the brief's team-of-three table says.

## The daily stand-up (10 minutes, every day including the improvement week)

Each member answers three questions, standing, with evidence on screen:

1. What did I merge since the last stand-up, and which number moved?
2. What will I merge before the next gate?
3. What blocks me, and who can unblock it today?

Note blockers and owners in the stand-up issue or a comment on the PM review issue. No problem-solving during the stand-up; the people involved stay on afterwards.

## Monday 7 December: Stage 1, Frame

| Who | Task | Rough duration |
|---|---|---|
| All | First hour from `README_FIRST.md`; assign roles; PRD sections T and R together | 90 min |
| DE | Data audit sections 1 to 5; build the split with a fixed seed; leak check passing; commit the split | 2 h 30 min |
| BO | Implement the keyword router from `client/keyword_rules.csv`; score it on validation; write what it says about the client's first claim | 2 h |
| NM | Data audit section 6 with DE (the 50-message read); plan tokenisation and the vocabulary for the neural model | 1 h 30 min |
| PF | PRD sections I, scope, success measures and guardrails; brief people outside the team for field sample B; cost model in a sheet | 2 h |

Gate checklist, Mon 7 Dec, 23:59 IST:

- [x] COMPLETE — `docs/PRD.md` filled (template line deleted), TRIAGE sections complete. Evidence: populated `docs/PRD.md`. Owner: PF and All for T/R; gate: Mon 7 Dec.
- [ ] IN PROGRESS — `docs/DATA_AUDIT.md` filled. Evidence: audit is populated, but the client-copy checksum transcript remains open in `docs/DATA_AUDIT.md`. Owner: DE and NM; gate: Mon 7 Dec (passed; timing/status needs confirmation).
- [x] COMPLETE — `data/splits/train.csv` and `data/splits/val.csv` committed; `accept.py leaks` passes. Evidence: committed split files and zero train/validation normalized-text overlap documented in `docs/DATA_AUDIT.md`. Owner: DE; gate: Mon 7 Dec.
- [x] COMPLETE — `results/val/keyword.json` written by the scorer. Evidence: `results/val/keyword.json`. Owner: BO; gate: Mon 7 Dec.
- [ ] PENDING CONFIRMATION — Roles in `docs/CONTRIBUTIONS.md`, each block committed by its member. Evidence: Harsh's contribution block is incomplete; chapter fields remain unrecorded. Owner: All; gate: Mon 7 Dec (passed; teammate updates needed).
- [x] COMPLETE — Field sample B collection started. Evidence: `data/field_b.csv` and retained Field B results. Owner: PF; gate: Mon 7 Dec.
- [ ] PENDING CONFIRMATION — Every member has at least one merged pull request. Evidence: `docs/CONTRIBUTIONS.md` lists PRs for Nisha, Malav, and Aayush, but Harsh's PR record is blank and the list alone does not establish merge status. Owner: All; gate: Mon 7 Dec (passed).

## Tuesday 8 December: Stage 2, Baseline

| Who | Task | Rough duration |
|---|---|---|
| BO | TF-IDF plus logistic regression after the afternoon session; validation predictions; sweep the threshold; trade-off chart from one command | 3 h |
| BO and PF | Decision entry for the operating point: at least three alternatives with their numbers | 45 min |
| DE | Predictions-file helpers; start `docs/ERROR_SHEET.csv` from the baseline's validation misroutes | 1 h 30 min |
| NM | Tokeniser, vocabulary and batching ready; a tiny model that can overfit 100 messages as a sanity check | 2 h |
| PF | Cost per 1,000 messages against the threshold, from validation results; first labels for field sample B (`label_1`) | 1 h 30 min |

Gate checklist, Tue 8 Dec, 23:59 IST:

- [x] COMPLETE — `results/val/baseline.json` written by the scorer. Evidence: `results/val/baseline.json`. Owner: BO; gate: Tue 8 Dec.
- [ ] IN PROGRESS — Trade-off chart committed and regenerated by one command. Evidence: `results/baseline_tradeoff.png` exists; regeneration by one command has not been verified. Owner: BO; gate: Tue 8 Dec (passed).
- [x] COMPLETE — Decision entry in `docs/DECISIONS.md` with at least three alternatives and numbers. Evidence: DEC-005/DEC-006 include alternatives and metrics. Owner: BO and PF; gate: Tue 8 Dec.
- [ ] IN PROGRESS — Start the baseline error review from validation misroutes. Evidence: the Stage 2 task table names `docs/ERROR_SHEET.csv`, which contains 21 genuine neural queue-level misroutes; the separate 30-row baseline cause-review sample is in `docs/ERROR_SHEET_baseline.csv`. Keep the artifacts separate and confirm the original file mapping. Owner: DE; gate: Tue 8 Dec (passed).
- [x] COMPLETE — No frozen-test run in `results/test_runs.log`. Evidence: `results/neural/inference_freeze.json` records `frozen_test_evaluation: NOT RUN`; no `results/test_runs.log` or `results/final/` is present. This describes retained repository evidence, not unrecorded external actions. Owner: Owner confirmation needed; gate: Tue 8 Dec.

## Wednesday 9 December: Stage 3, Neural model and field samples

| Who | Task | Rough duration |
|---|---|---|
| All | In-class drill (AI-free) | as scheduled |
| NM | PyTorch classifier; train and validation loss logged every epoch; curve; stopping rule written in the README; save the model | 3 h |
| BO and NM | Choose the neural model's own operating point on validation; comparison table against the baseline | 1 h |
| DE | Score field sample A for both models; confirm the validation ids have not changed since Monday | 1 h |
| PF | Second labels for field sample B (`label_2`) by another member; `accept.py agree`; settle disagreements; score B | 1 h 30 min |
| All | Record your own chapter of the main video once your part is merged (see `video/README.md`) | 20 to 30 min each |
| DE | Join the chapters, compress, commit `video/main.mp4`; write the chapter times in the README | 45 min |

Gate checklist, Wed 9 Dec, 23:59 IST:

- [x] COMPLETE — Loss log and curve committed; stopping rule in the README. Evidence: `results/neural/phase2/*/loss_history.csv`, loss curves, and the stopping rule in `README.md`. Owner: NM; gate: Wed 9 Dec.
- [x] COMPLETE — Neural operating point chosen on validation and recorded in `docs/DECISIONS.md`. Evidence: DEC-010 and DEC-011. Owner: BO and NM; gate: Wed 9 Dec.
- [x] COMPLETE — Comparison table of keyword router, baseline and neural model on validation. Evidence: validation tables in `README.md` and `docs/PRD.md`. Owner: BO and NM; gate: Wed 9 Dec.
- [x] COMPLETE — `results/field/` holds field sample A and B results; agreement output saved. Evidence: retained Field A/B score files and `results/field/field_b_agreement.json`. Owner: DE and PF; gate: Wed 9 Dec.
- [ ] NOT STARTED — `video/main.mp4` committed, 8 to 10 minutes, every member in it; chapter times in the README. Evidence: video absent and chapter times unrecorded in `README.md` and `docs/CONTRIBUTIONS.md`. Owners: All for chapters; DE for assembly; gate: Wed 9 Dec (passed; confirm revised timing).

## Thursday 10 December: Stage 4, Freeze

Mock interviews run all day, so plan the work in the gaps and agree the order in the morning stand-up. The project viva draws on Stages 1 to 3.

| Who | Task | Rough duration |
|---|---|---|
| BO and NM | Read and tag 30 validation misroutes; choose the one change; run it; record before and after | 2 h |
| PF | `src/predict.py` with the saved model; empty and nonsense input go to HUMAN; README verdict table and limitations; rehearse demo steps D1 to D6 | 2 h |
| DE | After the change is merged: commit, run the frozen test once for each of the three systems, check the log, tag `v1-freeze` | 1 h |
| All | Fill your own block in `docs/CONTRIBUTIONS.md`; read every merged pull request you did not write | 30 min |

Gate checklist, Thu 10 Dec, 23:59 IST:

- [ ] BLOCKED — Tag `v1-freeze` pushed. Evidence: tag is absent; the frozen-test gate is not authorized. Separate explicit written authorization, the documented protocol, and dataset-copy verification are prerequisites. The `B77-03735` / `T0804` label conflict remains unresolved. Owner: DE; gate: Thu 10 Dec (passed; blocked).
- [ ] BLOCKED — `results/final/` holds results for the keyword router, the baseline and the neural model; the log entries match the tag. Evidence: `results/final/` and `results/test_runs.log` are absent; no frozen-test performance may be generated or claimed before authorization. Owner: DE; gate: Thu 10 Dec (passed; blocked).
- [x] COMPLETE — README verdict table with pass or fail for each term, and known limitations. Evidence: validation-only verdict table and limitations in `README.md`; this is not a frozen-test verdict. Owner: PF; gate: Thu 10 Dec.
- [ ] IN PROGRESS — Review the 30 baseline validation error examples by cause and record one change with before and after numbers. Evidence: `docs/ERROR_SHEET_baseline.csv` contains the separate 30-example baseline cause-review sample; `docs/ERROR_SHEET.csv` contains 21 genuine neural queue-level misroutes and must not be padded to 30. DEC-014 distinguishes those 21 queue-level misroutes from 350 intent-level errors. DEC-006 says the baseline cause-driven intervention and its evidence remain incomplete; DEC-007's baseline_v2 results do not establish that each tagged example was individually fixed. Owners: BO and NM; gate: Thu 10 Dec (passed; status needs owner confirmation).
- [ ] IN PROGRESS — `docs/CONTRIBUTIONS.md` complete for every member. Evidence: Harsh's block and several video chapter fields are incomplete in `docs/CONTRIBUTIONS.md`. Owner: All; gate: Thu 10 Dec (passed).

## Friday 11 or Saturday 12 December: Present

- Present and demo from the tag. Slides may change; `src/`, `models/` and `results/` do not change until you have presented.
- Within an hour of presenting, write every piece of feedback word for word in `docs/FEEDBACK_LOG.md`.

## Sunday 13 December: Top-up video

| Who | Task | Rough duration |
|---|---|---|
| All | Agree which changes since the main video improved the system meaningfully, and the number before and after for each | 30 min |
| PF | Record the top-up of about 3 minutes, compress, commit `video/topup.mp4`; list each change and its commits in the README | 1 h |

Gate checklist, Sun 13 Dec, 23:59 IST:

- [ ] FUTURE — `video/topup.mp4` committed, about 3 minutes. Evidence: video is absent; deadline is Sun 13 Dec 2026, 23:59 IST. Owner: PF; scheduled.
- [ ] FUTURE — Each change is named with its number before and after, from committed files, and its commits; the README lists the commits. Evidence: `docs/FEEDBACK_LOG.md` has blank template entries; deadline is Sun 13 Dec 2026, 23:59 IST. Owners: All to identify changes; PF to record them in the README; scheduled.
- [ ] FUTURE — No new frozen-test run: changes after the freeze are measured on validation and the field samples. Evidence: no valid `v1-freeze` exists; the frozen-test authorization gate remains in force. Owner: Owner confirmation needed; applies after a permitted freeze.

## Monday 14 to Sunday 20 December: Improve (proposed)

| Who | Task |
|---|---|
| All | Address each feedback item in commits that start with its number (`B3-F1: ...`) |
| Owners of changed systems | Rerun the frozen test once per changed system at the new tag |
| Each learner | Optional growth moves on Build 1 or Build 2, logged in `docs/FEEDBACK_LOG.md` (see the growth guide) |

Gate checklist, Sun 20 Dec, 23:59 IST (proposed):

- [ ] FUTURE — Tag `v2-improved` pushed. Evidence: tag is absent; this proposed stage is due Sun 20 Dec 2026, 23:59 IST. Owner: Owner confirmation needed.
- [ ] FUTURE — `docs/FEEDBACK_LOG.md` lists every item with commit hashes and before and after numbers. Evidence: template entries are blank; presentation feedback and subsequent changes are not evidenced. Owner: Owner confirmation needed; due Sun 20 Dec 2026, 23:59 IST (proposed).
