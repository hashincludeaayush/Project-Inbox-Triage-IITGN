
# Data audit

Owner: Data and Evaluation Owner. Due at the Stage 1 gate, Mon 7 Dec, 23:59 IST.

Answer every question below with a number, a table or a short quote from the data, and name the script that produced it. A question you cannot answer yet stays visible with "open" and a date. Nothing here should be guessed.

## Stage 1 duplicate and split status

- **Script:** `src/data.py`
- **Split policy:** fixed seed 42, normalized-text-group units, 80/20 by original intent, all 100 rows from `data/oos_val.csv` appended to validation.
- **Duplicate audit:** 31 normalized duplicate groups; 30 same-intent groups retained in full; 1 conflicting-intent group found.
- **Approved conflict handling:** DEC-002 excludes `B77-02003` ("Has my top up gone through?", `pending_top_up`) and `B77-03161` ("Has my top-up gone through?", `top_up_reverted`). Both original records and labels remain documented in this audit and DEC-002.
- **Frozen overlaps:** the official leakage check found 20 training texts that also appear in the frozen test. A read-only normalized-text comparison found 19 same-label overlaps and 1 conflicting-label pair. DG-001 in `docs/DECISIONS.md` preserves the historical interim proxy disposition; DG-004 records the subsequent actual TA/Client verbal confirmation as reported by the Data and Evaluation Owner. The confirmation date was not recorded. The conflicting pair's correct label remains unresolved. The verbal confirmation is not written authorization to execute a frozen-test evaluation; separate explicit written authorization is required.

## 1. Sources and licences

| Source | Link you downloaded from | Licence | Rows you received | What the licence lets you do | How you will cite it |
|---|---|---|---|---|---|
| Banking77 train | `https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv` | CC BY 4.0 | 10,003 original messages | Use and adapt the source with attribution under CC BY 4.0 | Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI, via the task-specific-datasets repository |
| Banking77 test | `https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv` | CC BY 4.0 | 3,080 messages | Use and adapt the source with attribution under CC BY 4.0 | Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI, via the task-specific-datasets repository |
| CLINC150 | `https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json` | CC BY 3.0 | 100 OOS validation messages appended to the validation split; the separate 100-row `data/oos_train.csv` was used as an additional internal `OUT_OF_SCOPE` training class in distinct neural and baseline_v2 experiments. The canonical shared training split remains 8,006 Banking77 rows across 77 intents, with no OOS examples; these extensions do not modify it. | Use and adapt the source with attribution under CC BY 3.0 | Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP |

The licence entries are confirmed against the project source documentation in `README.md`: Banking77 is listed as CC BY 4.0 and CLINC150 as CC BY 3.0.

- Did `client/build_data.py` report that every file matches the client's copy? **Open as of 2026-12-08:** no saved run transcript is included in this audit. `client/build_data.py` contains byte-for-byte SHA-256 checks for all three raw downloads and the two generated scored files, and would stop on a mismatch. The frozen-test and field-A output checks are encoded in the script as `6f0c377f...` and `cda57b14...` respectively. Re-run from the repository root before publishing a report if a fresh verification transcript is required.
- Copies of these datasets exist on other sites. Why does the source you use matter? Each source is relevant for provenance and licence compliance, and `client/build_data.py` pins the exact raw file hashes rather than assuming a visually similar copy is the same data. Using a mismatched download would change the frozen-test or field-A population and invalidate the client's byte-for-byte scoring setup.

## 2. Counts and balance

**Script:** Read-only pandas audit from the repository root, using `data/splits/train.csv`, `data/frozen_test.csv` and `client/intent_to_queue.csv`.

The smallest five training intents are `contactless_not_working` (28), `virtual_card_not_working` (33), `card_acceptance` (47), `card_swallowed` (49) and `lost_or_stolen_card` (66).

The largest five are `card_payment_fee_charged` (150), `direct_debit_payment_not_recognised` (146), `balance_not_updated_after_cheque_or_cash_deposit` (145), `wrong_amount_of_cash_received` (144) and `cash_withdrawal_charge` (142).

| Queue | Training count | Training % | Frozen-test count | Frozen-test % |
|---|---:|---:|---:|---:|
| ACCOUNT | 810 | 10.12% | 360 | 10.65% |
| CARDS | 1,912 | 23.88% | 840 | 24.85% |
| CASH | 516 | 6.45% | 200 | 5.92% |
| CHARGES | 2,050 | 25.61% | 680 | 20.12% |
| FRAUD | 640 | 7.99% | 240 | 7.10% |
| TOPUPS | 950 | 11.87% | 360 | 10.65% |
| TRANSFERS | 1,128 | 14.09% | 400 | 11.83% |
| OUT_OF_SCOPE | 0 | 0% | 300 | 8.88% |

CHARGES is the largest training queue and CASH is the smallest. The frozen test includes 300 OUT_OF_SCOPE messages, while the canonical shared training split contains none. The queue proportions also differ, particularly for CHARGES and TRANSFERS. A smaller queue has fewer examples for learning, which can make its predictions less reliable.

## 3. Message length

**Script:** Read-only pandas audit over `data/splits/train.csv`; length is measured as `len(text.split())`.

| Measure | Word count |
|---|---:|
| Shortest | 2 |
| Median | 10 |
| 95th percentile | 30 |
| Longest | 78 |

The five shortest examples include "Cancel Transaction", "passcode retrieval", "Lost password", "Transfer declined." and "Supported countries". The five longest include detailed messages about unexpected fees, account verification, merchant refunds and duplicate payments. Short messages may provide limited context; longer messages may include multiple details. Empty messages should not be assigned an invented queue and should follow the agreed HUMAN handoff behavior.

## 4. Repeats and conflicts

- How do you normalise text before comparing messages (case, punctuation, spaces)? The rule is implemented by `src/data.py` and `client/accept.py`: lowercase the text; replace characters outside `a-z`, `0-9`, and spaces with spaces; collapse repeated whitespace to one space; then strip leading and trailing spaces. Concretely: `re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()`.
- After normalising, how many training messages repeat? `src/data.py` found 31 normalized duplicate groups in the 10,003-row original Banking77 training input. It found 30 same-intent duplicate groups and 1 conflicting-intent group. The official leakage checker reports 28 repeated texts inside the 8,006-row final training file. The different count is because the latter is a message-level/repeated-text check after conflict exclusions and split construction. No text appears with two different intents in the final modelling splits.
- What do you do with repeats and conflicts (keep, drop, merge), and why? DEC-001 halted split construction after the conflicting normalized text was discovered. DEC-002 then approved exclusion of only the two conflicting records, `B77-02003` ("Has my top up gone through?", `pending_top_up`) and `B77-03161` ("Has my top-up gone through?", `top_up_reverted`), while retaining all rows in the 30 same-intent duplicate groups intact. The normalized duplicate groups are kept as units on one side of the split so evidence from repeated text cannot leak across train and validation.

## 5. Overlaps between sets

- Paste the output of `python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv`.

```text
Leak check: 8006 training rows, 2095 validation rows (text compared after lower-casing and removing punctuation)
-------------------------------------------------------------------------------------------------
Validation rows whose text also appears in training: 0   PASS
Rows of field_a.csv that appear in training: 0   PASS
Repeated texts inside training: 28   (for your data audit)
Training texts that also appear in the frozen test: 20   (decide what to do, and record it)
-------------------------------------------------------------------------------------------------
Leak check passed
```

- How did you build the split: fraction, stratification, seed, and how repeats were kept on one side? `src/data.py` uses fixed seed 42 and normalized-text groups as independent units, with 20% of each intent's units assigned to validation and the rest to training. Each normalized-text group remains entirely on one side, and intents with only one independent group remain in training. The final validation appends all 100 rows from `data/oos_val.csv`, producing 1,995 Banking77 validation rows plus 100 OOS rows and 2,095 validation rows total. Final training is 8,006 rows. Train/validation normalized-text overlap is 0.
- Does any training text also appear in the frozen test? If so, what will you do about it, and how will you report it? Yes. The official checker reports 20 training texts that also appear in `data/frozen_test.csv`; this is informational and is distinct from the 0 validation-overlap and 0 field-A-overlap checks.

  A read-only comparison completed on 2026-12-09 used the same normalization rule as `src/data.py` and `client/accept.py`: lowercase, replace characters outside `a-z`, `0-9`, and spaces with spaces, collapse repeated whitespace, and strip leading/trailing spaces.

  | Finding | Count |
  |---|---:|
  | Matching training/frozen-test pairs | 20 |
  | Same normalized text, same gold queue and intent | 19 |
  | Same normalized text, conflicting gold queue and intent | 1 |
  | Banking77 frozen-test matches | 19 |
  | CLINC150 OOS frozen-test matches | 1 |

  The one conflicting-label pair is:

  | Field | Training record | Frozen-test record |
  |---|---|---|
  | ID | `B77-03735` | `T0804` |
  | Source | Banking77 | CLINC150 OOS |
  | Original text | `I need to update my address.` | `i need to update my address` |
  | Queue | `ACCOUNT` | `OUT_OF_SCOPE` |
  | Intent | `edit_personal_details` | `out_of_scope` |

  The two messages are identical after normalization. The remaining 19 matching pairs have identical normalized text and matching gold queue and intent labels.

  The 19 same-label overlaps indicate repeated content across the training and frozen-test sets. The one conflicting-label pair is a source-label disagreement that may affect interpretation of frozen-test OOS evaluation; neither DG-001 nor this audit establishes which source label is correct.

  **Complete training/frozen-test pair IDs:** The consolidated audit in `docs/DECISIONS.md` records all 20 pairs:

  | Training ID | Frozen-test ID | Label status |
  |---|---|---|
  | B77-03104 | T0133 | Match |
  | B77-07170 | T0186 | Match |
  | B77-02064 | T0376 | Match |
  | B77-03117 | T0607 | Match |
  | B77-02331 | T0718 | Match |
  | B77-09679 | T0724 | Match |
  | B77-02316 | T0778 | Match |
  | B77-03735 | T0804 | Conflict |
  | B77-01723 | T0825 | Match |
  | B77-02322 | T0997 | Match |
  | B77-03714 | T1113 | Match |
  | B77-07532 | T1125 | Match |
  | B77-07697 | T1169 | Match |
  | B77-02317 | T1371 | Match |
  | B77-08546 | T2382 | Match |
  | B77-04477 | T2432 | Match |
  | B77-04577 | T2607 | Match |
  | B77-08574 | T2820 | Match |
  | B77-08526 | T3072 | Match |
  | B77-07973 | T3335 | Match |

  **Validation/frozen-test overlap limitation:** The consolidated audit also records six distinct validation/frozen-test pairs. All six have matching intent and queue labels. Since validation results were used for threshold selection and model comparison, these overlaps limit the independence of those validation results from the frozen test.

  | Validation ID | Frozen-test ID | Label status |
  |---|---|---|
  | B77-06985 | T0248 | Match |
  | B77-01164 | T1092 | Match |
  | B77-02298 | T1591 | Match |
  | B77-09922 | T2520 | Match |
  | B77-08516 | T2639 | Match |
  | B77-06765 | T2835 | Match |

  The overlap disposition was initially recorded as the **Approved — Interim TA/Client Proxy Decision** DG-001, dated 11 December 2026. DG-004 records subsequent verbal confirmation by the actual TA/Client, reported by the Data and Evaluation Owner; the confirmation date was not recorded. Its scope is approval of the overlap disposition, not adjudication of the conflicting labels or authorization to execute a frozen-test evaluation.

  DG-001's conditions remain: retain all canonical datasets unchanged; document all 20 overlaps and flag the conflict; permit one controlled frozen-test evaluation only after the evaluation protocol and reporting treatment are documented; do not use frozen-test results for training, tuning, threshold selection, or model selection; disclose the limitation and potential metric effect. The actual TA/Client subsequently verbally confirmed the overlap disposition, as recorded in DG-004; the confirmation date was not recorded. This verbal confirmation is not written approval for execution. No frozen-test evaluation is claimed. The recorded model-specific exposure and provenance limitations—including missing TF-IDF run-to-training-data binding and unrecoverable neural training commit/timestamp—remain as documented in the consolidated audit in `docs/DECISIONS.md`. Do not delete, relabel, regenerate, or otherwise alter canonical datasets.

- **Out-of-scope training and validation policy:** [OOS Handling in Training and Validation Data](OOS_TRAINING_AND_VALIDATION_DECISION.md). The canonical Banking77 training split remains unchanged at 8,006 rows and 77 intents. Under the approved neural-model-specific policy, the neural model may additionally use the separate 100-row `data/oos_train.csv` as a 78th `OUT_OF_SCOPE` class. The canonical validation set remains unchanged at 2,095 rows, including 100 OOS examples. Internal neural `OUT_OF_SCOPE` predictions must map to final `HUMAN` handoff.

### Baseline_v2 augmented-training overlap audit (read-only)

The canonical training rows and the additional OOS training rows were compared separately against each evaluation dataset using the normalization rule from `src/data.py` and `client/accept.py`: lowercase, replace characters outside `[a-z0-9 ]` with spaces, collapse repeated whitespace, and strip leading/trailing whitespace.

This was a read-only, in-memory comparison; it modified no files and did not run frozen-test scoring.

`data/oos_train.csv` contains 100 rows and has no ID column. `OOS-T-0001` through `OOS-T-0100` are synthetic audit identifiers assigned by row order, not source CSV IDs. The field datasets used were `data/field_a.csv` (360 rows) and `data/field_b.csv` (40 rows); both files exist.

| Evaluation dataset | Canonical train overlaps | Additional OOS train overlaps | Augmented total |
|---|---:|---:|---:|
| `data/splits/val.csv` | 0 | 0 | 0 |
| `data/field_a.csv` | 0 | 0 | 0 |
| `data/field_b.csv` | 0 | 0 | 0 |
| `data/frozen_test.csv` | 20 | 0 | 20 |

The 100 OOS training rows had zero normalized-text overlaps with all four evaluation datasets. The 20 canonical train/frozen-test overlaps remain as listed above: 19 have matching labels, and `B77-03735` / `T0804` remains the conflicting-label pair. This overlap audit addresses text overlap only; it does not establish that every DG-002 condition was satisfied.


**Verified split hashes**

| File | SHA-256 |
|---|---|
| `data/splits/train.csv` | `EFDBFBBCF997F7262DA1D861BC7A487E122DEAD69E25D7C28D2252054ADDE710` |
| `data/splits/val.csv` | `4112290646DF77F7B2230D927221E5607FFBB0C56A2DC43155FA59A07776D182` |

## 6. A 50-message read for label quality

### Independent reviewer agreement results

**Status: Completed - 2026-12-09**

**Script:** `audit_label_review.py`

Two teammates independently reviewed the same 50-message sample.

| Measure | Reviewer 1 | Reviewer 2 |
|---|---:|---:|
| Agree | 48 (96%) | 48 (96%) |
| Disagree | 2 (4%) | 2 (4%) |
| Unsure | 0 | 0 |

**Exact assessment agreement:** 48/50 (96%).

**Cross-tabulation:**

| Reviewer 1 | Reviewer 2 Agree | Reviewer 2 Disagree |
|---|---:|---:|
| Agree | 47 | 1 |
| Disagree | 1 | 1 |

Three messages were flagged by at least one reviewer:

- `B77-02159`: Reviewer 1 disagreed and Reviewer 2 agreed with `cancel_transfer`.
- `B77-02734`: Both reviewers disagreed with `transfer_not_received_by_recipient`.
- `B77-03462`: Reviewer 1 agreed and Reviewer 2 disagreed with `balance_not_updated_after_cheque_or_cash_deposit`.

The two reviewers therefore disagreed on two assessment decisions. The shared disagreement on `B77-02734` is a separate indication that the original label deserves further investigation.

The original labels and independent reviewer assessments are preserved. No labels were changed as a result of this comparison.

## 7. What the data lacks for an Indian bank

**Script:** Read-only case-insensitive substring search over `data/splits/train.csv`.

| Term searched | Matching rows |
|---|---:|
| UPI | 2 |
| IMPS | 0 |
| NEFT | 0 |
| RTGS | 0 |
| rupee | 0 |
| INR | 0 |
| GPay | 0 |
| PhonePe | 0 |
| Paytm | 0 |
| Aadhaar | 0 |
| Aadhar | 0 |
| KYC | 0 |
| Hinglish | 0 |

These are substring-match counts, not confirmed semantic mentions. The data has little explicit coverage of Indian payment systems, currency terms and identity-verification vocabulary. Field sample B should test this gap with realistic, privacy-safe Indian banking messages, including UPI, rupees, KYC and Hinglish. A high rate of incorrect routing or HUMAN handoff on these examples would be concerning.

## 8. Decisions taken from this audit

| Decision | Entry in `docs/DECISIONS.md` | Owner |
|---|---|---|
| DEC-001: halted split construction after the conflicting normalized-text intents were discovered | [DEC-001](DECISIONS.md#dec-001-halt-split-construction-for-conflicting-normalized-text-intents) | Data and Evaluation Owner |
| DEC-002: excluded the two approved conflicting top-up records and preserved the 30 same-intent duplicate groups | [DEC-002](DECISIONS.md#dec-002-exclude-the-approved-conflicting-top-up-records-and-preserve-duplicate-groups) | Data and Evaluation Owner |

## Governance disposition — train/frozen-test overlaps

**Decision reference:** DG-001 in `docs/DECISIONS.md`; subsequent confirmation recorded in DG-004

**DG-001 historical status:** Approved — Interim TA/Client Proxy Decision

**Decision owner:** Harsh, acting as interim TA/Client proxy

**Date:** 11 December 2026

**Subsequent confirmation:** The actual TA/Client verbally confirmed the overlap disposition, as reported by the Data and Evaluation Owner. The confirmation date was not recorded; see DG-004 in `docs/DECISIONS.md`.

The decision is recorded with this exact scope:

1. Retain all canonical datasets unchanged.
2. Document all 20 normalized-text overlaps and explicitly flag the conflicting pair.
3. Permit one controlled frozen-test evaluation only after the evaluation protocol and reporting treatment are documented.
4. Do not use frozen-test results for training, tuning, threshold selection, or model selection.
5. Disclose the overlap limitation and its potential effect on evaluation metrics in the final report.
6. The actual TA/Client subsequently verbally confirmed approval of the overlap disposition, as recorded in DG-004; the confirmation date was not recorded.

The conflicting pair remains `B77-03735` — ACCOUNT / `edit_personal_details` in training versus `T0804` — OUT_OF_SCOPE / `out_of_scope` in frozen test. DG-001 does not determine which label is correct.

**Rationale:** This approach preserves dataset integrity, makes the known overlap transparent, and prevents frozen-test information from influencing model development.

**Approval limitation:** DG-001 is an interim decision made by Harsh acting as TA/Client proxy because the actual TA/client was unavailable at that time. The later verbal confirmation is not written approval and does not authorize frozen-test execution. Separate explicit written authorization is required for a run. No completed frozen-test evaluation is claimed here.
