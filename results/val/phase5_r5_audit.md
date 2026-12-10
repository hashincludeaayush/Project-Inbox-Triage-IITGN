# Phase 5 R5 Investigation Audit

## Project brief interpretation

The repository's exact R5 convention is: validation misroutes are auto-routed messages whose predicted queue differs from the gold queue. This is stated in docs/ERROR_TAGS.md and in the staged read-and-tag requirement. Intent-level errors are separate diagnostic classification errors. A HUMAN prediction is not an incorrect queue assignment; an OOS message auto-routed to a banking queue is both an OOS routing error and an overall routing misroute.

The C2_W10_Build3_Project_Brief.pdf was not present in the repository workspace, so the repository's copied brief conventions are the available source of truth for this implementation.

## Error count reconciliation

| Metric | Count |
|---|---:|
| Total validation messages | 2095 |
| Correct intent predictions | 1745 |
| Incorrect intent predictions | 350 |
| Correctly routed auto predictions | 1569 |
| Queue-level misroutes | 21 |
| HUMAN decisions | 505 |
| OOS messages | 100 |
| OOS messages auto-routed | 9 |
| Fraud wrong-queue routes | 1 |
| Intent-only errors with correct auto queue | 122 |

## 30-example verdict

Thirty intent-level errors are available: 350 distinct messages have an incorrect argmax intent. This can be used for a broader intent diagnostic study, but it is not the same result as 30 queue-level misroutes. Under the repository's supported R5 definition, only 21 distinct queue-level misroutes are available. Therefore 30 valid R5 misroutes cannot be established and the existing sheet should not be padded or duplicated.

R5 verdict: PARTIALLY COMPLETE — all available queue-level misroutes were read and the no-change decision was evaluated, but the 30-row requirement cannot be fulfilled from the approved validation set.
