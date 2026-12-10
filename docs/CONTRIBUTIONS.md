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

### Harsh (GitHub handle to be added by member)

| Field | Entry |
|---|---|
| Role | Data and Evaluation Owner |
| Files I own | |
| Pull requests I authored | Member to complete |
| Pull requests I reviewed | Member to complete |
| Decisions I own | Member to complete |
| The one number I will defend, and its file | |
| My chapter in the main video (start time) | |

### Nisha (GitHub handle to be added by member)

| Field | Entry |
|---|---|
| Role | Baseline and Operating-Point Owner |
| Files I own | |
| Pull requests I authored | Member to complete |
| Pull requests I reviewed | Member to complete |
| Decisions I own | Member to complete |
| The one number I will defend, and its file | |
| My chapter in the main video (start time) | |

### Malav (GitHub handle to be added by member)

| Field | Entry |
|---|---|
| Role | Neural Model Owner |
| Files I own | |
| Pull requests I authored | Member to complete |
| Pull requests I reviewed | Member to complete |
| Decisions I own | Member to complete |
| The one number I will defend, and its file | |
| My chapter in the main video (start time) | |

### Aayush (@hashincludeaayush)

| Field | Entry |
|---|---|
| Role | Product and Field Owner |
| Files I own | `src/predict.py`, Field B scoring, cost chart, `docs/PRD.md` |
| Pull requests I authored | #2, #4, #11, #13, #16, #17 |
| Pull requests I reviewed | #9 and #14 (named as reviewer in the PR descriptions; formal review submissions not confirmed) |
| Decisions I own | No-go for real-bank or customer use based on current field risk; reassess only after representative field evidence and governance gates |
| The one number I will defend, and its file | 1 of 7 Field B fraud messages was routed to a non-fraud queue (`results/field/field_b_scores.json`) |
| My chapter in the main video (start time) | Not recorded; video work excluded from this update |
