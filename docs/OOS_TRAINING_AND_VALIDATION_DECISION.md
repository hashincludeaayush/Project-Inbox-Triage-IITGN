# OOS Handling in Training and Validation Data

**Status:** Current data-split decision - keep unchanged for subsequent project stages

**Related files:** `data/splits/train.csv`, `data/splits/val.csv`, `data/frozen_test.csv`

## 1. What have we done?

Our training and validation datasets are intentionally different in how they handle out-of-scope (OOS) messages.

| Dataset | In-scope banking examples | OOS examples | Purpose |
|---|---:|---:|---|
| Training | 8,006 | 0 | Train the classifier on the 77 supported banking intents |
| Validation | 1,995 | 100 | Evaluate banking classification and OOS rejection |
| Frozen test | 3,080 | 300 | Final evaluation using the official acceptance criteria |

The canonical shared training split contains no OOS examples. For neural training only, the separate 100-row `data/oos_train.csv` may be added as the internal `OUT_OF_SCOPE` gold/model class; it is not a final routing queue. OOS examples in validation and the frozen test are evaluation-only, and neural `OUT_OF_SCOPE` predictions must map to `HUMAN`.

## 2. Why did we make this decision?

Our shared training split contains 77 supported banking intents. We are keeping this original split unchanged to preserve reproducibility and consistency.

For the neural model, we have decided to use the separately provided `data/oos_train.csv` as an additional 78th class.

This gives the neural model explicit examples of messages that do not belong to any supported banking intent.

The model can then learn to distinguish between:

- Supported banking requests, which should be mapped to one of the seven banking queues.
- Out-of-scope requests, which should be converted to `HUMAN` for the final routing output.

The shared validation dataset remains unchanged and is used to evaluate both banking classification and OOS recognition.

## 3. Why should we not change the shared split in later stages?

We should keep the canonical training and validation files unchanged for the following reasons:

1. **Consistency:** All models must be evaluated using the same validation and frozen-test examples.
2. **Reproducibility:** The original split uses seed 42 and has already been audited and committed.
3. **Fair evaluation:** Threshold selection must use the same validation dataset.
4. **Clear model-specific training:** The neural model may use `data/oos_train.csv` as an additional class without modifying the shared Banking77 training split.
5. **Test protection:** The frozen test must not be used for training, model selection or threshold tuning.

The neural model's additional OOS training data must be documented so that comparisons between models remain transparent.

## 4. One limitation we must remember

OOS examples make up different proportions of validation and frozen test:

- Validation: 100 out of 2,095 examples (approximately 4.8%).
- Frozen test: 300 out of 3,380 examples (approximately 8.9%).

This means validation has a lower OOS proportion than the frozen test. A threshold that performs well on validation may therefore behave differently on the frozen test.

We should document this limitation and use the official frozen-test evaluation to assess final OOS performance. We must not use frozen-test results to go back and tune the threshold.

## 5. Decision for the team

**Keep the canonical training, validation and frozen-test datasets unchanged.**

All model owners should:

- Use the existing `data/splits/train.csv` as the shared Banking77 training split.
- Use the same `data/splits/val.csv` for validation and model selection.
- Allow the neural model to additionally use `data/oos_train.csv` as its 78th class.
- Never use `data/oos_val.csv` or frozen-test examples for training.
- Convert a predicted `OUT_OF_SCOPE` class to `HUMAN` in the final routing output.
- Report OOS auto-routing and other official acceptance metrics.
- Document any further changes to the training methodology.

## 6. Short explanation for the team

We have deliberately kept the shared Banking77 training split unchanged. The neural model additionally uses the separately provided OOS training file to learn a 78th class. OOS examples in validation and the frozen test are used for evaluation, not training.
