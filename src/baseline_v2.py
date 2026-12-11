"""Train TF-IDF + Logistic Regression baseline_v2 with OOS training data (DG-002)."""

import argparse
import sys
import joblib
import numpy as np
import pandas as pd

from baseline import (
    apply_operating_point,
    clean_text,
    predict_queue_probs,
    run_threshold_sweep,
    train_tfidf_logreg,
    verify_no_leakage,
)
from config import (
    ALLOWED_QUEUES,
    BASELINE_V2_FRAUD_THRESHOLD,
    BASELINE_V2_MODEL_PATH,
    BASELINE_V2_PRED_PATH,
    BASELINE_V2_PROBS_PATH,
    BASELINE_V2_SWEEP_PATH,
    BASELINE_V2_THRESHOLD,
    FALLBACK_QUEUE,
    INTENT_MAP_PATH,
    OOS_LABEL,
    OOS_TRAIN_PATH,
    RANDOM_SEED,
    THRESHOLD_GRID,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)

OOS_INTENT = "out_of_scope"


def build_augmented_training_frame(train_df, oos_df):
    """Combine canonical Banking77 train split with data/oos_train.csv per DG-002."""
    if "text" not in oos_df.columns:
        raise ValueError("OOS training data must include a 'text' column.")
    oos_rows = pd.DataFrame({
        "id": [f"OOS-T-{idx:04d}" for idx in range(1, len(oos_df) + 1)],
        "text": oos_df["text"].values,
        "queue": OOS_LABEL,
        "intent": OOS_INTENT,
    })
    combined = pd.concat(
        [train_df[["id", "text", "queue", "intent"]], oos_rows],
        ignore_index=True,
    )
    combined["clean_text"] = combined["text"].apply(clean_text)
    return combined


def apply_oos_override(vec, clf, prob_df, df, pred_df, fraud_threshold):
    """Map predictions where out_of_scope exceeds top banking probability to HUMAN."""
    classes = list(clf.classes_)
    if OOS_INTENT not in classes:
        return pred_df
    oos_idx = classes.index(OOS_INTENT)
    raw_probs = clf.predict_proba(vec.transform(df["clean_text"].values))
    oos_prob = raw_probs[:, oos_idx]
    mask = (oos_prob > prob_df["top_prob"].values) & (prob_df["fraud_prob"].values < fraud_threshold)
    if np.any(mask):
        pred_df = pred_df.copy()
        pred_df.loc[mask, "queue"] = FALLBACK_QUEUE
    return pred_df


def main():
    parser = argparse.ArgumentParser(description="Train DG-002 baseline_v2 with OOS training class.")
    parser.add_argument("--train", default=str(TRAIN_SPLIT_PATH))
    parser.add_argument("--oos-train", default=str(OOS_TRAIN_PATH))
    parser.add_argument("--val", default=str(VAL_SPLIT_PATH))
    parser.add_argument("--threshold", type=float, default=BASELINE_V2_THRESHOLD)
    parser.add_argument("--fraud-threshold", type=float, default=BASELINE_V2_FRAUD_THRESHOLD)
    args = parser.parse_args()

    train_df = pd.read_csv(args.train)
    oos_df = pd.read_csv(args.oos_train)
    val_df = pd.read_csv(args.val)
    val_df["clean_text"] = val_df["text"].apply(clean_text)

    aug_df = build_augmented_training_frame(train_df, oos_df)
    verify_no_leakage(aug_df, val_df)

    print(
        f"[1/4] Training TF-IDF + Logistic Regression baseline_v2 on {len(aug_df)} rows "
        f"({len(train_df)} banking + {len(oos_df)} OOS, seed={RANDOM_SEED})..."
    )
    vec, clf, intent_to_queue, target_col = train_tfidf_logreg(aug_df, INTENT_MAP_PATH)
    print(f"      Target granularity: {target_col} ({len(clf.classes_)} classes)")

    BASELINE_V2_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "vectorizer": vec,
            "classifier": clf,
            "intent_to_queue": intent_to_queue,
            "queues": ALLOWED_QUEUES,
            "threshold": args.threshold,
            "fraud_threshold": args.fraud_threshold,
            "oos_intent": OOS_INTENT,
            "seed": RANDOM_SEED,
        },
        BASELINE_V2_MODEL_PATH,
    )
    print(f"Saved model bundle to {BASELINE_V2_MODEL_PATH}")

    print(f"[2/4] Scoring validation probabilities on {len(val_df)} rows...")
    prob_df = predict_queue_probs(vec, clf, intent_to_queue, val_df)
    BASELINE_V2_PROBS_PATH.parent.mkdir(parents=True, exist_ok=True)
    prob_df.to_csv(BASELINE_V2_PROBS_PATH, index=False)
    print(f"Saved validation probabilities to {BASELINE_V2_PROBS_PATH}")

    print("[3/4] Running validation threshold sweep...")
    sweep_df = run_threshold_sweep(
        val_df,
        prob_df,
        thresholds=THRESHOLD_GRID,
        fraud_threshold=args.fraud_threshold,
    )
    sweep_df.to_csv(BASELINE_V2_SWEEP_PATH, index=False)
    print(f"Saved threshold sweep table to {BASELINE_V2_SWEEP_PATH}")

    print(
        f"[4/4] Writing baseline_v2 validation predictions "
        f"(threshold={args.threshold}, fraud_threshold={args.fraud_threshold})..."
    )
    final_pred_df = apply_operating_point(
        prob_df, threshold=args.threshold, fraud_threshold=args.fraud_threshold
    )
    final_pred_df = apply_oos_override(
        vec, clf, prob_df, val_df, final_pred_df, args.fraud_threshold
    )
    final_pred_df.to_csv(BASELINE_V2_PRED_PATH, index=False)
    print(f"Saved validation predictions to {BASELINE_V2_PRED_PATH}")


if __name__ == "__main__":
    main()
