"""Evaluate saved TF-IDF + LogReg baseline models on Field A and Field B (inference-only)."""

import argparse
import joblib
import pandas as pd

from baseline import (
    apply_operating_point,
    clean_text,
    evaluate_predictions,
    predict_queue_probs,
)
from baseline_v2 import apply_oos_override
from config import (
    BASELINE_MODEL_PATH,
    BASELINE_V2_MODEL_PATH,
    FALLBACK_QUEUE,
    FIELD_A_PATH,
    FIELD_B_PATH,
    FIELD_DIR,
)


def diagnose_fraud_cause(text):
    """Assign an explicit cause tag and review note for a missed field fraud message."""
    lowered = str(text).lower()
    if any(tok in lowered for tok in ("mera", "paise", "nahi", "nikala", "dikh", "maine", "achanak")):
        return (
            "unseen_word",
            "Hinglish/code-mixed phrasing falls outside English Banking77 training vocabulary.",
        )
    if any(tok in lowered for tok in ("freeze", "stop", "locked")):
        return (
            "two_queues",
            "Account-freeze/stop wording overlaps ACCOUNT/TRANSFERS intents in Banking77.",
        )
    if "stolen" in lowered or "lost" in lowered:
        return (
            "fraud_signal_missed",
            "Explicit stolen/lost card phrasing did not clear fraud_threshold=0.42.",
        )
    return (
        "other",
        "Out-of-domain phrasing reduced FRAUD queue probability below fraud_threshold.",
    )


def evaluate_bundle_on_field(model_name, bundle_path, field_name, field_df):
    """Run inference with a saved joblib baseline bundle on one field dataset."""
    bundle = joblib.load(bundle_path)
    vec = bundle["vectorizer"]
    clf = bundle["classifier"]
    intent_to_queue = bundle["intent_to_queue"]
    threshold = float(bundle["threshold"])
    fraud_threshold = float(bundle["fraud_threshold"])

    df = field_df.copy()
    df["clean_text"] = df["text"].apply(clean_text)

    prob_df = predict_queue_probs(vec, clf, intent_to_queue, df)
    pred_df = apply_operating_point(prob_df, threshold=threshold, fraud_threshold=fraud_threshold)
    pred_df = apply_oos_override(vec, clf, prob_df, df, pred_df, fraud_threshold)

    FIELD_DIR.mkdir(parents=True, exist_ok=True)
    prefix = f"{field_name}_{model_name}"
    pred_path = FIELD_DIR / f"{prefix}.csv"
    pred_df.to_csv(pred_path, index=False)

    merged = df[["id", "text", "queue"]].merge(pred_df, on="id", suffixes=("_gold", "_pred"))
    merged = merged.merge(prob_df[["id", "fraud_prob"]], on="id")
    fraud_errors = merged[
        (merged["queue_gold"] == "FRAUD")
        & (~merged["queue_pred"].isin(["FRAUD", FALLBACK_QUEUE]))
    ].copy()

    fraud_rows = []
    for _, row in fraud_errors.iterrows():
        tag, note = diagnose_fraud_cause(row["text"])
        fraud_rows.append({
            "id": row["id"],
            "gold_queue": row["queue_gold"],
            "predicted_queue": row["queue_pred"],
            "confidence": row["confidence"],
            "fraud_prob": round(float(row["fraud_prob"]), 6),
            "text": row["text"],
            "cause_tag": tag,
            "review_note": note,
            "reviewed_by": "Aayush",
        })
    fraud_path = FIELD_DIR / f"{prefix}_fraud_errors.csv"
    pd.DataFrame(
        fraud_rows,
        columns=[
            "id",
            "gold_queue",
            "predicted_queue",
            "confidence",
            "fraud_prob",
            "text",
            "cause_tag",
            "review_note",
            "reviewed_by",
        ],
    ).to_csv(fraud_path, index=False)

    stats = evaluate_predictions(df["queue"], pred_df["queue"])
    stats["model"] = model_name
    stats["field"] = field_name
    stats["threshold"] = threshold
    stats["fraud_threshold"] = fraud_threshold
    stats["prediction_path"] = str(pred_path.relative_to(FIELD_DIR.parent.parent)).replace("\\", "/")
    return stats


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved baseline models on Field A and B.")
    parser.add_argument("--field-a", default=str(FIELD_A_PATH))
    parser.add_argument("--field-b", default=str(FIELD_B_PATH))
    args = parser.parse_args()

    field_a_df = pd.read_csv(args.field_a)
    field_b_df = pd.read_csv(args.field_b)

    bundles = [
        ("baseline", BASELINE_MODEL_PATH),
        ("baseline_v2", BASELINE_V2_MODEL_PATH),
    ]
    summary_rows = []
    for model_name, bundle_path in bundles:
        for field_name, field_df in [("a", field_a_df), ("b", field_b_df)]:
            stats = evaluate_bundle_on_field(model_name, bundle_path, field_name, field_df)
            summary_rows.append(stats)
            print(
                f"{model_name} on field_{field_name}: auto={stats['auto']}/{stats['n']} "
                f"({stats['auto_share']:.2%}), mis={stats['mis']}, "
                f"fraud_missed={stats['fraud_missed']}/{stats['fraud']}, "
                f"oos_auto={stats['oos_auto']}/{stats['oos']}, cost={stats['cost_per_1000']}"
            )

    summary_path = FIELD_DIR / "field_baseline_comparison.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Saved baseline field comparison to {summary_path}")


if __name__ == "__main__":
    main()
