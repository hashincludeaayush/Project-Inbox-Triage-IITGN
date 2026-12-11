import argparse
import math
import re
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from config import (
    ALLOWED_QUEUES,
    BASELINE_MODEL_PATH,
    BASELINE_PRED_PATH,
    BASELINE_PROBS_PATH,
    BASELINE_SWEEP_PATH,
    COST_FRAUD_MISSED,
    COST_HUMAN,
    COST_MISROUTE,
    ERROR_SHEET_PATH,
    ERROR_TOP_K,
    FALLBACK_QUEUE,
    INTENT_MAP_PATH,
    LOGREG_PARAMS,
    MAX_COST_PER_1000,
    MAX_FRAUD_MISSED_RATE,
    MAX_MISROUTE_AMONG_AUTO,
    MAX_OOS_AUTO_RATE,
    MIN_AUTO_SHARE,
    OOS_LABEL,
    RANDOM_SEED,
    SELECTED_FRAUD_THRESHOLD,
    SELECTED_THRESHOLD,
    TFIDF_PARAMS,
    THRESHOLD_GRID,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)


def clean_text(text):
    """Same normalization as client/accept.py."""
    s = re.sub(r"[^a-z0-9 ]", " ", str(text).lower())
    return re.sub(r"\s+", " ", s).strip()


def verify_no_leakage(train_df, val_df):
    """Hard stop if any validation ID or normalized text leaks into train."""
    id_overlap = set(train_df["id"]).intersection(set(val_df["id"]))
    if len(id_overlap) > 0:
        sys.exit(f"STOP: {len(id_overlap)} overlapping IDs between train and val.")

    train_norms = set(train_df["clean_text"])
    val_in_train = val_df["clean_text"].isin(train_norms).sum()
    if val_in_train > 0:
        sys.exit(f"STOP: {val_in_train} validation messages appear in train. Run accept.py leaks.")


def load_intent_to_queue(map_path):
    """Load official 77-intent -> 7-queue mapping."""
    if not map_path.exists():
        sys.exit(f"STOP: Intent map not found at {map_path}")
    mdf = pd.read_csv(map_path)
    return dict(zip(mdf["intent"].str.strip(), mdf["queue"].str.strip()))


def train_tfidf_logreg(train_df, intent_map_path):
    """Fit TF-IDF + Logistic Regression strictly on training data."""
    np.random.seed(RANDOM_SEED)

    use_intent_level = "intent" in train_df.columns and train_df["intent"].notna().all()
    if use_intent_level:
        intent_to_queue = load_intent_to_queue(intent_map_path)
        target_col = "intent"
    else:
        invalid_labels = set(train_df["queue"]) - set(ALLOWED_QUEUES)
        if invalid_labels:
            sys.exit(f"STOP: Unexpected queue labels in train.csv: {invalid_labels}")
        intent_to_queue = {q: q for q in ALLOWED_QUEUES}
        target_col = "queue"

    vec = TfidfVectorizer(**TFIDF_PARAMS)
    X_train = vec.fit_transform(train_df["clean_text"].values)
    y_train = train_df[target_col].values

    clf = LogisticRegression(**LOGREG_PARAMS)
    clf.fit(X_train, y_train)

    return vec, clf, intent_to_queue, target_col


def predict_queue_probs(vec, clf, intent_to_queue, df):
    """Compute per-queue probabilities by summing class probabilities mapped to each queue."""
    X = vec.transform(df["clean_text"].values)
    raw_probs = clf.predict_proba(X)

    queue_probs = np.zeros((len(df), len(ALLOWED_QUEUES)), dtype=np.float64)
    q_to_col = {q: idx for idx, q in enumerate(ALLOWED_QUEUES)}

    for cls_idx, cls_name in enumerate(clf.classes_):
        mapped_q = intent_to_queue.get(cls_name)
        if mapped_q in q_to_col:
            queue_probs[:, q_to_col[mapped_q]] += raw_probs[:, cls_idx]

    # Empty or punctuation-only strings get zero confidence -> routed to HUMAN
    empty_mask = (df["clean_text"].str.len() == 0).values
    if empty_mask.any():
        queue_probs[empty_mask, :] = 0.0

    prob_df = pd.DataFrame(queue_probs, columns=ALLOWED_QUEUES)
    prob_df.insert(0, "id", df["id"].values)

    best_idx = np.argmax(queue_probs, axis=1)
    prob_df["top_queue"] = [ALLOWED_QUEUES[i] for i in best_idx]
    prob_df["top_prob"] = queue_probs[np.arange(len(df)), best_idx]
    prob_df["fraud_prob"] = prob_df["FRAUD"].values
    return prob_df


def apply_operating_point(prob_df, threshold, fraud_threshold=None):
    """Apply confidence threshold (and optional earlier FRAUD threshold) to produce id,queue,confidence."""
    if fraud_threshold is None:
        fraud_threshold = threshold

    preds = []
    confs = []
    for _, row in prob_df.iterrows():
        top_q = row["top_queue"]
        top_p = float(row["top_prob"])
        fraud_p = float(row["fraud_prob"])

        if fraud_p >= fraud_threshold:
            preds.append("FRAUD")
            confs.append(round(fraud_p, 6))
        elif top_p >= threshold:
            preds.append(top_q)
            confs.append(round(top_p, 6))
        else:
            preds.append(FALLBACK_QUEUE)
            confs.append(round(top_p, 6))

    return pd.DataFrame({
        "id": prob_df["id"].values,
        "queue": preds,
        "confidence": confs,
    })


def evaluate_predictions(gold_series, pred_series):
    """Exact mirror of client/accept.py metrics() and verdicts()."""
    gold = gold_series.values
    pred = pred_series.values
    n = len(gold)

    is_auto = pred != FALLBACK_QUEUE
    n_auto = int(is_auto.sum())
    n_human = n - n_auto
    n_mis = int((is_auto & (pred != gold)).sum())

    is_fraud = gold == "FRAUD"
    n_fraud = int(is_fraud.sum())
    n_fraud_missed = int((is_fraud & (pred != FALLBACK_QUEUE) & (pred != "FRAUD")).sum())

    is_oos = gold == OOS_LABEL
    n_oos = int(is_oos.sum())
    n_oos_auto = int((is_oos & is_auto).sum())

    cost_per_1000 = (
        (n_mis * COST_MISROUTE + n_human * COST_HUMAN + n_fraud_missed * COST_FRAUD_MISSED)
        / float(n)
        * 1000.0
    )

    auto_share = n_auto / float(n)
    mis_rate = (n_mis / float(n_auto)) if n_auto > 0 else 0.0
    fraud_miss_rate = (n_fraud_missed / float(n_fraud)) if n_fraud > 0 else 0.0
    oos_auto_rate = (n_oos_auto / float(n_oos)) if n_oos > 0 else 0.0

    fraud_limit = math.floor(n_fraud * MAX_FRAUD_MISSED_RATE + 1e-9)
    oos_limit = math.floor(n_oos * MAX_OOS_AUTO_RATE + 1e-9)

    pass_fraud = n_fraud_missed <= fraud_limit
    pass_oos = n_oos_auto <= oos_limit
    pass_mis = mis_rate <= MAX_MISROUTE_AMONG_AUTO + 1e-12
    pass_auto = auto_share >= MIN_AUTO_SHARE - 1e-12
    pass_cost = cost_per_1000 < MAX_COST_PER_1000

    return {
        "n": n,
        "auto": n_auto,
        "auto_share": round(auto_share, 4),
        "mis": n_mis,
        "mis_rate": round(mis_rate, 4),
        "fraud": n_fraud,
        "fraud_missed": n_fraud_missed,
        "fraud_limit": fraud_limit,
        "fraud_miss_rate": round(fraud_miss_rate, 4),
        "oos": n_oos,
        "oos_auto": n_oos_auto,
        "oos_limit": oos_limit,
        "oos_auto_rate": round(oos_auto_rate, 4),
        "humans": n_human,
        "cost_per_1000": round(cost_per_1000, 2),
        "pass_fraud": pass_fraud,
        "pass_oos": pass_oos,
        "pass_mis": pass_mis,
        "pass_auto": pass_auto,
        "pass_cost": pass_cost,
        "all_pass": bool(pass_fraud and pass_oos and pass_mis and pass_auto and pass_cost),
    }


def run_threshold_sweep(val_df, prob_df, thresholds, fraud_threshold=None):
    """Evaluate all candidate thresholds on validation split."""
    rows = []
    for th in thresholds:
        f_th = fraud_threshold if fraud_threshold is not None else th
        pred_df = apply_operating_point(prob_df, threshold=th, fraud_threshold=f_th)
        stats = evaluate_predictions(val_df["queue"], pred_df["queue"])
        stats["threshold"] = th
        stats["fraud_threshold"] = f_th
        rows.append(stats)

    sweep_df = pd.DataFrame(rows)
    cols = [
        "threshold",
        "fraud_threshold",
        "all_pass",
        "auto_share",
        "mis_rate",
        "fraud_missed",
        "fraud_limit",
        "oos_auto",
        "oos_limit",
        "cost_per_1000",
        "auto",
        "mis",
        "humans",
        "pass_fraud",
        "pass_oos",
        "pass_mis",
        "pass_auto",
        "pass_cost",
    ]
    return sweep_df[cols]


def export_error_sheet(val_df, pred_df, out_path, top_k=30):
    """Populate docs/ERROR_SHEET_baseline.csv with top-K most confident auto-routed misroutes."""
    merged = val_df[["id", "text", "queue"]].rename(columns={"queue": "gold_queue"}).merge(
        pred_df[["id", "queue", "confidence"]].rename(columns={"queue": "predicted_queue"}),
        on="id",
    )
    errors = merged[
        (merged["predicted_queue"] != FALLBACK_QUEUE)
        & (merged["predicted_queue"] != merged["gold_queue"])
    ].copy()
    errors = errors.sort_values(by="confidence", ascending=False).head(top_k).reset_index(drop=True)
    annotation_columns = ["cause_tag", "note", "reviewer"]
    if out_path.exists():
        existing = pd.read_csv(out_path)
        required_columns = {"id", "gold_queue", "predicted_queue", *annotation_columns}
        missing_columns = required_columns - set(existing.columns)
        if missing_columns:
            raise ValueError(
                f"Cannot preserve error-sheet annotations in {out_path}; missing "
                f"columns: {', '.join(sorted(missing_columns))}"
            )
        if existing["id"].duplicated().any():
            raise ValueError(f"Cannot preserve error-sheet annotations in {out_path}; duplicate IDs found")
        has_annotations = (
            existing[annotation_columns]
            .fillna("")
            .astype(str)
            .apply(lambda column: column.str.strip().ne(""))
            .any()
            .any()
        )
        if has_annotations:
            sample_columns = ["id", "gold_queue", "predicted_queue"]
            old_sample = existing[sample_columns].astype(str).sort_values("id").reset_index(drop=True)
            new_sample = errors[sample_columns].astype(str).sort_values("id").reset_index(drop=True)
            if not old_sample.equals(new_sample):
                raise ValueError(
                    f"Refusing to overwrite reviewed error sheet {out_path} because the "
                    "misroute sample changed; save the new sample to a separate file"
                )
        errors = errors.merge(
            existing[["id", *annotation_columns]],
            on="id",
            how="left",
            validate="many_to_one",
        )
        errors[annotation_columns] = errors[annotation_columns].fillna("")
    else:
        errors[annotation_columns] = ""

    cols = ["id", "text", "gold_queue", "predicted_queue", "confidence", *annotation_columns]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    errors[cols].to_csv(out_path, index=False)
    print(f"Wrote top {len(errors)} confident misroutes to {out_path}")


def load_prediction_csv(path):
    """Load an explicit prediction file for error-sheet export."""
    prediction_path = Path(path)
    if not prediction_path.exists():
        raise ValueError(f"--predictions file not found: {prediction_path}")

    pred_df = pd.read_csv(prediction_path)
    missing_columns = {"id", "queue", "confidence"} - set(pred_df.columns)
    if missing_columns:
        raise ValueError(
            "--predictions must contain id,queue,confidence columns; missing "
            f"{', '.join(sorted(missing_columns))}"
        )
    return pred_df


def main():
    parser = argparse.ArgumentParser(description="Train TF-IDF + LogReg baseline and sweep thresholds.")
    parser.add_argument("--train", default=str(TRAIN_SPLIT_PATH))
    parser.add_argument("--val", default=str(VAL_SPLIT_PATH))
    parser.add_argument("--threshold", type=float, default=SELECTED_THRESHOLD)
    parser.add_argument("--fraud-threshold", type=float, default=SELECTED_FRAUD_THRESHOLD)
    parser.add_argument("--write-errors", action="store_true", help="Write top 30 misroutes to docs/ERROR_SHEET_baseline.csv")
    parser.add_argument(
        "--predictions",
        default=None,
        help="Optional existing id,queue,confidence prediction CSV to use for --write-errors",
    )
    args = parser.parse_args()

    train_df = pd.read_csv(args.train)
    val_df = pd.read_csv(args.val)

    train_df["clean_text"] = train_df["text"].apply(clean_text)
    val_df["clean_text"] = val_df["text"].apply(clean_text)

    verify_no_leakage(train_df, val_df)

    print(f"[1/4] Training TF-IDF + Logistic Regression on {len(train_df)} rows (seed={RANDOM_SEED})...")
    vec, clf, intent_to_queue, target_col = train_tfidf_logreg(train_df, INTENT_MAP_PATH)
    print(f"      Target granularity: {target_col} ({len(clf.classes_)} classes)")

    BASELINE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "vectorizer": vec,
            "classifier": clf,
            "intent_to_queue": intent_to_queue,
            "queues": ALLOWED_QUEUES,
            "threshold": args.threshold,
            "fraud_threshold": args.fraud_threshold,
            "seed": RANDOM_SEED,
        },
        BASELINE_MODEL_PATH,
    )
    print(f"Saved model bundle to {BASELINE_MODEL_PATH}")

    print(f"[2/4] Scoring validation probabilities on {len(val_df)} rows...")
    prob_df = predict_queue_probs(vec, clf, intent_to_queue, val_df)
    BASELINE_PROBS_PATH.parent.mkdir(parents=True, exist_ok=True)
    prob_df.to_csv(BASELINE_PROBS_PATH, index=False)
    print(f"Saved validation probabilities to {BASELINE_PROBS_PATH}")

    print("[3/4] Running validation threshold sweep...")
    sweep_df = run_threshold_sweep(
        val_df,
        prob_df,
        thresholds=THRESHOLD_GRID,
        fraud_threshold=args.fraud_threshold,
    )
    sweep_df.to_csv(BASELINE_SWEEP_PATH, index=False)
    print(f"Saved threshold sweep table to {BASELINE_SWEEP_PATH}\n")
    print(
        sweep_df[
            [
                "threshold",
                "fraud_threshold",
                "all_pass",
                "auto_share",
                "mis_rate",
                "fraud_missed",
                "oos_auto",
                "cost_per_1000",
            ]
        ].to_string(index=False)
    )

    print(
        f"\n[4/4] Writing selected operating-point predictions "
        f"(threshold={args.threshold}, fraud_threshold={args.fraud_threshold})..."
    )
    final_pred_df = apply_operating_point(
        prob_df, threshold=args.threshold, fraud_threshold=args.fraud_threshold
    )
    final_pred_df.to_csv(BASELINE_PRED_PATH, index=False)
    print(f"Saved validation predictions to {BASELINE_PRED_PATH}")

    if args.write_errors:
        if args.predictions is None:
            export_pred_df = final_pred_df
        else:
            try:
                export_pred_df = load_prediction_csv(args.predictions)
            except ValueError as exc:
                parser.error(str(exc))
        export_error_sheet(
            val_df,
            export_pred_df,
            ERROR_SHEET_PATH,
            top_k=ERROR_TOP_K,
        )


if __name__ == "__main__":
    main()