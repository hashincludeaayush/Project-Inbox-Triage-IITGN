"""Evaluate saved TF-IDF + Logistic Regression bundles on the labelled testing CSV."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.baseline import apply_operating_point, clean_text, predict_queue_probs
from src.baseline_v2 import apply_oos_override
from src.config import (
    ALLOWED_QUEUES,
    BASELINE_MODEL_PATH,
    BASELINE_V2_MODEL_PATH,
    FALLBACK_QUEUE,
    INTENT_MAP_PATH,
    OOS_LABEL,
)


DEFAULT_TESTING_CSV = ROOT_DIR / "data" / "testing_set.csv"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "results" / "testing"
FROZEN_TEST_PATH = ROOT_DIR / "data" / "frozen_test.csv"
REQUIRED_COLUMNS = ["id", "text", "intent", "queue"]
BANK_QUEUES = [
    "FRAUD",
    "CARDS",
    "CHARGES",
    "TRANSFERS",
    "TOPUPS",
    "ACCOUNT",
    "CASH",
]
QUEUE_LABELS = BANK_QUEUES + [OOS_LABEL]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header: " + str(path))
        return reader.fieldnames, list(reader)


def normalize_text(text):
    import re

    value = str(text).lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def read_intent_map():
    fields, rows = read_csv(INTENT_MAP_PATH)
    if "intent" not in fields or "queue" not in fields:
        raise ValueError("Intent map must contain intent and queue columns.")
    return {
        (row["intent"] or "").strip(): (row["queue"] or "").strip()
        for row in rows
        if (row["intent"] or "").strip()
    }


def validate_testing_rows(fields, rows, classifier_classes, intent_to_queue):
    missing = [column for column in REQUIRED_COLUMNS if column not in fields]
    if missing:
        raise ValueError("Testing CSV is missing required columns: " + ", ".join(missing))
    if not rows:
        raise ValueError("Testing CSV contains no data rows.")

    seen_ids = set()
    validated = []
    invalid = []
    allowed_classes = set(classifier_classes)
    for row_number, row in enumerate(rows, start=2):
        row_id = (row.get("id") or "").strip()
        text = row.get("text") or ""
        raw_intent = (row.get("intent") or "").strip()
        raw_queue = (row.get("queue") or "").strip()
        issues = []

        if not row_id:
            issues.append("blank id")
        elif row_id in seen_ids:
            issues.append("duplicate id")
        seen_ids.add(row_id)
        if not text.strip():
            issues.append("blank text")
        if not raw_intent:
            issues.append("blank intent")
        if not raw_queue:
            issues.append("blank queue")

        intent = OOS_LABEL if raw_intent.lower() == "out_of_scope" else raw_intent
        if intent != OOS_LABEL and intent not in allowed_classes:
            if intent not in intent_to_queue:
                issues.append("unknown intent")
        expected_queue = OOS_LABEL if intent == OOS_LABEL else intent_to_queue.get(intent)
        if expected_queue is None:
            issues.append("intent has no official queue mapping")
        if raw_queue not in QUEUE_LABELS:
            issues.append("invalid queue label")
        elif expected_queue is not None and raw_queue != expected_queue:
            issues.append("queue does not match official intent mapping")

        if issues:
            invalid.append({"row": row_number, "id": row_id, "issues": issues})
            continue
        validated.append({
            "id": row_id,
            "text": text,
            "raw_intent": raw_intent,
            "intent": intent,
            "true_queue": expected_queue,
        })

    if invalid:
        raise ValueError("Testing CSV contains invalid rows: " + json.dumps(invalid))
    if len(seen_ids) != len(rows):
        raise ValueError("Testing CSV does not have one unique ID per row.")
    return validated


def classification_summary(true_labels, predicted_labels, labels):
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels, predicted_labels, labels=labels, zero_division=0
    )
    macro = precision_recall_fscore_support(
        true_labels, predicted_labels, labels=labels, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        true_labels, predicted_labels, labels=labels, average="weighted", zero_division=0
    )
    matrix = confusion_matrix(true_labels, predicted_labels, labels=labels)
    per_class = [
        {
            "label": label,
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(labels)
    ]
    return {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "per_class": per_class,
        "confusion_matrix_labels": labels,
        "confusion_matrix": matrix.tolist(),
    }


def route_summary(testing_rows, decisions):
    total = len(testing_rows)
    auto_indices = [i for i, decision in enumerate(decisions) if decision != FALLBACK_QUEUE]
    misroutes = [
        i for i in auto_indices
        if decisions[i] != testing_rows[i]["true_queue"]
    ]
    fraud_indices = [i for i, row in enumerate(testing_rows) if row["true_queue"] == "FRAUD"]
    fraud_missed = [
        i for i in fraud_indices
        if decisions[i] not in (FALLBACK_QUEUE, "FRAUD")
    ]
    oos_indices = [i for i, row in enumerate(testing_rows) if row["true_queue"] == OOS_LABEL]
    oos_auto = [i for i in oos_indices if decisions[i] != FALLBACK_QUEUE]
    humans = total - len(auto_indices)
    misroute_cost = 40 * len(misroutes)
    human_cost = 12 * humans
    fraud_cost = 2000 * len(fraud_missed)
    total_cost = misroute_cost + human_cost + fraud_cost
    auto_share = len(auto_indices) / total if total else 0.0
    misroute_rate = len(misroutes) / len(auto_indices) if auto_indices else 0.0

    fraud_limit = math.floor(len(fraud_indices) * 4 / 240 + 1e-9)
    oos_limit = math.floor(len(oos_indices) * 30 / 300 + 1e-9)
    cost_per_1000 = total_cost / total * 1000 if total else 0.0
    checks = [
        {
            "metric": "Fraud routed to a wrong non-fraud queue",
            "observed": len(fraud_missed),
            "limit": fraud_limit,
            "passed": len(fraud_missed) <= fraud_limit,
        },
        {
            "metric": "Out-of-scope messages automatically routed",
            "observed": len(oos_auto),
            "limit": oos_limit,
            "passed": len(oos_auto) <= oos_limit,
        },
        {
            "metric": "Misroutes among auto-routed messages",
            "observed_rate": misroute_rate,
            "reference_rate": 0.03,
            "passed": misroute_rate <= 0.03,
        },
        {
            "metric": "Messages automatically routed",
            "observed_rate": auto_share,
            "reference_rate": 0.70,
            "passed": auto_share >= 0.70,
        },
        {
            "metric": "Cost per 1,000 messages",
            "observed_cost_per_1000": cost_per_1000,
            "reference_cost_per_1000": 12000,
            "passed": cost_per_1000 < 12000,
        },
    ]
    return {
        "total_messages": total,
        "auto_routed": len(auto_indices),
        "sent_to_human": humans,
        "auto_routing_percent": 100.0 * auto_share,
        "misroutes_among_auto_routed": len(misroutes),
        "misroute_percent_among_auto_routed": 100.0 * misroute_rate,
        "fraud_messages": len(fraud_indices),
        "fraud_routed_to_wrong_non_fraud_queue": len(fraud_missed),
        "out_of_scope_messages": len(oos_indices),
        "out_of_scope_automatically_routed": len(oos_auto),
        "cost": {
            "misroute_cost": misroute_cost,
            "human_routing_cost": human_cost,
            "missed_fraud_additional_cost": fraud_cost,
            "total_estimated_cost": total_cost,
            "cost_per_1000_messages": cost_per_1000,
        },
        "acceptance_comparison": {
            "label": "Diagnostic comparison only - not official frozen-test acceptance",
            "checks": checks,
        },
    }


def run_inference(testing_rows, bundle, model_name):
    vec = bundle["vectorizer"]
    clf = bundle["classifier"]
    intent_to_queue = bundle["intent_to_queue"]
    threshold = float(bundle["threshold"])
    fraud_threshold = float(bundle["fraud_threshold"])
    df = pd.DataFrame(testing_rows)
    df["clean_text"] = df["text"].apply(clean_text)

    prob_df = predict_queue_probs(vec, clf, intent_to_queue, df)
    pred_df = apply_operating_point(prob_df, threshold, fraud_threshold)
    if model_name == "tfidf_lr_v2":
        pred_df = apply_oos_override(
            vec, clf, prob_df, df, pred_df, fraud_threshold
        )

    raw_intents = clf.predict(vec.transform(df["clean_text"].values))
    prediction_rows = []
    predicted_intents = []
    predicted_queues = []
    decisions = []

    for row, raw_intent, prob_row, pred_row in zip(
        testing_rows,
        raw_intents,
        prob_df.itertuples(index=False),
        pred_df.itertuples(index=False),
    ):
        canonical_intent = "OUT_OF_SCOPE" if str(raw_intent) == "out_of_scope" else str(raw_intent)
        predicted_queue = intent_to_queue.get(raw_intent)
        if canonical_intent == "OUT_OF_SCOPE":
            predicted_queue = OOS_LABEL
        decision = str(pred_row.queue)
        decisions.append(decision)
        predicted_intents.append(canonical_intent)
        predicted_queues.append(predicted_queue or OOS_LABEL)
        prediction_rows.append({
            "id": row["id"],
            "text": row["text"],
            "true_label": row["raw_intent"],
            "true_queue": row["true_queue"],
            "predicted_intent": canonical_intent,
            "predicted_queue": predicted_queue or OOS_LABEL,
            "confidence": format(float(pred_row.confidence), ".10f"),
            "decision": decision,
            "correct": str(canonical_intent == row["intent"]).lower(),
            "is_fraud": str(row["true_queue"] == "FRAUD").lower(),
            "is_out_of_scope": str(row["true_queue"] == OOS_LABEL).lower(),
        })

    return (
        prediction_rows,
        predicted_intents,
        predicted_queues,
        decisions,
        prob_df,
    )


def write_predictions(path, prediction_rows):
    fields = [
        "id", "text", "true_label", "true_queue", "predicted_intent",
        "predicted_queue", "confidence", "decision", "correct",
        "is_fraud", "is_out_of_scope",
    ]
    with Path(path).open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(prediction_rows)


def write_per_class(path, rows, label_name):
    fields = [label_name, "precision", "recall", "f1", "support"]
    with Path(path).open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                label_name: row["label"],
                "precision": format(row["precision"], ".10f"),
                "recall": format(row["recall"], ".10f"),
                "f1": format(row["f1"], ".10f"),
                "support": row["support"],
            })


def write_confusion_matrix(path, matrix, labels, count):
    figure, axis = plt.subplots(figsize=(11, 9))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted queue",
        ylabel="True queue",
        title="Testing-set queue confusion matrix (" + str(count) + " messages)",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    largest = max(max(row) for row in matrix)
    cutoff = max(largest, 1) / 2.0
    for row_index in range(len(labels)):
        for column_index in range(len(labels)):
            value = int(matrix[row_index][column_index])
            axis.text(
                column_index, row_index, str(value),
                ha="center", va="center",
                color="white" if value > cutoff else "black",
                fontsize=8,
            )
    figure.tight_layout()
    figure.savefig(path, dpi=180, metadata={"Software": "matplotlib"})
    plt.close(figure)


def git_value(*arguments):
    try:
        return subprocess.run(
            ["git", *arguments],
            cwd=ROOT_DIR,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def overlap_audit(testing_rows):
    test_texts = [normalize_text(row["text"]) for row in testing_rows]
    test_unique = set(test_texts)
    paths = [
        ("training split", ROOT_DIR / "data" / "splits" / "train.csv"),
        ("OOS training data", ROOT_DIR / "data" / "oos_train.csv"),
        ("validation split", ROOT_DIR / "data" / "splits" / "val.csv"),
        ("OOS validation data", ROOT_DIR / "data" / "oos_val.csv"),
        ("frozen test", FROZEN_TEST_PATH),
    ]
    datasets = []
    all_reference = set()
    for name, path in paths:
        if not path.is_file():
            datasets.append({"dataset": name, "path": str(path), "status": "not present"})
            continue
        fields, rows = read_csv(path)
        if "text" not in fields:
            datasets.append({"dataset": name, "path": str(path), "status": "no text column"})
            continue
        other = {normalize_text(row.get("text") or "") for row in rows}
        other.discard("")
        all_reference.update(other)
        overlap_count = sum(text in other for text in test_texts)
        datasets.append({
            "dataset": name,
            "path": str(path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "status": "checked",
            "rows": len(rows),
            "overlapping_testing_rows": overlap_count,
            "unique_overlapping_texts": len(test_unique.intersection(other)),
            "testing_rows_percent": round(100.0 * overlap_count / len(testing_rows), 4),
        })
    counts = Counter(test_texts)
    return {
        "normalization": "lowercase, replace non-alphanumeric characters with spaces, collapse whitespace, strip",
        "testing_rows": len(testing_rows),
        "unique_normalized_testing_texts": len(test_unique),
        "duplicate_text_groups": sum(count > 1 for count in counts.values()),
        "duplicate_text_excess_rows": sum(count - 1 for count in counts.values()),
        "datasets": datasets,
        "any_overlap_rows": sum(text in all_reference for text in test_texts),
        "any_overlap_percent": round(
            100.0 * sum(text in all_reference for text in test_texts) / len(testing_rows),
            4,
        ),
    }


def make_report(metrics, output_paths):
    model = metrics["model"]
    routing = metrics["routing"]
    queue_metrics = metrics["queue_classification"]
    classification = metrics["classification"]
    lines = [
        "# TF-IDF + Logistic Regression diagnostic evaluation",
        "",
        "**Scope:** Additional labelled testing-set diagnostic only. This is not the bank's official frozen-test evaluation.",
        "",
        "## Dataset",
        "",
        "- Input: `" + metrics["dataset"]["path"] + "`.",
        "- Rows evaluated: " + str(metrics["dataset"]["rows"]) + ".",
        "- Ground truth queue labels were validated against `client/intent_to_queue.csv`.",
        "",
        "## Model and inference configuration",
        "",
        "- Architecture: `" + model["architecture"] + "`.",
        "- Joblib bundle: `" + model["checkpoint_path"] + "`.",
        "- Bundle SHA256: `" + model["checkpoint_sha256"] + "`.",
        "- TF-IDF vocabulary size: " + str(model["tfidf_vocabulary_size"]) + ".",
        "- Logistic Regression classes: " + str(model["class_count"]) + ".",
        "- Selected threshold: " + str(model["selected_threshold"]) + ".",
        "- Selected fraud threshold: " + str(model["selected_fraud_threshold"]) + ".",
        "- V2 OOS override: " + str(model["v2_oos_override"]) + ".",
        "",
        "## Classification results",
        "",
        "| Metric | Intent | Queue |",
        "|---|---:|---:|",
        "| Accuracy | " + format(classification["accuracy"], ".4f") + " | "
        + format(queue_metrics["accuracy"], ".4f") + " |",
        "| Macro precision | " + format(classification["macro_precision"], ".4f") + " | "
        + format(queue_metrics["macro_precision"], ".4f") + " |",
        "| Macro recall | " + format(classification["macro_recall"], ".4f") + " | "
        + format(queue_metrics["macro_recall"], ".4f") + " |",
        "| Macro F1 | " + format(classification["macro_f1"], ".4f") + " | "
        + format(queue_metrics["macro_f1"], ".4f") + " |",
        "",
        "## Routing and business cost",
        "",
        "| Measure | Result |",
        "|---|---:|",
        "| Total messages | " + str(routing["total_messages"]) + " |",
        "| Auto-routed | " + str(routing["auto_routed"]) + " (" + format(routing["auto_routing_percent"], ".2f") + "%) |",
        "| Sent to HUMAN | " + str(routing["sent_to_human"]) + " |",
        "| Misroutes among auto-routed | " + str(routing["misroutes_among_auto_routed"]) + " (" + format(routing["misroute_percent_among_auto_routed"], ".2f") + "%) |",
        "| Fraud routed to wrong non-fraud queue | " + str(routing["fraud_routed_to_wrong_non_fraud_queue"]) + " |",
        "| OOS automatically routed | " + str(routing["out_of_scope_automatically_routed"]) + " |",
        "| Cost per 1,000 messages | Rs " + format(routing["cost"]["cost_per_1000_messages"], ",.2f") + " |",
        "",
        "## Exact-text overlap audit",
        "",
        "- Unique normalized testing messages: "
        + str(metrics["overlap_audit"]["unique_normalized_testing_texts"])
        + " / " + str(metrics["dataset"]["rows"]) + ".",
        "- Testing rows overlapping any checked dataset: "
        + str(metrics["overlap_audit"]["any_overlap_rows"])
        + " (" + format(metrics["overlap_audit"]["any_overlap_percent"], ".2f") + "%).",
        "",
        "## Safeguards",
        "",
        "- No retraining, threshold selection, or frozen-test scoring was performed.",
        "- The joblib bundle was loaded read-only and checked before and after inference.",
        "- The testing pipeline does not modify the saved vectorizer or classifier.",
        "",
        "## Generated artifacts",
        "",
    ]
    for path in output_paths:
        lines.append("- `" + str(path.relative_to(ROOT_DIR)).replace("\\", "/") + "`")
    return "\n".join(lines) + "\n"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate a saved TF-IDF + Logistic Regression bundle on testing_set.csv."
    )
    parser.add_argument("--model", choices=["tfidf_lr", "tfidf_lr_v2"], default="tfidf_lr_v2")
    parser.add_argument("--testing-csv", default=str(DEFAULT_TESTING_CSV))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    testing_path = Path(args.testing_csv).resolve()
    output_dir = Path(args.output_dir).resolve()
    if testing_path == FROZEN_TEST_PATH.resolve():
        raise ValueError("The official frozen-test file cannot be used as diagnostic input.")

    model_path = BASELINE_V2_MODEL_PATH if args.model == "tfidf_lr_v2" else BASELINE_MODEL_PATH
    bundle_hash_before = sha256_file(model_path)
    bundle = joblib.load(model_path)
    vec = bundle["vectorizer"]
    clf = bundle["classifier"]

    fields, raw_rows = read_csv(testing_path)
    intent_to_queue = read_intent_map()
    testing_rows = validate_testing_rows(fields, raw_rows, clf.classes_, intent_to_queue)
    prediction_rows, predicted_intents, predicted_queues, decisions, prob_df = run_inference(
        testing_rows, bundle, args.model
    )

    bundle_hash_after = sha256_file(model_path)
    if bundle_hash_before != bundle_hash_after:
        raise RuntimeError("Joblib bundle changed during evaluation.")

    intent_labels = sorted(set(row["intent"] for row in testing_rows) | set(predicted_intents))
    canonical_true_intents = [row["intent"] for row in testing_rows]
    queue_metrics = classification_summary(
        [row["true_queue"] for row in testing_rows],
        predicted_queues,
        QUEUE_LABELS,
    )
    intent_metrics = classification_summary(
        canonical_true_intents,
        predicted_intents,
        intent_labels,
    )
    routing = route_summary(testing_rows, decisions)
    relative_testing_path = str(testing_path)
    try:
        relative_testing_path = str(testing_path.relative_to(ROOT_DIR)).replace("\\", "/")
    except ValueError:
        pass

    script_path = Path(__file__).resolve()
    metric_data = {
        "evaluation_type": "diagnostic testing-set evaluation; not frozen-test acceptance",
        "dataset": {
            "path": relative_testing_path,
            "sha256": sha256_file(testing_path),
            "rows": len(testing_rows),
            "columns": fields,
            "id_count": len({row["id"] for row in prediction_rows}),
            "intent_distribution": dict(Counter(row["intent"] for row in testing_rows)),
            "queue_distribution": dict(Counter(row["true_queue"] for row in testing_rows)),
        },
        "overlap_audit": overlap_audit(testing_rows),
        "model": {
            "architecture": "TF-IDF + Logistic Regression",
            "model_key": args.model,
            "checkpoint_path": str(model_path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "checkpoint_sha256": bundle_hash_before,
            "tfidf_vocabulary_size": len(vec.vocabulary_),
            "class_count": len(clf.classes_),
            "selected_threshold": float(bundle["threshold"]),
            "selected_fraud_threshold": float(bundle["fraud_threshold"]),
            "v2_oos_override": args.model == "tfidf_lr_v2",
            "tfidf_parameters": dict(bundle.get("tfidf_params", {})),
            "device": "cpu",
        },
        "classification": intent_metrics,
        "queue_classification": queue_metrics,
        "routing": routing,
        "evaluation": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "repository_commit": git_value("rev-parse", "HEAD"),
            "script_path": str(script_path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "script_sha256": sha256_file(script_path),
            "training_triggered": False,
            "frozen_test_predictions_or_scoring_run": False,
            "bundle_hash_before": bundle_hash_before,
            "bundle_hash_after": bundle_hash_after,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "baseline_v2" if args.model == "tfidf_lr_v2" else "baseline"
    prediction_path = output_dir / (prefix + "_testing_predictions.csv")
    metrics_path = output_dir / (prefix + "_testing_metrics.json")
    report_path = output_dir / (prefix + "_testing_report.md")
    confusion_path = output_dir / (prefix + "_testing_confusion_matrix.png")
    per_intent_path = output_dir / (prefix + "_testing_per_intent.csv")
    per_queue_path = output_dir / (prefix + "_testing_per_queue.csv")
    output_paths = [
        prediction_path, metrics_path, report_path, confusion_path,
        per_intent_path, per_queue_path,
    ]

    write_predictions(prediction_path, prediction_rows)
    write_per_class(per_intent_path, intent_metrics["per_class"], "intent")
    write_per_class(per_queue_path, queue_metrics["per_class"], "queue")
    write_confusion_matrix(
        confusion_path,
        queue_metrics["confusion_matrix"],
        queue_metrics["confusion_matrix_labels"],
        len(testing_rows),
    )
    metrics_path.write_text(json.dumps(metric_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path.write_text(make_report(metric_data, output_paths), encoding="utf-8")

    for path in output_paths:
        print("Saved " + str(path))
    print(
        "Evaluated " + str(len(testing_rows))
        + " messages; intent accuracy=" + format(intent_metrics["accuracy"], ".4f")
        + ", intent macro F1=" + format(intent_metrics["macro_f1"], ".4f")
        + ", queue macro F1=" + format(queue_metrics["macro_f1"], ".4f")
    )


if __name__ == "__main__":
    main()
