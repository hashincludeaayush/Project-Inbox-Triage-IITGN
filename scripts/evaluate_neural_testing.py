"""Evaluate the frozen Mean Embedding model on a separate labelled CSV."""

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
import torch
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_recall_fscore_support


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.neural import HUMAN
from src.neural import OUT_OF_SCOPE
from src.neural import UNK
from src.neural import encode_text
from src.neural import normalize_text
from src.neural import tokenize
from src.neural_config import INTENT_MAP_PATH
from src.predict import MODEL_PATH
from src.predict import load_predictor
from src.predict import predict_message


DEFAULT_TESTING_CSV = ROOT_DIR / "data" / "testing_set.csv"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "results" / "testing"
FREEZE_MANIFEST_PATH = ROOT_DIR / "results" / "neural" / "inference_freeze.json"
FROZEN_TEST_PATH = ROOT_DIR / "data" / "frozen_test.csv"
CONFIG_PATH = ROOT_DIR / "src" / "neural_config.py"
PREDICTOR_PATH = ROOT_DIR / "src" / "predict.py"
PHASE3_CONFIG_PATH = (
    ROOT_DIR / "results" / "neural" / "phase3" / "mean_embedding"
    / "phase3_config.json"
)

BANK_QUEUES = [
    "FRAUD",
    "CARDS",
    "CHARGES",
    "TRANSFERS",
    "TOPUPS",
    "ACCOUNT",
    "CASH",
]
QUEUE_LABELS = BANK_QUEUES + [OUT_OF_SCOPE]
ALLOWED_GOLD_QUEUES = set(QUEUE_LABELS)
REQUIRED_COLUMNS = ["id", "text", "intent", "queue"]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value):
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_csv(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("CSV file not found: " + str(path))

    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header: " + str(path))
        rows = list(reader)
        return reader.fieldnames, rows


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as source:
        return json.load(source)


def read_official_intent_map():
    fields, rows = read_csv(INTENT_MAP_PATH)
    if "intent" not in fields or "queue" not in fields:
        raise ValueError("Official intent map must have intent and queue columns.")

    mapping = {}
    for row_number, row in enumerate(rows, start=2):
        intent = (row.get("intent") or "").strip()
        queue = (row.get("queue") or "").strip()
        if not intent or queue not in BANK_QUEUES:
            raise ValueError(
                "Invalid official intent map row " + str(row_number) + "."
            )
        if intent in mapping:
            raise ValueError("Duplicate intent in official intent map: " + intent)
        mapping[intent] = queue
    return mapping


def canonical_intent(value):
    value = value.strip()
    if value.lower() == "out_of_scope":
        return OUT_OF_SCOPE
    return value


def validate_model_artifacts():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Selected model checkpoint not found: " + str(MODEL_PATH))

    freeze = read_json(FREEZE_MANIFEST_PATH)
    frozen_model = freeze.get("model", {})
    frozen_operating_point = freeze.get("operating_point", {})
    frozen_code = freeze.get("inference_code", {})

    checkpoint_hash = sha256_file(MODEL_PATH)
    expected_checkpoint_hash = frozen_model.get("checkpoint_sha256")
    if checkpoint_hash != expected_checkpoint_hash:
        raise ValueError(
            "Selected checkpoint hash does not match the retained inference freeze."
        )
    if frozen_model.get("architecture") != "mean_embedding":
        raise ValueError("The retained inference freeze does not select Mean Embedding.")
    if frozen_model.get("checkpoint_path") != str(
        Path(MODEL_PATH).relative_to(ROOT_DIR)
    ).replace("\\", "/"):
        raise ValueError("Checkpoint path differs from the retained inference freeze.")
    if sha256_file(CONFIG_PATH) != frozen_code.get("configuration_sha256"):
        raise ValueError(
            "Neural configuration differs from the retained inference freeze."
        )
    if sha256_file(PREDICTOR_PATH) != frozen_code.get("predictor_sha256"):
        raise ValueError(
            "Inference code differs from the retained inference freeze."
        )
    if sha256_file(PHASE3_CONFIG_PATH) != frozen_operating_point.get(
        "selection_artifact_sha256"
    ):
        raise ValueError(
            "Validation operating-point artifact differs from the retained freeze."
        )

    predictor = load_predictor()
    model, vocab, label_to_index, intent_to_queue, max_length, threshold = predictor
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("architecture") != "mean_embedding":
        raise ValueError("Checkpoint architecture is not Mean Embedding.")

    settings = checkpoint.get("settings")
    if not isinstance(settings, dict):
        raise ValueError("Checkpoint is missing its saved training settings.")
    if int(settings.get("max_length", -1)) != max_length:
        raise ValueError("Loaded max length differs from checkpoint settings.")
    if int(settings.get("embedding_dim", -1)) != model.embedding.embedding_dim:
        raise ValueError("Loaded embedding dimension differs from checkpoint settings.")

    official_map = read_official_intent_map()
    if intent_to_queue != official_map:
        raise ValueError(
            "Checkpoint intent-to-queue mapping differs from the official mapping."
        )
    if len(label_to_index) != 78 or OUT_OF_SCOPE not in label_to_index:
        raise ValueError("Checkpoint does not contain the expected 78-class map.")
    if len(vocab) != model.embedding.num_embeddings or UNK not in vocab:
        raise ValueError("Checkpoint vocabulary does not match the loaded model.")
    if threshold != frozen_operating_point.get("inference_threshold"):
        raise ValueError(
            "Loaded threshold differs from the retained validation operating point."
        )
    if threshold != 0.80:
        raise ValueError("The selected validation threshold is not 0.80.")
    if model.training:
        raise ValueError("Loaded model is not in evaluation mode.")

    label_by_index = {}
    for label, index in label_to_index.items():
        label_by_index[int(index)] = label
    if sorted(label_by_index) != list(range(len(label_to_index))):
        raise ValueError("Checkpoint class indices are not contiguous.")

    return {
        "predictor": predictor,
        "checkpoint": checkpoint,
        "label_by_index": label_by_index,
        "official_map": official_map,
        "freeze": freeze,
        "checkpoint_sha256": checkpoint_hash,
        "vocabulary_sha256": sha256_json(vocab),
        "label_mapping_sha256": sha256_json(label_to_index),
        "threshold": threshold,
    }


def validate_testing_rows(fields, rows, label_to_index, official_map):
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in fields]
    if missing_columns:
        raise ValueError(
            "Testing CSV is missing required columns: "
            + ", ".join(missing_columns)
        )
    if not rows:
        raise ValueError("Testing CSV contains no data rows.")

    invalid_rows = []
    seen_ids = set()
    validated = []

    for row_number, row in enumerate(rows, start=2):
        row_id = row.get("id") or ""
        text = row.get("text") or ""
        raw_intent = row.get("intent") or ""
        raw_queue = row.get("queue") or ""
        issues = []

        if not row_id.strip():
            issues.append("blank id")
        elif row_id != row_id.strip():
            issues.append("id has surrounding whitespace")
        elif row_id in seen_ids:
            issues.append("duplicate id")
        else:
            seen_ids.add(row_id)

        if not text.strip():
            issues.append("blank text")
        if not raw_intent.strip():
            issues.append("blank intent")
        if not raw_queue.strip():
            issues.append("blank queue")

        intent = canonical_intent(raw_intent)
        if intent and intent not in label_to_index:
            issues.append("unknown intent")
        if intent == OUT_OF_SCOPE:
            expected_queue = OUT_OF_SCOPE
        else:
            expected_queue = official_map.get(intent)
            if expected_queue is None:
                issues.append("intent has no official queue mapping")

        if raw_queue.strip() not in ALLOWED_GOLD_QUEUES:
            issues.append("invalid queue label")
        elif expected_queue is not None and raw_queue.strip() != expected_queue:
            issues.append("queue does not match official intent mapping")

        if issues:
            invalid_rows.append(
                {
                    "row": row_number,
                    "id": row_id,
                    "issues": issues,
                }
            )
            continue

        validated.append(
            {
                "id": row_id,
                "text": text,
                "raw_intent": raw_intent,
                "intent": intent,
                "true_queue": expected_queue,
            }
        )

    if invalid_rows:
        raise ValueError(
            "Testing CSV contains invalid rows: "
            + json.dumps(invalid_rows, ensure_ascii=False)
        )
    if len(seen_ids) != len(rows):
        raise ValueError("Testing CSV does not have one unique ID per row.")
    return validated


def overlap_audit(testing_rows, text_sets):
    test_texts = [normalize_text(row["text"]) for row in testing_rows]
    normalized_counts = Counter(test_texts)
    test_unique = set(test_texts)

    datasets = [
        ("training split", ROOT_DIR / "data" / "splits" / "train.csv"),
        ("effective neural training data", ROOT_DIR / "data" / "neural" / "train.csv"),
        ("OOS training data", ROOT_DIR / "data" / "oos_train.csv"),
        ("validation split", ROOT_DIR / "data" / "splits" / "val.csv"),
        ("OOS validation data", ROOT_DIR / "data" / "oos_val.csv"),
        ("frozen test", FROZEN_TEST_PATH),
    ]

    results = []
    for name, path in datasets:
        if not path.is_file():
            results.append(
                {
                    "dataset": name,
                    "path": str(path.relative_to(ROOT_DIR)).replace("\\", "/"),
                    "status": "not present",
                    "overlapping_testing_rows": None,
                    "unique_overlapping_texts": None,
                    "testing_rows_percent": None,
                }
            )
            continue

        relative_path = str(path.relative_to(ROOT_DIR)).replace("\\", "/")
        other_texts = text_sets.get(relative_path)
        if other_texts is None:
            results.append(
                {
                    "dataset": name,
                    "path": relative_path,
                    "status": "no text column",
                    "overlapping_testing_rows": None,
                    "unique_overlapping_texts": None,
                    "testing_rows_percent": None,
                }
            )
            continue

        fields, rows = read_csv(path)
        overlapping_rows = sum(text in other_texts for text in test_texts)
        unique_overlaps = len(test_unique.intersection(other_texts))
        results.append(
            {
                "dataset": name,
                "path": relative_path,
                "status": "checked",
                "rows": len(rows),
                "overlapping_testing_rows": overlapping_rows,
                "unique_overlapping_texts": unique_overlaps,
                "testing_rows_percent": round(
                    100.0 * overlapping_rows / len(testing_rows),
                    4,
                ),
            }
        )

    all_reference_texts = set()
    for texts in text_sets.values():
        all_reference_texts.update(texts)
    return {
        "normalization": (
            "Same as model preprocessing: lowercase, replace non-alphanumeric "
            "characters with spaces, collapse whitespace, strip."
        ),
        "testing_rows": len(testing_rows),
        "unique_normalized_testing_texts": len(test_unique),
        "duplicate_text_groups": sum(
            1 for count in normalized_counts.values() if count > 1
        ),
        "duplicate_text_excess_rows": sum(
            count - 1 for count in normalized_counts.values() if count > 1
        ),
        "datasets": results,
        "any_overlap_rows": sum(text in all_reference_texts for text in test_texts),
        "any_overlap_percent": round(
            100.0
            * sum(text in all_reference_texts for text in test_texts)
            / len(testing_rows),
            4,
        ),
    }


def dataset_text_sets():
    sets = {}
    paths = [
        ROOT_DIR / "data" / "splits" / "train.csv",
        ROOT_DIR / "data" / "neural" / "train.csv",
        ROOT_DIR / "data" / "oos_train.csv",
        ROOT_DIR / "data" / "splits" / "val.csv",
        ROOT_DIR / "data" / "oos_val.csv",
        FROZEN_TEST_PATH,
    ]
    for path in paths:
        if path.is_file():
            fields, rows = read_csv(path)
            if "text" in fields:
                key = str(path.relative_to(ROOT_DIR)).replace("\\", "/")
                sets[key] = {
                    normalize_text(row.get("text") or "")
                    for row in rows
                    if normalize_text(row.get("text") or "")
                }
    return sets


def classification_summary(true_labels, predicted_labels, labels):
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=labels,
        zero_division=0,
    )
    macro = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    weighted = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=labels,
        average="weighted",
        zero_division=0,
    )
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=labels,
    )
    per_class = []
    for index, label in enumerate(labels):
        per_class.append(
            {
                "label": label,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
        )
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


def run_inference(testing_rows, model_info):
    predictor = model_info["predictor"]
    model, vocab, label_to_index, intent_to_queue, max_length, threshold = predictor
    label_by_index = model_info["label_by_index"]
    prediction_rows = []
    predicted_intents = []
    predicted_queues = []

    model.eval()
    for row in testing_rows:
        final_decision, confidence = predict_message(row["text"], predictor)

        encoded = torch.tensor(
            [encode_text(row["text"], vocab, max_length)],
            dtype=torch.long,
        )
        with torch.inference_mode():
            probabilities = torch.softmax(model(encoded), dim=1)[0]
            predicted_index = int(torch.argmax(probabilities).item())

        predicted_intent = label_by_index[predicted_index]
        if predicted_intent == OUT_OF_SCOPE:
            predicted_queue = OUT_OF_SCOPE
        else:
            predicted_queue = intent_to_queue.get(predicted_intent)
        if predicted_queue not in ALLOWED_GOLD_QUEUES:
            raise ValueError(
                "Predicted intent has no supported queue mapping: "
                + str(predicted_intent)
            )
        if final_decision not in set(BANK_QUEUES + [HUMAN]):
            raise ValueError(
                "Inference returned an unsupported final decision: "
                + str(final_decision)
            )

        predicted_intents.append(predicted_intent)
        predicted_queues.append(predicted_queue)
        prediction_rows.append(
            {
                "id": row["id"],
                "text": row["text"],
                "true_label": row["raw_intent"],
                "true_queue": row["true_queue"],
                "predicted_intent": predicted_intent,
                "predicted_queue": predicted_queue,
                "confidence": format(float(confidence), ".10f"),
                "decision": final_decision,
                "correct": str(predicted_intent == row["intent"]).lower(),
                "is_fraud": str(row["true_queue"] == "FRAUD").lower(),
                "is_out_of_scope": str(
                    row["true_queue"] == OUT_OF_SCOPE
                ).lower(),
            }
        )

    return prediction_rows, predicted_intents, predicted_queues


def route_summary(testing_rows, decisions):
    total = len(testing_rows)
    auto_rows = [
        index for index, decision in enumerate(decisions)
        if decision != HUMAN
    ]
    misroutes = [
        index for index in auto_rows
        if decisions[index] != testing_rows[index]["true_queue"]
    ]
    fraud_rows = [
        index for index, row in enumerate(testing_rows)
        if row["true_queue"] == "FRAUD"
    ]
    fraud_missed = [
        index for index in fraud_rows
        if decisions[index] not in (HUMAN, "FRAUD")
    ]
    oos_rows = [
        index for index, row in enumerate(testing_rows)
        if row["true_queue"] == OUT_OF_SCOPE
    ]
    oos_auto = [
        index for index in oos_rows
        if decisions[index] != HUMAN
    ]
    humans = total - len(auto_rows)

    misroute_cost = 40 * len(misroutes)
    human_cost = 12 * humans
    fraud_cost = 2000 * len(fraud_missed)
    total_cost = misroute_cost + human_cost + fraud_cost
    auto_share = len(auto_rows) / total if total else 0.0
    misroute_rate = len(misroutes) / len(auto_rows) if auto_rows else 0.0

    def diagnostic_limit(name, observed, denominator, numerator, divisor):
        limit_count = math.floor(
            denominator * numerator / divisor + 1e-9
        )
        if denominator == 0:
            within_reference = None
        else:
            within_reference = observed <= limit_count
        return {
            "metric": name,
            "observed_count": observed,
            "denominator": denominator,
            "observed_rate": (
                observed / denominator if denominator else None
            ),
            "reference_limit_count_at_this_denominator": limit_count,
            "reference_rate": numerator / divisor,
            "within_reference_limit": within_reference,
            "status_label": (
                "not_applicable"
                if within_reference is None
                else (
                    "within_reference_limit"
                    if within_reference
                    else "outside_reference_limit"
                )
            ),
        }

    checks = [
        diagnostic_limit(
            "Fraud routed to a wrong non-fraud queue",
            len(fraud_missed),
            len(fraud_rows),
            4,
            240,
        ),
        diagnostic_limit(
            "Out-of-scope messages automatically routed",
            len(oos_auto),
            len(oos_rows),
            30,
            300,
        ),
        {
            "metric": "Misroutes among auto-routed messages",
            "observed_count": len(misroutes),
            "denominator": len(auto_rows),
            "observed_rate": misroute_rate,
            "reference_rate": 0.03,
            "within_reference_limit": misroute_rate <= 0.03,
            "status_label": (
                "within_reference_limit"
                if misroute_rate <= 0.03
                else "outside_reference_limit"
            ),
        },
        {
            "metric": "Messages automatically routed",
            "observed_count": len(auto_rows),
            "denominator": total,
            "observed_rate": auto_share,
            "reference_rate": 0.70,
            "within_reference_limit": auto_share >= 0.70,
            "status_label": (
                "within_reference_limit"
                if auto_share >= 0.70
                else "outside_reference_limit"
            ),
        },
        {
            "metric": "Cost per 1,000 messages",
            "observed_cost_per_1000": total_cost / total * 1000 if total else 0,
            "reference_cost_per_1000": 12000,
            "within_reference_limit": (
                total_cost / total * 1000 < 12000 if total else None
            ),
            "status_label": (
                "not_applicable"
                if not total
                else (
                    "within_reference_limit"
                    if total_cost / total * 1000 < 12000
                    else "outside_reference_limit"
                )
            ),
        },
    ]

    return {
        "total_messages": total,
        "auto_routed": len(auto_rows),
        "sent_to_human": humans,
        "auto_routing_percent": 100.0 * auto_share,
        "misroutes_among_auto_routed": len(misroutes),
        "misroute_percent_among_auto_routed": 100.0 * misroute_rate,
        "fraud_messages": len(fraud_rows),
        "fraud_routed_to_wrong_non_fraud_queue": len(fraud_missed),
        "out_of_scope_messages": len(oos_rows),
        "out_of_scope_automatically_routed": len(oos_auto),
        "cost": {
            "misroute_cost": misroute_cost,
            "human_routing_cost": human_cost,
            "missed_fraud_additional_cost": fraud_cost,
            "total_estimated_cost": total_cost,
            "cost_per_1000_messages": total_cost / total * 1000 if total else 0,
            "fraud_missed_definition": (
                "Gold FRAUD messages predicted to a non-FRAUD queue; "
                "HUMAN is not counted as missed fraud."
            ),
        },
        "acceptance_comparison": {
            "label": "Diagnostic comparison only — not official frozen-test acceptance",
            "checks": checks,
        },
    }


def write_predictions(path, prediction_rows):
    fields = [
        "id",
        "text",
        "true_label",
        "true_queue",
        "predicted_intent",
        "predicted_queue",
        "confidence",
        "decision",
        "correct",
        "is_fraud",
        "is_out_of_scope",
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
            writer.writerow(
                {
                    label_name: row["label"],
                    "precision": format(row["precision"], ".10f"),
                    "recall": format(row["recall"], ".10f"),
                    "f1": format(row["f1"], ".10f"),
                    "support": row["support"],
                }
            )


def write_confusion_matrix(path, matrix, labels, count):
    figure, axis = plt.subplots(figsize=(11, 9))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted queue from top intent",
        ylabel="True queue",
        title=(
            "Testing-set queue confusion matrix "
            + "(" + str(count) + " messages)"
        ),
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    largest_value = max(max(row) for row in matrix)
    threshold = max(largest_value, 1) / 2.0
    for row_index in range(len(labels)):
        for column_index in range(len(labels)):
            value = int(matrix[row_index][column_index])
            axis.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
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


def make_report(metrics, output_paths):
    classification = metrics["classification"]
    queue_metrics = metrics["queue_classification"]
    routing = metrics["routing"]
    lines = [
        "# Mean Embedding diagnostic evaluation",
        "",
        "**Scope:** Additional labelled testing-set diagnostic only. This is not the bank's official frozen-test evaluation.",
        "",
        "## Dataset",
        "",
        "- Input: `" + metrics["dataset"]["path"] + "`.",
        "- Rows evaluated: " + str(metrics["dataset"]["rows"]) + ".",
        "- Columns: `" + "`, `".join(metrics["dataset"]["columns"]) + "`.",
        "- IDs are unique; no blank text or invalid/mismatched labels were found.",
        "- Ground truth contains 77 Banking77 intents (10 rows each) and 80 OUT_OF_SCOPE rows.",
        "- The provided queue labels were checked against `client/intent_to_queue.csv`; OUT_OF_SCOPE maps to the OUT_OF_SCOPE evaluation label.",
        "",
        "## Exact-text overlap audit",
        "",
        "Normalization follows the model's preprocessing: lowercase, replace non-alphanumeric characters with spaces, collapse whitespace, and strip. This checks exact normalized duplicates, not semantically similar messages.",
        "",
        "- Unique normalized testing messages: "
        + str(metrics["overlap_audit"]["unique_normalized_testing_texts"])
        + " / "
        + str(metrics["dataset"]["rows"])
        + ".",
        "- Duplicate text groups within testing data: "
        + str(metrics["overlap_audit"]["duplicate_text_groups"])
        + "; excess duplicate rows: "
        + str(metrics["overlap_audit"]["duplicate_text_excess_rows"])
        + ".",
        "- Testing rows overlapping any checked dataset: "
        + str(metrics["overlap_audit"]["any_overlap_rows"])
        + " / "
        + str(metrics["dataset"]["rows"])
        + " ("
        + format(metrics["overlap_audit"]["any_overlap_percent"], ".2f")
        + "%).",
        "",
        "| Compared dataset | Overlapping testing rows | Unique overlapping texts |",
        "|---|---:|---:|",
    ]
    for overlap in metrics["overlap_audit"]["datasets"]:
        if overlap["status"] == "checked":
            lines.append(
                "| "
                + overlap["dataset"]
                + " (`"
                + overlap["path"]
                + "`) | "
                + str(overlap["overlapping_testing_rows"])
                + " | "
                + str(overlap["unique_overlapping_texts"])
                + " |"
            )
        else:
            lines.append(
                "| "
                + overlap["dataset"]
                + " (`"
                + overlap["path"]
                + "`) | Not checked: "
                + overlap["status"]
                + " | Not checked |"
            )

    lines.extend(
        [
            "",
            "No dataset message contents are reproduced in this report. Exact overlap checks are not a test of semantic similarity.",
            "",
            "## Model and inference configuration",
            "",
            "- Checkpoint: `"
            + metrics["model"]["checkpoint_path"]
            + "` (SHA256 `"
            + metrics["model"]["checkpoint_sha256"]
            + "`).",
            "- Architecture: MeanEmbeddingNet; output classes: "
            + str(metrics["model"]["class_count"])
            + ".",
            "- Vocabulary: embedded in the selected checkpoint; "
            + str(metrics["model"]["vocabulary_size"])
            + " entries (canonical vocabulary SHA256 `"
            + metrics["model"]["vocabulary_sha256"]
            + "`).",
            "- Saved training settings: "
            + "`"
            + json.dumps(metrics["model"]["training_settings"], sort_keys=True)
            + "`.",
            "- Inference sequence length: "
            + str(metrics["model"]["max_length"])
            + "; unknown tokens use the saved `<UNK>` vocabulary index.",
            "- Selected validation threshold: "
            + str(metrics["model"]["selected_threshold"])
            + "; threshold source: `src/neural_config.py` and the retained Phase 3 config.",
            "- Routing policy: existing `src.predict.predict_message`; sum class probabilities by the saved official queue map, route OUT_OF_SCOPE to HUMAN, and send below-threshold predictions to HUMAN. No additional fraud rule is configured.",
            "- Device: CPU, matching the existing predictor's `map_location=\"cpu\"` behavior.",
            "- Evaluation code commit: `"
            + metrics["evaluation"]["repository_commit"]
            + "`; script SHA256 `"
            + metrics["evaluation"]["script_sha256"]
            + "`.",
            "",
            "## Classification results",
            "",
            "Intent-level metrics use the model's 78-class argmax output. The OUT_OF_SCOPE label is canonicalized to `OUT_OF_SCOPE` for metric calculation; the original input label is preserved in the prediction CSV.",
            "",
            "| Metric | Value |",
            "|---|---:|",
            "| Intent accuracy | "
            + format(classification["accuracy"], ".4f")
            + " |",
            "| Intent macro precision / recall / F1 | "
            + format(classification["macro_precision"], ".4f")
            + " / "
            + format(classification["macro_recall"], ".4f")
            + " / "
            + format(classification["macro_f1"], ".4f")
            + " |",
            "| Intent weighted precision / recall / F1 | "
            + format(classification["weighted_precision"], ".4f")
            + " / "
            + format(classification["weighted_recall"], ".4f")
            + " / "
            + format(classification["weighted_f1"], ".4f")
            + " |",
            "",
            "Queue-level classification maps the top predicted intent through the official intent-to-queue mapping; OUT_OF_SCOPE is retained as a separate gold/prediction class. It is distinct from the final thresholded routing decision.",
            "",
            "| Metric | Value |",
            "|---|---:|",
            "| Queue accuracy | "
            + format(queue_metrics["accuracy"], ".4f")
            + " |",
            "| Queue macro precision / recall / F1 | "
            + format(queue_metrics["macro_precision"], ".4f")
            + " / "
            + format(queue_metrics["macro_recall"], ".4f")
            + " / "
            + format(queue_metrics["macro_f1"], ".4f")
            + " |",
            "| Queue weighted precision / recall / F1 | "
            + format(queue_metrics["weighted_precision"], ".4f")
            + " / "
            + format(queue_metrics["weighted_recall"], ".4f")
            + " / "
            + format(queue_metrics["weighted_f1"], ".4f")
            + " |",
            "",
            "The saved confusion-matrix image is the queue-level matrix; both the 78-class intent matrix and the queue matrix are included in the JSON.",
            "",
            "## Routing and business cost",
            "",
            "| Measure | Result |",
            "|---|---:|",
            "| Total messages | " + str(routing["total_messages"]) + " |",
            "| Auto-routed | "
            + str(routing["auto_routed"])
            + " / "
            + str(routing["total_messages"])
            + " ("
            + format(routing["auto_routing_percent"], ".2f")
            + "%) |",
            "| Sent to HUMAN | " + str(routing["sent_to_human"]) + " |",
            "| Misroutes among auto-routed | "
            + str(routing["misroutes_among_auto_routed"])
            + " / "
            + str(routing["auto_routed"])
            + " ("
            + format(routing["misroute_percent_among_auto_routed"], ".2f")
            + "%) |",
            "| Fraud routed to wrong non-fraud queue | "
            + str(routing["fraud_routed_to_wrong_non_fraud_queue"])
            + " / "
            + str(routing["fraud_messages"])
            + " |",
            "| OOS automatically routed | "
            + str(routing["out_of_scope_automatically_routed"])
            + " / "
            + str(routing["out_of_scope_messages"])
            + " |",
            "| Misroute cost | Rs "
            + format(routing["cost"]["misroute_cost"], ",.2f")
            + " |",
            "| HUMAN routing cost | Rs "
            + format(routing["cost"]["human_routing_cost"], ",.2f")
            + " |",
            "| Additional missed-fraud cost | Rs "
            + format(routing["cost"]["missed_fraud_additional_cost"], ",.2f")
            + " |",
            "| Total estimated cost | Rs "
            + format(routing["cost"]["total_estimated_cost"], ",.2f")
            + " |",
            "| Cost per 1,000 messages | Rs "
            + format(routing["cost"]["cost_per_1000_messages"], ",.2f")
            + " |",
            "",
            "Fraud-missed follows `client/accept.py`: only gold FRAUD messages sent to a non-FRAUD queue are counted; HUMAN is not a missed-fraud route. OOS auto-routing counts as a misroute.",
            "",
            "## Reference limits (diagnostic only)",
            "",
            "**Diagnostic comparison only — not official frozen-test acceptance.** The denominators differ from the official frozen-test denominators; no official frozen-test PASS/FAIL is claimed.",
            "",
            "| Metric | Observed | Scaled reference | Diagnostic comparison |",
            "|---|---:|---:|---|",
        ]
    )
    for check in routing["acceptance_comparison"]["checks"]:
        if "observed_count" in check:
            observed = (
                str(check["observed_count"])
                + " / "
                + str(check["denominator"])
            )
            if check.get("observed_rate") is not None:
                observed += " (" + format(100 * check["observed_rate"], ".2f") + "%)"
            if "reference_limit_count_at_this_denominator" in check:
                reference = (
                    "at most "
                    + str(check["reference_limit_count_at_this_denominator"])
                    + " / "
                    + str(check["denominator"])
                )
            elif check["metric"] == "Misroutes among auto-routed messages":
                reference = (
                    "at most "
                    + format(100 * check["reference_rate"], ".2f")
                    + "%"
                )
            elif check["metric"] == "Messages automatically routed":
                reference = (
                    "at least "
                    + format(100 * check["reference_rate"], ".2f")
                    + "%"
                )
            else:
                reference = "rate"
            if (
                "reference_limit_count_at_this_denominator" in check
                and check.get("reference_rate") is not None
            ):
                reference += " ("
                reference += format(100 * check["reference_rate"], ".2f")
                reference += "%)"
        else:
            observed = (
                "Rs "
                + format(check["observed_cost_per_1000"], ",.2f")
                + " / 1,000"
            )
            reference = "below Rs 12,000 / 1,000"
        lines.append(
            "| "
            + check["metric"]
            + " | "
            + observed
            + " | "
            + reference
            + " | "
            + check["status_label"].replace("_", " ")
            + " |"
        )

    lines.extend(
        [
            "",
            "## Limitations and safeguards",
            "",
            "- This is an additional diagnostic dataset, not the bank's canonical frozen test.",
            "- Exact normalized-text overlap checks do not detect semantic similarity.",
            "- No training, fine-tuning, vocabulary construction, threshold selection, or model selection was performed.",
            "- The checkpoint file hash was checked before and after inference; model state tensors were checked for mutation.",
            "- No frozen-test predictions or scoring were run. The frozen-test file was read only for exact-text overlap counts.",
            "- No changes were made to datasets, checkpoints, validation results, or the client scorer.",
            "",
            "## Generated artifacts",
            "",
        ]
    )
    for path in output_paths:
        lines.append("- `" + str(path.relative_to(ROOT_DIR)).replace("\\", "/") + "`")
    return "\n".join(lines) + "\n"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the saved Mean Embedding model on a separate labelled CSV."
        )
    )
    parser.add_argument(
        "--testing-csv",
        default=str(DEFAULT_TESTING_CSV),
        help="Testing CSV path (default: data/testing_set.csv).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory (default: results/testing).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    testing_path = Path(args.testing_csv).resolve()
    output_dir = Path(args.output_dir).resolve()
    frozen_path = FROZEN_TEST_PATH.resolve()
    if testing_path == frozen_path:
        raise ValueError(
            "The official frozen-test file cannot be used as this diagnostic input."
        )

    fields, raw_rows = read_csv(testing_path)
    artifact_info = validate_model_artifacts()
    testing_rows = validate_testing_rows(
        fields,
        raw_rows,
        artifact_info["checkpoint"]["label_to_index"],
        artifact_info["official_map"],
    )
    text_sets = dataset_text_sets()
    overlap = overlap_audit(testing_rows, text_sets)

    model = artifact_info["predictor"][0]
    state_before = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }
    checkpoint_hash_before = sha256_file(MODEL_PATH)
    prediction_rows, predicted_intents, predicted_queues = run_inference(
        testing_rows,
        artifact_info,
    )
    model_state_unchanged = all(
        torch.equal(state_before[name], tensor.detach())
        for name, tensor in model.state_dict().items()
    )
    checkpoint_hash_after = sha256_file(MODEL_PATH)
    if not model_state_unchanged:
        raise RuntimeError("Model weights changed during evaluation.")
    if checkpoint_hash_before != checkpoint_hash_after:
        raise RuntimeError("Checkpoint file changed during evaluation.")
    if len(prediction_rows) != len(testing_rows):
        raise RuntimeError("Prediction count differs from valid input row count.")
    if len({row["id"] for row in prediction_rows}) != len(prediction_rows):
        raise RuntimeError("Generated prediction IDs are not unique.")

    intent_labels = [
        label
        for label, index in sorted(
            artifact_info["checkpoint"]["label_to_index"].items(),
            key=lambda item: int(item[1]),
        )
    ]
    canonical_true_intents = [row["intent"] for row in testing_rows]
    true_queues = [row["true_queue"] for row in testing_rows]
    queue_metrics = classification_summary(
        true_queues,
        predicted_queues,
        QUEUE_LABELS,
    )
    intent_metrics = classification_summary(
        canonical_true_intents,
        predicted_intents,
        intent_labels,
    )
    decisions = [row["decision"] for row in prediction_rows]
    routing = route_summary(testing_rows, decisions)

    relative_testing_path = str(testing_path)
    try:
        relative_testing_path = str(testing_path.relative_to(ROOT_DIR)).replace(
            "\\", "/"
        )
    except ValueError:
        pass

    model_metadata = artifact_info["checkpoint"]
    source_revision = artifact_info["freeze"].get("source_revision", {})
    settings = model_metadata["settings"]
    script_path = Path(__file__).resolve()
    metric_data = {
        "evaluation_type": "diagnostic testing-set evaluation; not frozen-test acceptance",
        "dataset": {
            "path": relative_testing_path,
            "sha256": sha256_file(testing_path),
            "rows": len(testing_rows),
            "columns": fields,
            "id_count": len({row["id"] for row in testing_rows}),
            "invalid_rows": 0,
            "intent_distribution": dict(
                Counter(row["intent"] for row in testing_rows)
            ),
            "queue_distribution": dict(
                Counter(row["true_queue"] for row in testing_rows)
            ),
        },
        "overlap_audit": overlap,
        "model": {
            "architecture": model_metadata["architecture"],
            "checkpoint_path": str(MODEL_PATH.relative_to(ROOT_DIR)).replace(
                "\\", "/"
            ),
            "checkpoint_sha256": artifact_info["checkpoint_sha256"],
            "canonical_checkpoint_sha256": artifact_info["freeze"]["model"][
                "canonical_checkpoint_sha256"
            ],
            "class_count": len(model_metadata["label_to_index"]),
            "vocabulary_storage": "embedded in checkpoint",
            "vocabulary_size": len(model_metadata["vocab"]),
            "vocabulary_sha256": artifact_info["vocabulary_sha256"],
            "label_mapping_sha256": artifact_info["label_mapping_sha256"],
            "official_intent_map_path": str(
                INTENT_MAP_PATH.relative_to(ROOT_DIR)
            ).replace("\\", "/"),
            "official_intent_map_sha256": sha256_file(INTENT_MAP_PATH),
            "training_settings": settings,
            "max_length": artifact_info["predictor"][4],
            "embedding_dimension": model.embedding.embedding_dim,
            "unknown_token": UNK,
            "unknown_token_index": model_metadata["vocab"][UNK],
            "selected_threshold": artifact_info["threshold"],
            "threshold_selection_artifact": str(
                PHASE3_CONFIG_PATH.relative_to(ROOT_DIR)
            ).replace("\\", "/"),
            "threshold_selection_artifact_sha256": sha256_file(
                PHASE3_CONFIG_PATH
            ),
            "fraud_rule": "No additional fraud rule; existing inference routing is unchanged.",
            "out_of_scope_policy": "OUT_OF_SCOPE routes to HUMAN.",
            "device": "cpu",
            "evaluation_mode": not model.training,
        },
        "classification": intent_metrics,
        "queue_classification": queue_metrics,
        "routing": routing,
        "evaluation": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "repository_commit": git_value("rev-parse", "HEAD"),
            "freeze_source_commit": source_revision.get("commit"),
            "script_path": str(script_path.relative_to(ROOT_DIR)).replace(
                "\\", "/"
            ),
            "script_sha256": sha256_file(script_path),
            "training_triggered": False,
            "frozen_test_predictions_or_scoring_run": False,
            "checkpoint_hash_before": checkpoint_hash_before,
            "checkpoint_hash_after": checkpoint_hash_after,
            "model_weights_unchanged": model_state_unchanged,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "neural_testing_predictions.csv"
    metrics_path = output_dir / "neural_testing_metrics.json"
    report_path = output_dir / "neural_testing_report.md"
    confusion_path = output_dir / "neural_testing_confusion_matrix.png"
    per_intent_path = output_dir / "neural_testing_per_intent.csv"
    per_queue_path = output_dir / "neural_testing_per_queue.csv"
    output_paths = [
        prediction_path,
        metrics_path,
        report_path,
        confusion_path,
        per_intent_path,
        per_queue_path,
    ]

    write_predictions(prediction_path, prediction_rows)
    write_per_class(
        per_intent_path,
        intent_metrics["per_class"],
        "intent",
    )
    write_per_class(
        per_queue_path,
        queue_metrics["per_class"],
        "queue",
    )
    write_confusion_matrix(
        confusion_path,
        queue_metrics["confusion_matrix"],
        queue_metrics["confusion_matrix_labels"],
        len(testing_rows),
    )
    metrics_path.write_text(
        json.dumps(metric_data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report_path.write_text(
        make_report(metric_data, output_paths),
        encoding="utf-8",
    )

    for path in output_paths:
        print("Saved " + str(path))
    print(
        "Evaluated "
        + str(len(testing_rows))
        + " messages; intent accuracy="
        + format(intent_metrics["accuracy"], ".4f")
        + ", intent macro F1="
        + format(intent_metrics["macro_f1"], ".4f")
        + ", queue macro F1="
        + format(queue_metrics["macro_f1"], ".4f")
        + ", cost per 1,000=Rs "
        + format(routing["cost"]["cost_per_1000_messages"], ".2f")
        + "."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print("STOP: " + str(error), file=sys.stderr)
        raise SystemExit(1)
