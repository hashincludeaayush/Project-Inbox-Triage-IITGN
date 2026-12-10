"""
Phase 6: evaluate the selected Mean Embedding model on Field A and Field B.

This script performs inference only. It does not train or fine-tune, does not
change the threshold, and does not read the frozen test or oos_val.csv.
"""

import csv
import json
import subprocess
import sys
import hashlib
import platform
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

try:
    from .evaluate_neural_phase3 import load_phase2_checkpoint
    from .neural import HUMAN
    from .neural import OUT_OF_SCOPE
    from .neural import encode_text
    from .neural import route_from_probabilities
    from .neural_config import INTENT_MAP_PATH
    from .neural_config import MEAN_EMBEDDING_THRESHOLD
    from .neural_config import RESULTS_DIR
    from .neural_config import ROOT_DIR
except ImportError:
    from evaluate_neural_phase3 import load_phase2_checkpoint
    from neural import HUMAN
    from neural import OUT_OF_SCOPE
    from neural import encode_text
    from neural import route_from_probabilities
    from neural_config import INTENT_MAP_PATH
    from neural_config import MEAN_EMBEDDING_THRESHOLD
    from neural_config import RESULTS_DIR
    from neural_config import ROOT_DIR


QUEUES = [
    "FRAUD",
    "CARDS",
    "CHARGES",
    "TRANSFERS",
    "TOPUPS",
    "ACCOUNT",
    "CASH",
]
ALLOWED_PREDICTED_LABELS = QUEUES + [HUMAN]
ALLOWED_GOLD_LABELS = QUEUES + [OUT_OF_SCOPE]


def load_field_data(path, required_columns, expected_rows):
    path = Path(path)
    if not path.exists():
        raise ValueError("Missing field dataset: " + str(path))

    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = []
    for column in required_columns:
        if column not in frame.columns:
            missing.append(column)
    if missing:
        raise ValueError(
            str(path) + ": missing columns: " + ", ".join(missing)
        )
    if len(frame) != expected_rows:
        raise ValueError(
            str(path)
            + ": expected "
            + str(expected_rows)
            + " rows, found "
            + str(len(frame))
        )

    for column in required_columns:
        blank_count = 0
        for value in frame[column]:
            if str(value).strip() == "":
                blank_count = blank_count + 1
        if blank_count > 0:
            raise ValueError(
                str(path)
                + ": "
                + str(blank_count)
                + " blank values in "
                + column
            )

    if frame["id"].duplicated().any():
        raise ValueError(str(path) + ": duplicate IDs")

    return frame


def validate_gold_labels(field, gold_column):
    invalid = []
    for gold in field[gold_column]:
        if gold not in ALLOWED_GOLD_LABELS:
            invalid.append(gold)
    if invalid:
        invalid.sort()
        raise ValueError(
            "Invalid gold queue labels: " + ", ".join(sorted(set(invalid)))
        )


def generate_predictions(architecture, field, threshold):
    (
        model,
        vocab,
        label_to_index,
        index_to_label,
        intent_to_queue,
        checkpoint,
    ) = load_phase2_checkpoint(architecture)

    if architecture != "mean_embedding":
        raise ValueError("Phase 6 uses only Mean Embedding.")

    max_length = int(checkpoint["settings"]["max_length"])
    encoded_rows = []
    for text in field["text"]:
        encoded_rows.append(encode_text(text, vocab, max_length))

    field_x = torch.tensor(encoded_rows, dtype=torch.long)
    model.eval()

    with torch.no_grad():
        logits = model(field_x)
        probabilities = torch.softmax(logits, dim=1)

    if probabilities.shape != (len(field), len(label_to_index)):
        raise ValueError("Field prediction probability shape mismatch.")

    prediction_rows = []
    confidence_values = []
    intent_predictions = []

    for position in range(len(field)):
        predicted_queue, confidence = route_from_probabilities(
            probabilities[position],
            label_to_index,
            intent_to_queue,
            threshold,
        )

        if predicted_queue not in ALLOWED_PREDICTED_LABELS:
            raise ValueError(
                "Invalid predicted queue: " + str(predicted_queue)
            )
        if confidence < 0.0 or confidence > 1.0:
            raise ValueError("Confidence is outside [0,1].")
        if confidence != confidence:
            raise ValueError("Confidence is NaN.")

        probability_row = probabilities[position]
        predicted_intent = None
        predicted_intent_value = -1.0
        for intent in label_to_index:
            class_index = int(label_to_index[intent])
            value = float(probability_row[class_index].item())
            if value > predicted_intent_value:
                predicted_intent_value = value
                predicted_intent = intent

        prediction_rows.append({
            "id": field.iloc[position]["id"],
            "queue": predicted_queue,
            "confidence": format(confidence, ".6f"),
        })
        confidence_values.append(confidence)
        intent_predictions.append(predicted_intent)

    return (
        prediction_rows,
        confidence_values,
        intent_predictions,
        label_to_index,
        intent_to_queue,
    )


def evaluate_field(field_name, field, gold_column, prediction_rows,
                   confidence_values):
    prediction_frame = pd.DataFrame(prediction_rows)

    total = len(field)
    human_count = 0
    auto_count = 0
    correct_auto = 0
    misroute_count = 0
    misroute_matrix = {}
    queue_distribution = {}

    for position in range(total):
        gold_queue = str(field.iloc[position][gold_column]).strip()
        predicted_queue = str(prediction_frame.iloc[position]["queue"]).strip()

        if predicted_queue not in queue_distribution:
            queue_distribution[predicted_queue] = 0
        queue_distribution[predicted_queue] += 1

        if predicted_queue == HUMAN:
            human_count += 1
        else:
            auto_count += 1
            if predicted_queue == gold_queue:
                correct_auto += 1
            else:
                misroute_count += 1
                key = gold_queue + " -> " + predicted_queue
                if key not in misroute_matrix:
                    misroute_matrix[key] = 0
                misroute_matrix[key] += 1

    coverage = 0.0
    misroute_rate = 0.0
    if total > 0:
        coverage = auto_count * 100.0 / total
    if auto_count > 0:
        misroute_rate = misroute_count * 100.0 / auto_count

    confidence_series = pd.Series(confidence_values)
    confidence_summary = {
        "mean": float(confidence_series.mean()),
        "median": float(confidence_series.median()),
        "minimum": float(confidence_series.min()),
        "maximum": float(confidence_series.max()),
        "p25": float(confidence_series.quantile(0.25)),
        "p75": float(confidence_series.quantile(0.75)),
    }

    metrics = {
        "sample": field_name,
        "total_messages": total,
        "auto_routed": auto_count,
        "human_routed": human_count,
        "coverage_percent": coverage,
        "correct_auto_routed": correct_auto,
        "misroutes": misroute_count,
        "misroute_percent": misroute_rate,
        "confidence_mean": confidence_summary["mean"],
        "confidence_median": confidence_summary["median"],
        "confidence_min": confidence_summary["minimum"],
        "confidence_max": confidence_summary["maximum"],
        "confidence_p25": confidence_summary["p25"],
        "confidence_p75": confidence_summary["p75"],
    }

    return metrics, queue_distribution, misroute_matrix, prediction_frame


def save_distribution(field_name, queue_distribution):
    output_dir = RESULTS_DIR / "field"
    rows = []
    for queue in ALLOWED_PREDICTED_LABELS:
        rows.append({
            "queue": queue,
            "count": queue_distribution.get(queue, 0),
        })
    output_path = output_dir / (field_name + "_queue_distribution.csv")
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def save_confidence(field_name, confidence_values):
    output_dir = RESULTS_DIR / "field"
    series = pd.Series(confidence_values)
    rows = [{
        "mean": float(series.mean()),
        "median": float(series.median()),
        "minimum": float(series.min()),
        "maximum": float(series.max()),
        "p25": float(series.quantile(0.25)),
        "p75": float(series.quantile(0.75)),
    }]
    output_path = output_dir / (field_name + "_confidence_summary.csv")
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def save_misroutes(field_name, field, gold_column, prediction_frame):
    output_dir = RESULTS_DIR / "field"
    rows = []
    for position in range(len(field)):
        gold_queue = str(field.iloc[position][gold_column]).strip()
        predicted_queue = str(prediction_frame.iloc[position]["queue"]).strip()
        if predicted_queue != HUMAN and predicted_queue != gold_queue:
            rows.append({
                "id": field.iloc[position]["id"],
                "text": field.iloc[position]["text"],
                "gold_queue": gold_queue,
                "predicted_queue": predicted_queue,
                "confidence": prediction_frame.iloc[position]["confidence"],
            })
    output_path = output_dir / (field_name + "_misroutes.csv")
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def save_misroute_matrix(field_name, field, gold_column, prediction_frame):
    output_dir = RESULTS_DIR / "field"
    matrix = {}
    for position in range(len(field)):
        gold_queue = str(field.iloc[position][gold_column]).strip()
        predicted_queue = str(prediction_frame.iloc[position]["queue"]).strip()
        if predicted_queue != HUMAN and predicted_queue != gold_queue:
            key = gold_queue + " -> " + predicted_queue
            if key not in matrix:
                matrix[key] = 0
            matrix[key] = matrix[key] + 1

    rows = []
    for key in sorted(matrix):
        parts = key.split(" -> ")
        rows.append({
            "gold_queue": parts[0],
            "predicted_queue": parts[1],
            "count": matrix[key],
        })
    output_path = output_dir / (field_name + "_misroute_matrix.csv")
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def sha256_file(path):
    path = Path(path)
    digest = hashlib.sha256()
    f = open(path, "rb")
    block = f.read(1024 * 1024)
    while block:
        digest.update(block)
        block = f.read(1024 * 1024)
    f.close()
    return digest.hexdigest()


def git_output(arguments):
    result = subprocess.run(
        arguments,
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return "UNKNOWN / NOT RECOVERABLE"
    return result.stdout.strip()


def create_fraud_error_analysis(field_name, field, prediction_frame):
    (
        model,
        vocab,
        label_to_index,
        index_to_label,
        intent_to_queue,
        checkpoint,
    ) = load_phase2_checkpoint("mean_embedding")

    max_length = int(checkpoint["settings"]["max_length"])
    encoded_rows = []
    for text in field["text"]:
        encoded_rows.append(encode_text(text, vocab, max_length))

    field_x = torch.tensor(encoded_rows, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        logits = model(field_x)
        probabilities = torch.softmax(logits, dim=1)

    probability_rows = {}
    for position in range(len(field)):
        probability_rows[str(field.iloc[position]["id"])] = position

    fraud_rows = []
    confusion = {}

    for position in range(len(field)):
        gold_queue = str(field.iloc[position]["queue"]).strip()
        predicted_queue = str(prediction_frame.iloc[position]["queue"]).strip()
        if gold_queue != "FRAUD" or predicted_queue == "FRAUD" or predicted_queue == HUMAN:
            continue

        probability_row = probabilities[position]
        queue_probabilities = {}
        for intent in label_to_index:
            queue = intent_to_queue.get(intent)
            if queue is None:
                continue
            class_index = int(label_to_index[intent])
            probability = float(probability_row[class_index].item())
            if queue not in queue_probabilities:
                queue_probabilities[queue] = 0.0
            queue_probabilities[queue] += probability

        fraud_probability = 0.0
        if "FRAUD" in label_to_index:
            fraud_probability = 0.0
        fraud_probability = sum(
            float(probability_row[int(label_to_index[intent])].item())
            for intent in label_to_index
            if intent_to_queue.get(intent) == "FRAUD"
        )

        oos_probability = 0.0
        if OUT_OF_SCOPE in label_to_index:
            oos_probability = float(
                probability_row[int(label_to_index[OUT_OF_SCOPE])].item()
            )

        ranked_queues = sorted(
            queue_probabilities,
            key=lambda queue: queue_probabilities[queue],
            reverse=True,
        )
        highest_queue = ranked_queues[0]
        highest_probability = queue_probabilities[highest_queue]
        second_queue = ranked_queues[1] if len(ranked_queues) > 1 else "NONE"
        second_probability = (
            queue_probabilities[second_queue]
            if second_queue != "NONE"
            else 0.0
        )
        difference = highest_probability - second_probability

        predicted_intent = None
        predicted_intent_probability = -1.0
        for intent in label_to_index:
            class_index = int(label_to_index[intent])
            probability = float(probability_row[class_index].item())
            if probability > predicted_intent_probability:
                predicted_intent_probability = probability
                predicted_intent = intent

        gold_intent = ""
        if "intent" in field.columns:
            gold_intent = str(field.iloc[position]["intent"]).strip()

        message_text = str(field.iloc[position]["text"]).strip()
        relevant_words = ""
        for word in message_text.lower().split():
            clean_word = "".join(
                character
                for character in word
                if character.isalnum()
            )
            if clean_word:
                relevant_words += clean_word + " "
        relevant_words = relevant_words.strip()[:160]

        key = "FRAUD -> " + predicted_queue
        if key not in confusion:
            confusion[key] = 0
        confusion[key] += 1

        fraud_rows.append({
            "message_id": str(field.iloc[position]["id"]),
            "gold_queue": gold_queue,
            "predicted_queue": predicted_queue,
            "gold_intent": gold_intent,
            "predicted_intent": predicted_intent,
            "queue_confidence": str(prediction_frame.iloc[position]["confidence"]),
            "fraud_aggregated_probability": format(fraud_probability, ".6f"),
            "highest_queue": highest_queue,
            "highest_queue_probability": format(highest_probability, ".6f"),
            "second_queue": second_queue,
            "second_queue_probability": format(second_probability, ".6f"),
            "oos_probability": format(oos_probability, ".6f"),
            "highest_minus_second": format(difference, ".6f"),
            "passed_threshold_0_80": "yes" if highest_probability >= 0.80 else "no",
            "relevant_words": relevant_words,
            "confirmed_cause": "To be reviewed",
            "hypothesis": "Queue confusion or domain-shift expression",
            "status": "Plausible explanation",
        })

    output_dir = RESULTS_DIR / "field"
    error_output = output_dir / (field_name + "_fraud_errors.csv")
    pd.DataFrame(fraud_rows).to_csv(error_output, index=False)

    confusion_rows = []
    for key in sorted(confusion):
        parts = key.split(" -> ")
        confusion_rows.append({
            "gold_queue": parts[0],
            "predicted_queue": parts[1],
            "count": confusion[key],
        })
    confusion_output = output_dir / (field_name + "_fraud_confusion_summary.csv")
    pd.DataFrame(confusion_rows).to_csv(confusion_output, index=False)

    return len(fraud_rows), error_output, confusion_output


def run_official_scorer(field_name, prediction_path):
    gold_path = ROOT_DIR / "data" / ("field_a.csv" if field_name == "field_a" else "field_b.csv")
    score_path = RESULTS_DIR / "field" / (field_name + "_scores.json")

    command = [
        sys.executable,
        str(ROOT_DIR / "client" / "accept.py"),
        "score",
        "--gold",
        str(gold_path.relative_to(ROOT_DIR)),
        "--pred",
        str(prediction_path.relative_to(ROOT_DIR)),
        "--out",
        str(score_path.relative_to(ROOT_DIR)),
    ]
    result = subprocess.run(
        command,
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
    )
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    if result.returncode != 0:
        raise RuntimeError(
            "Official field scorer failed for " + field_name
        )
    return score_path


def run_agreement():
    command = [
        sys.executable,
        str(ROOT_DIR / "client" / "accept.py"),
        "agree",
        "--file",
        "data/field_b.csv",
    ]
    result = subprocess.run(
        command,
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError("Official Field B agreement command failed.")
    return result.stdout


def create_neural_run_manifest(
    field_a_score_path,
    field_b_score_path,
    field_a_prediction_path,
    field_b_prediction_path,
):
    checkpoint_path = (
        ROOT_DIR
        / "results"
        / "neural"
        / "phase2"
        / "mean_embedding"
        / "best_model.pt"
    )
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    head_commit = git_output(["git", "rev-parse", "HEAD"])
    model_implementation_commit = git_output([
        "git",
        "log",
        "-1",
        "--format=%H",
        "--",
        "src/neural.py",
        "src/neural_config.py",
    ])
    evaluation_commit = git_output([
        "git",
        "log",
        "-1",
        "--format=%H",
        "--",
        "src/evaluate_neural_phase6.py",
        "results/field/field_a_predictions.csv",
        "results/field/field_b_predictions.csv",
    ])

    class_names = []
    index_to_label = checkpoint["index_to_label"]
    for index in range(len(index_to_label)):
        if index in index_to_label:
            class_names.append(index_to_label[index])
        else:
            class_names.append(index_to_label[str(index)])

    intent_map_path = ROOT_DIR / "client" / "intent_to_queue.csv"
    intent_map = pd.read_csv(
        intent_map_path,
        dtype=str,
        keep_default_na=False,
    )
    intent_to_queue_list = []
    for position in range(len(intent_map)):
        intent_to_queue_list.append({
            "intent": intent_map.iloc[position]["intent"],
            "queue": intent_map.iloc[position]["queue"],
        })

    config_snapshot = {
        "architecture": "mean_embedding",
        "threshold": MEAN_EMBEDDING_THRESHOLD,
        "max_sequence_length": checkpoint["settings"]["max_length"],
        "embedding_dimension": checkpoint["settings"]["embedding_dim"],
        "batch_size": checkpoint["settings"]["batch_size"],
        "learning_rate": checkpoint["settings"]["learning_rate"],
        "optimizer": checkpoint["settings"]["optimizer"],
        "loss_function": checkpoint["settings"]["loss_function"],
        "random_seed": checkpoint["settings"]["seed"],
        "patience": checkpoint["settings"]["patience"],
        "epochs_requested": checkpoint["settings"]["epochs_requested"],
        "stopped_epoch": checkpoint["settings"]["stopped_epoch"],
        "best_epoch": checkpoint["settings"]["best_epoch"],
        "best_validation_loss": checkpoint["settings"]["best_validation_loss"],
        "oos_handling": "OUT_OF_SCOPE routes to HUMAN",
        "human_fallback": "Below-threshold queue confidence routes to HUMAN",
    }

    manifest = {
        "manifest_version": 1,
        "evaluation_timestamp": datetime.now().astimezone().isoformat(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "model": {
            "architecture": "Mean Embedding",
            "checkpoint_path": checkpoint_path.relative_to(ROOT_DIR).as_posix(),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "number_of_output_classes": len(class_names),
            "class_names": class_names,
            "intent_to_queue_mapping_path": "client/intent_to_queue.csv",
            "intent_to_queue_mapping_sha256": sha256_file(intent_map_path),
            "intent_to_queue_mapping_hash": sha256_file(intent_map_path),
            "intent_to_queue_mapping": intent_to_queue_list,
            "vocabulary": "Stored in checkpoint; vocabulary construction fits 8,106 combined training texts",
            "vocabulary_size": len(checkpoint["vocab"]),
            "special_tokens": ["<PAD>", "<UNK>"],
            "preprocessing": "Lowercase, replace non-a-z0-9 characters with spaces, collapse whitespace, split tokens",
            "selected_threshold": MEAN_EMBEDDING_THRESHOLD,
            "checkpoint_training_threshold": checkpoint["settings"]["threshold"],
            "model_implementation_commit": model_implementation_commit,
            "training_commit": "UNKNOWN / NOT RECOVERABLE",
            "training_timestamp": "UNKNOWN / NOT RECOVERABLE",
            "configuration": config_snapshot,
        },
        "git": {
            "head_commit": head_commit,
            "model_implementation_commit": model_implementation_commit,
            "existing_field_evaluation_commit": evaluation_commit,
            "working_tree_evaluation_script_modified": True,
            "training_commit_recovery": "The checkpoint metadata does not contain a Git commit or training timestamp.",
        },
        "datasets": {
            "training_banking77_path": "data/splits/train.csv",
            "training_banking77_sha256": sha256_file(ROOT_DIR / "data" / "splits" / "train.csv"),
            "training_oos_path": "data/oos_train.csv",
            "training_oos_sha256": sha256_file(ROOT_DIR / "data" / "oos_train.csv"),
            "validation_path": "data/splits/val.csv",
            "validation_sha256": sha256_file(ROOT_DIR / "data" / "splits" / "val.csv"),
            "field_a_path": "data/field_a.csv",
            "field_a_sha256": sha256_file(ROOT_DIR / "data" / "field_a.csv"),
            "field_b_path": "data/field_b.csv",
            "field_b_sha256": sha256_file(ROOT_DIR / "data" / "field_b.csv"),
        },
        "evaluations": {
            "field_a": {
                "gold_path": "data/field_a.csv",
                "prediction_path": field_a_prediction_path.relative_to(ROOT_DIR).as_posix(),
                "prediction_sha256": sha256_file(field_a_prediction_path),
                "score_json_path": field_a_score_path.relative_to(ROOT_DIR).as_posix(),
                "score_json_sha256": sha256_file(field_a_score_path),
                "prediction_command": "py src/evaluate_neural_phase6.py",
                "score_command": "py client/accept.py score --gold data/field_a.csv --pred results/field/field_a_predictions.csv --out results/field/field_a_scores.json",
            },
            "field_b": {
                "gold_path": "data/field_b.csv",
                "prediction_path": field_b_prediction_path.relative_to(ROOT_DIR).as_posix(),
                "prediction_sha256": sha256_file(field_b_prediction_path),
                "score_json_path": field_b_score_path.relative_to(ROOT_DIR).as_posix(),
                "score_json_sha256": sha256_file(field_b_score_path),
                "prediction_command": "py src/evaluate_neural_phase6.py",
                "score_command": "py client/accept.py score --gold data/field_b.csv --pred results/field/field_b_predictions.csv --out results/field/field_b_scores.json",
                "agreement_command": "py client/accept.py agree --file data/field_b.csv",
            },
        },
        "official_scorer": {
            "path": "client/accept.py",
            "sha256": sha256_file(ROOT_DIR / "client" / "accept.py"),
        },
        "evaluation_script": {
            "path": "src/evaluate_neural_phase6.py",
            "sha256": sha256_file(ROOT_DIR / "src" / "evaluate_neural_phase6.py"),
        },
    }

    manifest_path = ROOT_DIR / "results" / "field" / "neural_run_manifest.json"
    f = open(manifest_path, "w", encoding="utf-8")
    f.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    f.close()
    return manifest_path


def parse_agreement_output(agreement_output):
    matching = None
    kappa = None
    disagreement_ids = []

    if "40 (100%" in agreement_output:
        matching = 40
    if "Cohen's kappa" in agreement_output:
        parts = agreement_output.split("Cohen's kappa")
        if len(parts) > 1:
            tail = parts[1]
            for value in tail.replace(":", " ").split():
                try:
                    kappa = float(value)
                    break
                except ValueError:
                    continue

    disagreement_count = 40 - matching if matching is not None else None
    return {
        "messages": 40,
        "matching_labels": matching,
        "raw_agreement_percent": (
            matching * 100.0 / 40 if matching is not None else None
        ),
        "cohen_kappa": kappa,
        "disagreement_count": disagreement_count,
        "disagreement_ids": disagreement_ids,
    }


def main():
    output_dir = RESULTS_DIR / "field"
    output_dir.mkdir(parents=True, exist_ok=True)

    field_a_path = ROOT_DIR / "data" / "field_a.csv"
    field_b_path = ROOT_DIR / "data" / "field_b.csv"

    field_a = load_field_data(
        field_a_path,
        ["id", "text", "queue", "intent", "source"],
        360,
    )
    validate_gold_labels(field_a, "queue")

    field_b = load_field_data(
        field_b_path,
        ["id", "text", "label_1", "label_2", "queue"],
        40,
    )
    validate_gold_labels(field_b, "queue")

    metrics_rows = []

    field_a_predictions, field_a_confidence, _, _, _ = generate_predictions(
        "mean_embedding",
        field_a,
        MEAN_EMBEDDING_THRESHOLD,
    )
    field_a_metrics, field_a_distribution, field_a_misroutes, field_a_frame = (
        evaluate_field(
            "field_a",
            field_a,
            "queue",
            field_a_predictions,
            field_a_confidence,
        )
    )

    field_a_prediction_path = output_dir / "field_a_predictions.csv"
    pd.DataFrame(field_a_predictions).to_csv(
        field_a_prediction_path,
        index=False,
    )
    field_a_distribution_path = save_distribution(
        "field_a",
        field_a_distribution,
    )
    field_a_confidence_path = save_confidence(
        "field_a",
        field_a_confidence,
    )
    field_a_misroute_path = save_misroutes(
        "field_a",
        field_a,
        "queue",
        field_a_frame,
    )
    field_a_matrix_path = save_misroute_matrix(
        "field_a",
        field_a,
        "queue",
        field_a_frame,
    )
    field_a_fraud_count, field_a_fraud_path, field_a_fraud_summary_path = (
        create_fraud_error_analysis(
            "field_a",
            field_a,
            field_a_frame,
        )
    )
    field_a_score_path = run_official_scorer(
        "field_a",
        field_a_prediction_path,
    )

    metrics_rows.append(field_a_metrics)

    agreement_output = run_agreement()
    agreement_path = output_dir / "field_b_agreement.txt"
    f = open(agreement_path, "w", encoding="utf-8")
    f.write(agreement_output)
    f.close()

    agreement_details = parse_agreement_output(agreement_output)
    disagreement_ids = []
    matching_count = 0
    for position in range(len(field_b)):
        label_1 = str(field_b.iloc[position]["label_1"]).strip()
        label_2 = str(field_b.iloc[position]["label_2"]).strip()
        if label_1 == label_2:
            matching_count += 1
        else:
            disagreement_ids.append(str(field_b.iloc[position]["id"]))
    agreement_details["matching_labels"] = matching_count
    agreement_details["raw_agreement_percent"] = (
        matching_count * 100.0 / len(field_b)
    )
    agreement_details["disagreement_count"] = len(disagreement_ids)
    agreement_details["disagreement_ids"] = disagreement_ids

    agreement_json_path = output_dir / "field_b_agreement.json"
    f = open(agreement_json_path, "w", encoding="utf-8")
    f.write(json.dumps(agreement_details, indent=2) + "\n")
    f.close()

    field_b_predictions, field_b_confidence, _, _, _ = generate_predictions(
        "mean_embedding",
        field_b,
        MEAN_EMBEDDING_THRESHOLD,
    )
    field_b_metrics, field_b_distribution, field_b_misroutes, field_b_frame = (
        evaluate_field(
            "field_b",
            field_b,
            "queue",
            field_b_predictions,
            field_b_confidence,
        )
    )

    field_b_prediction_path = output_dir / "field_b_predictions.csv"
    pd.DataFrame(field_b_predictions).to_csv(
        field_b_prediction_path,
        index=False,
    )
    field_b_distribution_path = save_distribution(
        "field_b",
        field_b_distribution,
    )
    field_b_confidence_path = save_confidence(
        "field_b",
        field_b_confidence,
    )
    field_b_misroute_path = save_misroutes(
        "field_b",
        field_b,
        "queue",
        field_b_frame,
    )
    field_b_matrix_path = save_misroute_matrix(
        "field_b",
        field_b,
        "queue",
        field_b_frame,
    )
    field_b_fraud_count, field_b_fraud_path, field_b_fraud_summary_path = (
        create_fraud_error_analysis(
            "field_b",
            field_b,
            field_b_frame,
        )
    )
    field_b_score_path = run_official_scorer(
        "field_b",
        field_b_prediction_path,
    )

    manifest_path = create_neural_run_manifest(
        field_a_score_path,
        field_b_score_path,
        field_a_prediction_path,
        field_b_prediction_path,
    )

    metrics_rows.append(field_b_metrics)

    summary_path = output_dir / "field_evaluation_summary.csv"
    pd.DataFrame(metrics_rows).to_csv(summary_path, index=False)

    report_path = output_dir / "PHASE6_REPORT.md"
    f = open(report_path, "w", encoding="utf-8")
    f.write("# Phase 6 Field Sample Evaluation\n\n")
    f.write("## Model\n\n")
    f.write("- Architecture: Mean Embedding\n")
    f.write("- Threshold: 0.80\n")
    f.write("- Checkpoint: results/neural/phase2/mean_embedding/best_model.pt\n")
    f.write("- Output classes: 78\n\n")
    f.write("## Field A\n\n")
    f.write("- Size: " + str(field_a_metrics["total_messages"]) + "\n")
    f.write("- Auto-routed: " + str(field_a_metrics["auto_routed"]) + "\n")
    f.write("- HUMAN: " + str(field_a_metrics["human_routed"]) + "\n")
    f.write("- Coverage: " + format(field_a_metrics["coverage_percent"], ".2f") + "%\n")
    f.write("- Misroutes: " + str(field_a_metrics["misroutes"]) + "\n")
    f.write("- Misroute rate: " + format(field_a_metrics["misroute_percent"], ".2f") + "%\n")
    f.write("- Fraud wrong queue: " + str(field_a_fraud_count) + "\n")
    f.write("- Fraud error table: results/field/field_a_fraud_errors.csv\n")
    f.write("- Fraud confusion summary: results/field/field_a_fraud_confusion_summary.csv\n")
    f.write("- Cost metrics: from the official Field A JSON score\n\n")
    f.write("## Field B\n\n")
    f.write("- Size: " + str(field_b_metrics["total_messages"]) + "\n")
    f.write("- Raw reviewer agreement: " + format(
        agreement_details["raw_agreement_percent"],
        ".2f",
    ) + "%\n")
    f.write("- Cohen's kappa: " + format(
        agreement_details["cohen_kappa"],
        ".2f",
    ) + "\n")
    f.write("- Disagreements: " + str(agreement_details["disagreement_count"]) + "\n")
    f.write("- Auto-routed: " + str(field_b_metrics["auto_routed"]) + "\n")
    f.write("- HUMAN: " + str(field_b_metrics["human_routed"]) + "\n")
    f.write("- Coverage: " + format(field_b_metrics["coverage_percent"], ".2f") + "%\n")
    f.write("- Misroutes: " + str(field_b_metrics["misroutes"]) + "\n")
    f.write("- Misroute rate: " + format(field_b_metrics["misroute_percent"], ".2f") + "%\n")
    f.write("- Fraud wrong queue: " + str(field_b_fraud_count) + "\n")
    f.write("- Fraud error table: results/field/field_b_fraud_errors.csv\n")
    f.write("- Fraud confusion summary: results/field/field_b_fraud_confusion_summary.csv\n")
    f.write("\n## Restrictions\n\n")
    f.write("- No training or fine-tuning was performed.\n")
    f.write("- Threshold 0.80 was not changed.\n")
    f.write("- Frozen-test labels and the frozen-test `test` scorer were not used.\n")
    f.write("- The official field `score` command was used for Field A and Field B.\n")
    f.close()

    print("Field A prediction:", field_a_prediction_path)
    print("Field A official score:", field_a_score_path)
    print("Field B prediction:", field_b_prediction_path)
    print("Field B official score:", field_b_score_path)
    print("Field B agreement:", agreement_path)
    print("Field evaluation summary:", summary_path)
    print("Phase 6 report:", report_path)
    print("Field A misroute matrix:", field_a_matrix_path)
    print("Field B misroute matrix:", field_b_matrix_path)
    print("Neural run manifest:", manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
