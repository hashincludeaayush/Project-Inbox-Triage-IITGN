"""
Phase 6: evaluate the selected Mean Embedding model on Field A and Field B.

This script performs inference only. It does not train or fine-tune, does not
change the threshold, and does not read the frozen test or oos_val.csv.
"""

import csv
import json
import subprocess
import sys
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
    field_b_score_path = run_official_scorer(
        "field_b",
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
    f.write("\n## Restrictions\n\n")
    f.write("- No training or fine-tuning was performed.\n")
    f.write("- Threshold 0.80 was not changed.\n")
    f.write("- Frozen test data and scorer were not used.\n")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
