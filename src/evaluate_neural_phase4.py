"""
Phase 4: compare the existing Mean Embedding and BiLSTM checkpoints.

This script uses only data/splits/val.csv. It does not train or fine-tune models,
does not read frozen test data, and does not use oos_val.csv.
"""

import argparse
import csv
import json
from datetime import date
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import precision_recall_fscore_support
import torch

try:
    from .evaluate_neural_phase3 import generate_validation_probabilities
    from .neural import HUMAN
    from .neural import OUT_OF_SCOPE
    from .neural import route_from_probabilities
    from .neural_config import BILSTM_THRESHOLD
    from .neural_config import MEAN_EMBEDDING_THRESHOLD
    from .neural_config import RESULTS_DIR
    from .neural_config import ROOT_DIR
    from .neural_config import VAL_SPLIT_PATH
except ImportError:
    from evaluate_neural_phase3 import generate_validation_probabilities
    from neural import HUMAN
    from neural import OUT_OF_SCOPE
    from neural import route_from_probabilities
    from neural_config import BILSTM_THRESHOLD
    from neural_config import MEAN_EMBEDDING_THRESHOLD
    from neural_config import RESULTS_DIR
    from neural_config import ROOT_DIR
    from neural_config import VAL_SPLIT_PATH


def load_phase3_config(architecture):
    config_path = (
        RESULTS_DIR
        / "neural"
        / "phase3"
        / architecture
        / "phase3_config.json"
    )
    f = open(config_path, "r", encoding="utf-8")
    config = json.load(f)
    f.close()
    return config


def get_diagnostic_intent(
    probabilities,
    label_to_index,
    intent_to_queue,
    threshold,
):
    predicted_queue, confidence = route_from_probabilities(
        probabilities,
        label_to_index,
        intent_to_queue,
        threshold,
    )

    if predicted_queue == HUMAN:
        return HUMAN, predicted_queue, confidence

    best_intent = None
    best_probability = -1.0
    for intent in label_to_index:
        queue = intent_to_queue.get(intent)
        if queue != predicted_queue:
            continue
        class_index = int(label_to_index[intent])
        probability = float(probabilities[class_index].item())
        if probability > best_probability:
            best_probability = probability
            best_intent = intent

    if best_intent is None:
        return HUMAN, predicted_queue, confidence
    return best_intent, predicted_queue, confidence


def write_queue_predictions(
    architecture,
    val,
    probabilities,
    label_to_index,
    intent_to_queue,
    threshold,
):
    output_path = (
        RESULTS_DIR
        / "val"
        / (architecture + "_predictions.csv")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    f = open(output_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(
        f,
        fieldnames=["id", "queue", "confidence"],
    )
    writer.writeheader()

    diagnostic_intents = []
    queue_predictions = []
    confidences = []

    for position in range(len(val)):
        predicted_intent, predicted_queue, confidence = get_diagnostic_intent(
            probabilities[position],
            label_to_index,
            intent_to_queue,
            threshold,
        )
        writer.writerow({
            "id": val.iloc[position]["id"],
            "queue": predicted_queue,
            "confidence": format(confidence, ".6f"),
        })
        diagnostic_intents.append(predicted_intent)
        queue_predictions.append(predicted_queue)
        confidences.append(confidence)

    f.close()
    return output_path, diagnostic_intents, queue_predictions, confidences


def read_official_score(path):
    if not path.exists():
        return None
    f = open(path, "r", encoding="utf-8")
    score = json.load(f)
    f.close()
    return score


def calculate_per_intent_metrics(
    val,
    diagnostic_intents,
):
    gold_intents = []
    for intent in val["intent"]:
        intent = str(intent).strip()
        if intent == "out_of_scope":
            intent = OUT_OF_SCOPE
        gold_intents.append(intent)

    intent_labels = []
    for intent in val["intent"]:
        intent = str(intent).strip()
        if intent == "out_of_scope":
            intent = OUT_OF_SCOPE
        if intent not in intent_labels:
            intent_labels.append(intent)

    intent_labels.sort()
    if OUT_OF_SCOPE not in intent_labels:
        intent_labels.append(OUT_OF_SCOPE)
        intent_labels.sort()

    precision_values, recall_values, f1_values, support_values = (
        precision_recall_fscore_support(
            gold_intents,
            diagnostic_intents,
            labels=intent_labels,
            zero_division=0,
        )
    )

    rows = []
    for position in range(len(intent_labels)):
        rows.append({
            "intent": intent_labels[position],
            "support": int(support_values[position]),
            "precision": float(precision_values[position]),
            "recall": float(recall_values[position]),
            "f1": float(f1_values[position]),
        })

    macro_f1 = f1_score(
        gold_intents,
        diagnostic_intents,
        labels=intent_labels,
        average="macro",
        zero_division=0,
    )
    intent_accuracy = accuracy_score(gold_intents, diagnostic_intents)

    return rows, macro_f1, intent_accuracy


def calculate_queue_accuracy(
    val,
    queue_predictions,
):
    correct = 0
    for position in range(len(val)):
        gold_queue = str(val.iloc[position]["queue"]).strip()
        predicted_queue = queue_predictions[position]
        if gold_queue == OUT_OF_SCOPE:
            gold_queue = OUT_OF_SCOPE
        if predicted_queue == gold_queue:
            correct = correct + 1
    if len(val) == 0:
        return 0.0
    return correct / len(val)


def get_official_metric(score, key):
    if score is None:
        return None
    if key in score:
        return score[key]
    return None


def evaluate_architecture(
    architecture,
    threshold,
    official_score_path,
):
    (
        val,
        probabilities,
        label_to_index,
        intent_to_queue,
        probability_output,
    ) = generate_validation_probabilities(architecture)

    prediction_path, diagnostic_intents, queue_predictions, confidences = (
        write_queue_predictions(
            architecture,
            val,
            probabilities,
            label_to_index,
            intent_to_queue,
            threshold,
        )
    )

    per_intent_rows, macro_f1, intent_accuracy = (
        calculate_per_intent_metrics(
            val,
            diagnostic_intents,
        )
    )
    queue_accuracy = calculate_queue_accuracy(val, queue_predictions)

    per_intent_output = (
        RESULTS_DIR
        / "val"
        / (architecture + "_per_intent_f1.csv")
    )
    pd.DataFrame(per_intent_rows).to_csv(
        per_intent_output,
        index=False,
    )

    metadata_path = (
        RESULTS_DIR
        / "neural"
        / "phase2"
        / architecture
        / "training_metadata.json"
    )
    f = open(metadata_path, "r", encoding="utf-8")
    metadata = json.load(f)
    f.close()

    official_score = read_official_score(official_score_path)

    result = {
        "model": architecture,
        "selected_threshold": threshold,
        "best_validation_loss_epoch": metadata["best_epoch"],
        "best_validation_loss": metadata["best_validation_loss"],
        "intent_accuracy": intent_accuracy,
        "queue_accuracy": queue_accuracy,
        "macro_f1": macro_f1,
        "oos_auto_routed": get_official_metric(official_score, "oos_auto"),
        "oos_total": get_official_metric(official_score, "oos"),
        "fraud_wrong_queue": get_official_metric(
            official_score,
            "fraud_missed",
        ),
        "fraud_total": get_official_metric(official_score, "fraud"),
        "overall_misroutes": get_official_metric(official_score, "mis"),
        "misroute_percent": None,
        "auto_routed": get_official_metric(official_score, "auto"),
        "total_messages": get_official_metric(official_score, "n"),
        "coverage_percent": None,
        "cost_per_1000": get_official_metric(official_score, "cost"),
        "prediction_path": prediction_path.relative_to(ROOT_DIR).as_posix(),
        "probability_path": probability_output.relative_to(ROOT_DIR).as_posix(),
        "per_intent_f1_path": per_intent_output.relative_to(ROOT_DIR).as_posix(),
        "checkpoint_path": (
            RESULTS_DIR
            / "neural"
            / "phase2"
            / architecture
            / "best_model.pt"
        ).relative_to(ROOT_DIR).as_posix(),
    }

    if result["overall_misroutes"] is not None and result["auto_routed"]:
        result["misroute_percent"] = (
            result["overall_misroutes"] * 100.0
            / result["auto_routed"]
        )
    if result["auto_routed"] is not None and result["total_messages"]:
        result["coverage_percent"] = (
            result["auto_routed"] * 100.0
            / result["total_messages"]
        )

    return result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate and compare Phase 4 neural validation predictions."
    )
    parser.add_argument(
        "--mean-official-json",
        default=str(
            RESULTS_DIR
            / "val"
            / "mean_embedding_predictions.json"
        ),
    )
    parser.add_argument(
        "--bilstm-official-json",
        default=str(
            RESULTS_DIR
            / "val"
            / "bilstm_predictions.json"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()

    mean_result = evaluate_architecture(
        "mean_embedding",
        MEAN_EMBEDDING_THRESHOLD,
        Path(args.mean_official_json),
    )
    bilstm_result = evaluate_architecture(
        "bilstm",
        BILSTM_THRESHOLD,
        Path(args.bilstm_official_json),
    )

    comparison = [mean_result, bilstm_result]
    neural_alias_output = RESULTS_DIR / "val" / "neural.csv"
    pd.read_csv(ROOT_DIR / mean_result["prediction_path"], dtype=str).to_csv(
        neural_alias_output,
        index=False,
    )
    comparison_output = RESULTS_DIR / "val" / "model_comparison.csv"
    pd.DataFrame(comparison).to_csv(comparison_output, index=False)

    comparison_json = {
        "validation_dataset": VAL_SPLIT_PATH.relative_to(ROOT_DIR).as_posix(),
        "evaluation_date": str(date.today()),
        "selected_threshold_source": "src/neural_config.py",
        "official_scorer": "client/accept.py",
        "metric_sources": {
            "official_scorer_metrics": [
                "oos_auto_routed",
                "fraud_wrong_queue",
                "overall_misroutes",
                "misroute_percent",
                "auto_routed",
                "coverage_percent",
                "cost_per_1000",
            ],
            "calculated_separately": [
                "intent_accuracy",
                "queue_accuracy",
                "macro_f1",
                "per_intent_f1",
            ],
        },
        "human_handling": (
            "HUMAN is routing output and is excluded from gold 78-class "
            "intent and OOS macro-F1 labels."
        ),
        "models": comparison,
    }
    json_output = RESULTS_DIR / "val" / "model_comparison.json"
    f = open(json_output, "w", encoding="utf-8")
    f.write(json.dumps(comparison_json, indent=2) + "\n")
    f.close()

    print("Wrote " + str(comparison_output))
    print("Wrote " + str(json_output))
    print("Wrote Mean Embedding prediction: " + mean_result["prediction_path"])
    print("Wrote BiLSTM prediction: " + bilstm_result["prediction_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
