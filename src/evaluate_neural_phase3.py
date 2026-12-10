"""
Phase 3: validation probability generation and neural threshold evaluation.

This script loads existing Phase 2 checkpoints. It does not retrain or fine-tune
the neural models and does not read the frozen test or oos_val.csv.
"""

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

try:
    from .neural import (
        HUMAN,
        OUT_OF_SCOPE,
        MeanEmbeddingNet,
        BiLSTMClassifier,
        check_train_validation_overlap,
        check_validation_data_ids,
        encode_text,
        load_training_data,
        load_validation_data,
        route_from_probabilities,
    )
    from .neural_config import (
        BILSTM_THRESHOLD,
        EMBEDDING_DIM,
        HIDDEN_DIM,
        INTENT_MAP_PATH,
        MEAN_EMBEDDING_THRESHOLD,
        OOS_TRAIN_PATH,
        RESULTS_DIR,
        THRESHOLD_CANDIDATES,
        TRAIN_SPLIT_PATH,
        VAL_SPLIT_PATH,
    )
except ImportError:
    from neural import (
        HUMAN,
        OUT_OF_SCOPE,
        MeanEmbeddingNet,
        BiLSTMClassifier,
        check_train_validation_overlap,
        check_validation_data_ids,
        encode_text,
        load_training_data,
        load_validation_data,
        route_from_probabilities,
    )
    from neural_config import (
        BILSTM_THRESHOLD,
        EMBEDDING_DIM,
        HIDDEN_DIM,
        INTENT_MAP_PATH,
        MEAN_EMBEDDING_THRESHOLD,
        OOS_TRAIN_PATH,
        RESULTS_DIR,
        THRESHOLD_CANDIDATES,
        TRAIN_SPLIT_PATH,
        VAL_SPLIT_PATH,
    )


QUEUES = [
    "FRAUD",
    "CARDS",
    "CHARGES",
    "TRANSFERS",
    "TOPUPS",
    "ACCOUNT",
    "CASH",
]


def load_phase2_checkpoint(architecture):
    checkpoint_path = (
        RESULTS_DIR
        / "neural"
        / "phase2"
        / architecture
        / "best_model.pt"
    )
    if not checkpoint_path.exists():
        raise ValueError("Missing Phase 2 checkpoint: " + str(checkpoint_path))

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    vocab = checkpoint["vocab"]
    label_to_index = checkpoint["label_to_index"]
    index_to_label = checkpoint["index_to_label"]
    intent_to_queue = checkpoint["intent_to_queue"]

    if architecture == "mean_embedding":
        model = MeanEmbeddingNet(
            len(vocab),
            len(label_to_index),
            EMBEDDING_DIM,
        )
    elif architecture == "bilstm":
        model = BiLSTMClassifier(
            len(vocab),
            len(label_to_index),
            EMBEDDING_DIM,
            HIDDEN_DIM,
        )
    else:
        raise ValueError("Unknown architecture: " + architecture)

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return (
        model,
        vocab,
        label_to_index,
        index_to_label,
        intent_to_queue,
        checkpoint,
    )


def generate_validation_probabilities(architecture):
    (
        model,
        vocab,
        label_to_index,
        index_to_label,
        intent_to_queue,
        checkpoint,
    ) = load_phase2_checkpoint(architecture)

    train, labels, mapping = load_training_data(
        TRAIN_SPLIT_PATH,
        OOS_TRAIN_PATH,
        INTENT_MAP_PATH,
    )
    val = load_validation_data(VAL_SPLIT_PATH)
    check_train_validation_overlap(train, val)

    val_encoded = []
    for text in val["text"]:
        val_encoded.append(
            encode_text(text, vocab, checkpoint["settings"]["max_length"])
        )

    val_x = torch.tensor(val_encoded, dtype=torch.long)

    with torch.no_grad():
        logits = model(val_x)
        probabilities = torch.softmax(logits, dim=1)

    if probabilities.shape != (len(val), len(label_to_index)):
        raise ValueError(
            "Probability shape mismatch: "
            + str(tuple(probabilities.shape))
            + "; expected "
            + str((len(val), len(label_to_index)))
        )

    for row_index in range(len(probabilities)):
        row = probabilities[row_index]
        if not torch.isfinite(row).all().item():
            raise ValueError("Validation probability row is not finite.")
        if float(row.min().item()) < 0.0 or float(row.max().item()) > 1.0:
            raise ValueError("Validation probability is outside [0, 1].")
        row_sum = float(row.sum().item())
        if abs(row_sum - 1.0) > 0.0001:
            raise ValueError(
                "Validation probability sum is "
                + str(row_sum)
                + ", not approximately 1."
            )

    if len(val) != 2095:
        raise ValueError("Expected 2095 validation IDs.")
    check_validation_data_ids(val)

    probability_dir = (
        RESULTS_DIR
        / "neural"
        / "phase3"
        / architecture
    )
    probability_dir.mkdir(parents=True, exist_ok=True)

    probability_output = probability_dir / "validation_probabilities.csv"
    probability_rows = []

    queue_columns = QUEUES + [OUT_OF_SCOPE]

    for row_index in range(len(val)):
        row = {}
        row["id"] = val.iloc[row_index]["id"]
        probability_row = probabilities[row_index]
        queue_totals = {}
        for queue in QUEUES:
            queue_totals[queue] = 0.0

        for intent in label_to_index:
            class_index = int(label_to_index[intent])
            probability = float(probability_row[class_index].item())
            row[intent] = probability
            queue = intent_to_queue.get(intent)
            if queue is not None:
                queue_totals[queue] += probability

        oos_probability = 0.0
        if OUT_OF_SCOPE in label_to_index:
            oos_index = int(label_to_index[OUT_OF_SCOPE])
            oos_probability = float(probability_row[oos_index].item())

        for queue in QUEUES:
            row[queue] = queue_totals[queue]
        row[OUT_OF_SCOPE] = oos_probability

        queue_and_oos_sum = oos_probability
        for queue in QUEUES:
            queue_and_oos_sum += queue_totals[queue]
        if abs(queue_and_oos_sum - 1.0) > 0.0001:
            raise ValueError(
                "Aggregated queue and OOS probabilities do not sum to 1."
            )

        probability_rows.append(row)

    class_columns = []
    for index in range(len(index_to_label)):
        class_columns.append(index_to_label[index])

    output_columns = ["id"] + class_columns + queue_columns
    f = open(probability_output, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=output_columns)
    writer.writeheader()
    for row in probability_rows:
        writer.writerow(row)
    f.close()

    return (
        val,
        probabilities,
        label_to_index,
        intent_to_queue,
        probability_output,
    )


def evaluate_thresholds(
    val,
    probabilities,
    label_to_index,
    intent_to_queue,
    threshold_list,
):
    threshold_rows = []

    for threshold in threshold_list:
        total = len(val)
        auto_count = 0
        human_count = 0
        correct_count = 0
        misroute_count = 0
        fraud_wrong_count = 0
        oos_auto_count = 0

        fraud_total = 0
        oos_total = 0

        for position in range(total):
            predicted_queue, confidence = route_from_probabilities(
                probabilities[position],
                label_to_index,
                intent_to_queue,
                threshold,
            )
            gold_queue = str(val.iloc[position]["queue"]).strip()

            if gold_queue == "FRAUD":
                fraud_total = fraud_total + 1
            if gold_queue == OUT_OF_SCOPE:
                oos_total = oos_total + 1

            if predicted_queue == HUMAN:
                human_count = human_count + 1
            else:
                auto_count = auto_count + 1
                if predicted_queue == gold_queue:
                    correct_count = correct_count + 1
                else:
                    misroute_count = misroute_count + 1

                if gold_queue == "FRAUD" and predicted_queue != "FRAUD":
                    fraud_wrong_count = fraud_wrong_count + 1
                if gold_queue == OUT_OF_SCOPE:
                    oos_auto_count = oos_auto_count + 1

        coverage = 0.0
        human_rate = 0.0
        misroute_rate = 0.0
        if total > 0:
            coverage = auto_count * 100.0 / total
            human_rate = human_count * 100.0 / total
        if auto_count > 0:
            misroute_rate = misroute_count * 100.0 / auto_count

        fraud_missed = fraud_wrong_count
        cost = (
            misroute_count * 40
            + human_count * 12
            + fraud_missed * 2000
        )
        if total > 0:
            cost = cost * 1000.0 / total
        else:
            cost = 0.0

        threshold_rows.append({
            "threshold": threshold,
            "total_messages": total,
            "auto_routed": auto_count,
            "human_routed": human_count,
            "coverage_percent": coverage,
            "human_percent": human_rate,
            "correct_auto_routed": correct_count,
            "misroutes": misroute_count,
            "misroute_percent": misroute_rate,
            "fraud_wrong_queue": fraud_wrong_count,
            "fraud_total": fraud_total,
            "oos_auto_routed": oos_auto_count,
            "oos_total": oos_total,
            "cost_per_1000": cost,
        })

    return threshold_rows


def choose_operating_point(threshold_rows):
    safe_rows = []
    for row in threshold_rows:
        fraud_limit = 2
        oos_limit = 10
        if (
            row["fraud_wrong_queue"] <= fraud_limit
            and row["oos_auto_routed"] <= oos_limit
            and row["misroute_percent"] <= 3.0
            and row["coverage_percent"] >= 70.0
            and row["cost_per_1000"] < 12000.0
        ):
            safe_rows.append(row)

    if safe_rows:
        highest_coverage = safe_rows[0]
        for row in safe_rows:
            if row["coverage_percent"] > highest_coverage["coverage_percent"]:
                highest_coverage = row
        return highest_coverage

    lowest_misroute = threshold_rows[0]
    for row in threshold_rows:
        if row["misroute_percent"] < lowest_misroute["misroute_percent"]:
            lowest_misroute = row
        elif row["misroute_percent"] == lowest_misroute["misroute_percent"]:
            if row["coverage_percent"] > lowest_misroute["coverage_percent"]:
                lowest_misroute = row
    return lowest_misroute


def save_threshold_results(architecture, threshold_rows, selected):
    experiment_dir = (
        RESULTS_DIR
        / "neural"
        / "phase3"
        / architecture
    )
    experiment_dir.mkdir(parents=True, exist_ok=True)

    threshold_output = experiment_dir / "threshold_results.csv"
    frame = pd.DataFrame(threshold_rows)
    frame.to_csv(threshold_output, index=False)

    fig, axes = plt.subplots(3, 1, figsize=(8, 12))

    axes[0].plot(
        frame["threshold"],
        frame["coverage_percent"],
        marker="o",
    )
    axes[0].set_xlabel("Confidence threshold")
    axes[0].set_ylabel("Coverage (%)")
    axes[0].set_title("Threshold versus coverage")
    axes[0].grid(True)

    axes[1].plot(
        frame["threshold"],
        frame["misroute_percent"],
        marker="o",
        color="red",
    )
    axes[1].set_xlabel("Confidence threshold")
    axes[1].set_ylabel("Misroute rate (%)")
    axes[1].set_title("Threshold versus misroute rate")
    axes[1].grid(True)

    axes[2].plot(
        frame["threshold"],
        frame["cost_per_1000"],
        marker="o",
        color="green",
    )
    axes[2].set_xlabel("Confidence threshold")
    axes[2].set_ylabel("Cost per 1000 messages")
    axes[2].set_title("Threshold versus cost")
    axes[2].grid(True)

    fig.suptitle("Phase 3 threshold trade-off: " + architecture)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    chart_output = experiment_dir / "threshold_tradeoff.png"
    fig.savefig(chart_output, dpi=150)
    plt.close(fig)
    if not chart_output.exists():
        raise RuntimeError("Trade-off chart was not created: " + str(chart_output))

    phase3_config = {
        "architecture": architecture,
        "selected_threshold": selected["threshold"],
        "oos_routing": "OUT_OF_SCOPE routes to HUMAN",
        "fraud_rule": "No additional fraud rule",
        "validation_dataset": "data/splits/val.csv",
        "selection_date": str(date.today()),
        "coverage_percent": selected["coverage_percent"],
        "misroute_percent": selected["misroute_percent"],
        "fraud_wrong_queue": selected["fraud_wrong_queue"],
        "oos_auto_routed": selected["oos_auto_routed"],
        "cost_per_1000": selected["cost_per_1000"],
    }
    config_output = experiment_dir / "phase3_config.json"
    f = open(config_output, "w", encoding="utf-8")
    f.write(json.dumps(phase3_config, indent=2, sort_keys=True) + "\n")
    f.close()

    return threshold_output, chart_output, config_output


def evaluate_architecture(architecture, threshold_list):
    (
        val,
        probabilities,
        label_to_index,
        intent_to_queue,
        probability_output,
    ) = generate_validation_probabilities(architecture)

    threshold_rows = evaluate_thresholds(
        val,
        probabilities,
        label_to_index,
        intent_to_queue,
        threshold_list,
    )
    selected = choose_operating_point(threshold_rows)
    threshold_output, chart_output, config_output = save_threshold_results(
        architecture,
        threshold_rows,
        selected,
    )

    print("Architecture: " + architecture)
    print("Validation probability file: " + str(probability_output))
    print("Threshold results: " + str(threshold_output))
    print("Threshold chart: " + str(chart_output))
    print("Phase 3 config: " + str(config_output))
    print(
        "Selected threshold="
        + str(selected["threshold"])
        + " coverage="
        + format(selected["coverage_percent"], ".2f")
        + "% misroute="
        + format(selected["misroute_percent"], ".2f")
        + "% cost="
        + format(selected["cost_per_1000"], ".2f")
    )
    return selected, threshold_rows


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Phase 3 neural validation probabilities and thresholds."
    )
    parser.add_argument(
        "--architecture",
        choices=["mean_embedding", "bilstm", "all"],
        default="all",
    )
    parser.add_argument(
        "--threshold",
        action="append",
        type=float,
        default=None,
    )
    return parser.parse_args()


def main():
    args = parse_args()
    threshold_list = args.threshold
    if threshold_list is None:
        threshold_list = THRESHOLD_CANDIDATES

    for threshold in threshold_list:
        if threshold < 0.0 or threshold > 1.0:
            print("STOP: threshold values must be between 0 and 1.", file=sys.stderr)
            return 1

    results = {}
    if args.architecture == "all":
        results["mean_embedding"] = evaluate_architecture(
            "mean_embedding",
            threshold_list,
        )
        results["bilstm"] = evaluate_architecture(
            "bilstm",
            threshold_list,
        )
    else:
        results[args.architecture] = evaluate_architecture(
            args.architecture,
            threshold_list,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
