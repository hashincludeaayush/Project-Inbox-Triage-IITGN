"""
Old-fashioned Kaggle-style PyTorch text classifier.

The training script is intentionally procedural and keeps the data, vocabulary,
model, training loop, saving, and prediction steps easy to inspect.
"""

import argparse
import csv
import random
import re
import sys
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.nn.utils.rnn import pack_padded_sequence

try:
    from .neural_config import BATCH_SIZE
    from .neural_config import EMBEDDING_DIM
    from .neural_config import HIDDEN_DIM
    from .neural_config import INTENT_MAP_PATH
    from .neural_config import LEARNING_RATE
    from .neural_config import MAX_LENGTH
    from .neural_config import MODELS_DIR
    from .neural_config import OOS_TRAIN_PATH
    from .neural_config import PATIENCE
    from .neural_config import RESULTS_DIR
    from .neural_config import SEED
    from .neural_config import TRAIN_SPLIT_PATH
    from .neural_config import VAL_SPLIT_PATH
    from .neural_config import VOCAB_SIZE
    from .neural_config import MAX_EPOCHS
    from .neural_config import DROPOUT
    from .neural_config import OPTIMIZER
    from .neural_config import LOSS_FUNCTION
except ImportError:
    from neural_config import BATCH_SIZE
    from neural_config import EMBEDDING_DIM
    from neural_config import HIDDEN_DIM
    from neural_config import INTENT_MAP_PATH
    from neural_config import LEARNING_RATE
    from neural_config import MAX_LENGTH
    from neural_config import MODELS_DIR
    from neural_config import OOS_TRAIN_PATH
    from neural_config import PATIENCE
    from neural_config import RESULTS_DIR
    from neural_config import SEED
    from neural_config import TRAIN_SPLIT_PATH
    from neural_config import VAL_SPLIT_PATH
    from neural_config import VOCAB_SIZE
    from neural_config import MAX_EPOCHS
    from neural_config import DROPOUT
    from neural_config import OPTIMIZER
    from neural_config import LOSS_FUNCTION


PAD = "<PAD>"
UNK = "<UNK>"
OUT_OF_SCOPE = "OUT_OF_SCOPE"
HUMAN = "HUMAN"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_text(text):
    text = re.sub(r"[^a-z0-9 ]", " ", str(text).lower())
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text):
    normalized = normalize_text(text)
    if normalized == "":
        return []
    return normalized.split()


def read_schema(path, required_columns):
    path = str(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)

    missing = []
    for column in required_columns:
        if column not in frame.columns:
            missing.append(column)
    if missing:
        raise ValueError(path + ": missing columns: " + ", ".join(missing))

    for column in required_columns:
        blank_count = 0
        for value in frame[column]:
            if str(value).strip() == "":
                blank_count = blank_count + 1
        if blank_count > 0:
            raise ValueError(
                path + ": " + str(blank_count) + " blank values in " + column
            )
    return frame


def build_vocabulary(texts, max_size):
    counts = {}
    for text in texts:
        words = tokenize(text)
        for word in words:
            if word not in counts:
                counts[word] = 0
            counts[word] = counts[word] + 1

    ranked_words = sorted(counts, key=lambda word: (-counts[word], word))
    vocab = {}
    vocab[PAD] = 0
    vocab[UNK] = 1

    index = 2
    for word in ranked_words:
        if index >= max_size:
            break
        if word not in vocab:
            vocab[word] = index
            index = index + 1
    return vocab


def encode_text(text, vocab, max_length):
    words = tokenize(text)
    encoded = []

    word_position = 0
    for word in words:
        if word_position >= max_length:
            break
        if word in vocab:
            encoded.append(vocab[word])
        else:
            encoded.append(vocab[UNK])
        word_position = word_position + 1

    while len(encoded) < max_length:
        encoded.append(vocab[PAD])
    return encoded


def load_training_data(train_path, oos_path, intent_map_path):
    banking = read_schema(
        train_path,
        ["id", "text", "queue", "intent"],
    )
    oos = read_schema(oos_path, ["text", "queue"])
    intent_map = read_schema(intent_map_path, ["intent", "queue"])

    if len(banking) != 8006:
        raise ValueError("Expected 8006 banking rows, found " + str(len(banking)))
    if len(oos) != 100:
        raise ValueError("Expected 100 OOS training rows, found " + str(len(oos)))

    for queue in oos["queue"]:
        if queue != OUT_OF_SCOPE:
            raise ValueError("OOS training data contains a queue other than OUT_OF_SCOPE")

    oos = oos.copy()
    oos_ids = []
    for position in range(1, len(oos) + 1):
        oos_ids.append("OOS-T-" + str(position).zfill(4))
    oos["id"] = oos_ids
    oos["intent"] = OUT_OF_SCOPE

    train = pd.concat(
        [
            banking[["id", "text", "queue", "intent"]],
            oos[["id", "text", "queue", "intent"]],
        ],
        ignore_index=True,
    )

    if len(train) != 8106:
        raise ValueError("Expected 8106 combined training rows, found " + str(len(train)))

    labels = []
    for intent in train["intent"]:
        if intent not in labels:
            labels.append(intent)
    labels.sort()

    if len(labels) != 78:
        raise ValueError("Expected 78 labels, found " + str(len(labels)))
    if OUT_OF_SCOPE not in labels:
        raise ValueError("OUT_OF_SCOPE training label is missing")

    mapping = {}
    for index in range(len(intent_map)):
        intent = intent_map.iloc[index]["intent"]
        queue = intent_map.iloc[index]["queue"]
        mapping[intent] = queue

    for index in range(len(banking)):
        row = banking.iloc[index]
        if row["intent"] not in mapping:
            raise ValueError("Intent missing from official map: " + row["intent"])
        if row["queue"] != mapping[row["intent"]]:
            raise ValueError("Queue mismatch for intent " + row["intent"])

    check_training_data_ids(train)
    return train, labels, mapping


def load_validation_data(val_path):
    val = read_schema(val_path, ["id", "text", "queue", "intent"])
    if len(val) != 2095:
        raise ValueError("Expected 2095 validation rows, found " + str(len(val)))

    val = val.copy()
    for index in range(len(val)):
        intent = str(val.iloc[index]["intent"]).strip()
        if intent == "out_of_scope":
            val.at[val.index[index], "intent"] = OUT_OF_SCOPE

    oos_count = 0
    for queue in val["queue"]:
        if queue == OUT_OF_SCOPE:
            oos_count = oos_count + 1
    if oos_count != 100:
        raise ValueError("Expected 100 OOS validation rows, found " + str(oos_count))
    check_validation_data_ids(val)
    return val


def check_training_data_ids(train):
    id_counts = {}
    for row_id in train["id"]:
        if row_id not in id_counts:
            id_counts[row_id] = 0
        id_counts[row_id] = id_counts[row_id] + 1

    duplicates = []
    for row_id in id_counts:
        if id_counts[row_id] > 1:
            duplicates.append(row_id)
    if duplicates:
        duplicates.sort()
        raise ValueError(
            "Duplicate training IDs found: " + ", ".join(duplicates[:20])
        )

    banking_ids = set()
    oos_ids = set()
    for position in range(len(train)):
        row_id = str(train.iloc[position]["id"])
        if row_id.startswith("OOS-T-"):
            oos_ids.add(row_id)
        else:
            banking_ids.add(row_id)

    collision = banking_ids.intersection(oos_ids)
    if collision:
        collision_values = sorted(collision)
        raise ValueError(
            "OOS synthetic ID collision with Banking77 IDs: "
            + ", ".join(collision_values[:20])
        )


def check_validation_data_ids(val):
    id_counts = {}
    for row_id in val["id"]:
        if row_id not in id_counts:
            id_counts[row_id] = 0
        id_counts[row_id] = id_counts[row_id] + 1

    duplicates = []
    for row_id in id_counts:
        if id_counts[row_id] > 1:
            duplicates.append(row_id)
    if duplicates:
        duplicates.sort()
        raise ValueError(
            "Duplicate validation IDs found: " + ", ".join(duplicates[:20])
        )


def check_train_validation_overlap(train, val):
    train_ids = set()
    for row_id in train["id"]:
        train_ids.add(str(row_id))

    val_ids = set()
    for row_id in val["id"]:
        val_ids.add(str(row_id))

    overlap = train_ids.intersection(val_ids)
    if overlap:
        overlap_values = sorted(overlap)
        raise ValueError(
            "Train-validation ID overlap found: "
            + ", ".join(overlap_values[:20])
        )


class MeanEmbeddingNet(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding_dim):
        super(MeanEmbeddingNet, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.output = nn.Linear(embedding_dim, num_classes)

    def forward(self, encoded):
        embedded = self.embedding(encoded)
        mask = encoded.ne(0).unsqueeze(-1)
        summed = (embedded * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1)
        pooled = summed / lengths
        logits = self.output(pooled)
        return logits


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding_dim, hidden_dim):
        super(BiLSTMClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(DROPOUT)
        self.output = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, encoded):
        lengths = encoded.ne(0).sum(dim=1)

        # Handle empty messages safely.
        lengths = lengths.clamp(min=1)

        embedded = self.embedding(encoded)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, cell) = self.lstm(packed)

        combined = torch.cat(
            (hidden[-2], hidden[-1]),
            dim=1
        )

        logits = self.output(self.dropout(combined))

        return logits


def make_model(architecture, vocab_size, num_classes):
    if architecture == "mean_embedding":
        model = MeanEmbeddingNet(vocab_size, num_classes, EMBEDDING_DIM)
        return model
    if architecture == "bilstm":
        model = BiLSTMClassifier(
            vocab_size,
            num_classes,
            EMBEDDING_DIM,
            HIDDEN_DIM,
        )
        return model
    raise ValueError("Unknown architecture: " + architecture)


def aggregate_queue_probabilities(
    probabilities,
    label_to_index,
    intent_to_queue,
):
    if hasattr(probabilities, "detach"):
        probabilities = probabilities.detach().cpu().tolist()

    queue_probabilities = {}
    for intent in label_to_index:
        queue = intent_to_queue.get(intent)
        if queue is None:
            continue
        class_index = label_to_index[intent]
        probability = float(probabilities[class_index])
        if queue not in queue_probabilities:
            queue_probabilities[queue] = 0.0
        queue_probabilities[queue] = (
            queue_probabilities[queue] + probability
        )

    return queue_probabilities


def route_from_probabilities(
    probabilities,
    label_to_index,
    intent_to_queue,
    threshold,
):
    if hasattr(probabilities, "detach"):
        probabilities = probabilities.detach().cpu().tolist()

    queue_probabilities = aggregate_queue_probabilities(
        probabilities,
        label_to_index,
        intent_to_queue,
    )

    selected_queue = None
    selected_probability = -1.0
    for queue in queue_probabilities:
        if queue_probabilities[queue] > selected_probability:
            selected_queue = queue
            selected_probability = queue_probabilities[queue]

    oos_probability = 0.0
    if OUT_OF_SCOPE in label_to_index:
        oos_index = label_to_index[OUT_OF_SCOPE]
        oos_probability = float(probabilities[oos_index])

    if oos_probability >= selected_probability:
        return HUMAN, oos_probability
    if selected_probability < threshold:
        return HUMAN, selected_probability
    return selected_queue, selected_probability


def train(
    architecture,
    seed,
    epochs,
    threshold,
    train_path,
    oos_path,
    val_path,
    intent_map_path,
):
    experiment_start = time.time()
    set_seed(seed)

    train, labels, intent_to_queue = load_training_data(
        train_path,
        oos_path,
        intent_map_path,
    )
    val = load_validation_data(val_path)
    check_train_validation_overlap(train, val)

    vocab = build_vocabulary(train["text"].tolist(), VOCAB_SIZE)

    label_to_index = {}
    index_to_label = {}
    for index in range(len(labels)):
        label = labels[index]
        label_to_index[label] = index
        index_to_label[index] = label

    train_encoded = []
    for text in train["text"]:
        train_encoded.append(encode_text(text, vocab, MAX_LENGTH))

    val_encoded = []
    for text in val["text"]:
        val_encoded.append(encode_text(text, vocab, MAX_LENGTH))

    train_targets = []
    for intent in train["intent"]:
        train_targets.append(label_to_index[intent])

    val_targets = []
    for intent in val["intent"]:
        val_targets.append(label_to_index[intent])

    train_x = torch.tensor(train_encoded, dtype=torch.long)
    train_y = torch.tensor(train_targets, dtype=torch.long)
    val_x = torch.tensor(val_encoded, dtype=torch.long)
    val_y = torch.tensor(val_targets, dtype=torch.long)

    model = make_model(architecture, len(vocab), len(labels))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.CrossEntropyLoss()

    loss_rows = []
    best_val_loss = 1000000.0
    bad_epochs = 0
    best_state = None
    stopped_epoch = 0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(train_x))

        total_train_loss = 0.0
        total_train_samples = 0

        start = 0
        while start < len(train_x):
            end = start + BATCH_SIZE
            if end > len(train_x):
                end = len(train_x)

            batch_ids = permutation[start:end]
            batch_x = train_x[batch_ids]
            batch_y = train_y[batch_ids]

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = loss_function(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * len(batch_x)
            total_train_samples += len(batch_x)
            start = end

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            val_loss = float(loss_function(val_logits, val_y).item())

        train_loss = total_train_loss / total_train_samples
        loss_rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })
        print(
            "epoch="
            + str(epoch).zfill(3)
            + " train_loss="
            + format(train_loss, ".6f")
            + " val_loss="
            + format(val_loss, ".6f")
        )

        stopped_epoch = epoch
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            bad_epochs = 0
            best_state = {}
            for name in model.state_dict():
                best_state[name] = model.state_dict()[name].clone()
        else:
            bad_epochs = bad_epochs + 1
            if bad_epochs >= PATIENCE:
                print(
                    "Stopping at epoch "
                    + str(epoch)
                    + ": validation loss did not improve for "
                    + str(PATIENCE)
                    + " epochs."
                )
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a model checkpoint.")

    model.load_state_dict(best_state)
    model.eval()

    experiment_dir = (
        RESULTS_DIR
        / "neural"
        / "phase2"
        / architecture
    )
    experiment_dir.mkdir(parents=True, exist_ok=True)

    loss_output = experiment_dir / "loss_history.csv"
    loss_frame = pd.DataFrame(loss_rows)
    loss_frame.to_csv(loss_output, index=False)

    curve_output = experiment_dir / "loss_curve.png"
    plt.figure(figsize=(8, 5))
    plt.plot(loss_frame["epoch"], loss_frame["train_loss"], label="train")
    plt.plot(loss_frame["epoch"], loss_frame["val_loss"], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Cross entropy loss")
    plt.title("Neural experiment: " + architecture)
    plt.legend()
    plt.tight_layout()
    plt.savefig(curve_output, dpi=150)
    plt.close()
    if not curve_output.exists():
        raise RuntimeError(
            "Loss curve was not created: " + str(curve_output)
        )

    weight_path = experiment_dir / "best_model.pt"

    torch.save(
        {
            "architecture": architecture,
            "state_dict": best_state,
            "vocab": vocab,
            "label_to_index": label_to_index,
            "index_to_label": index_to_label,
            "intent_to_queue": intent_to_queue,
            "settings": {
                "seed": seed,
                "epochs_requested": epochs,
                "stopped_epoch": stopped_epoch,
                "best_epoch": best_epoch,
                "best_validation_loss": best_val_loss,
                "patience": PATIENCE,
                "max_length": MAX_LENGTH,
                "embedding_dim": EMBEDDING_DIM,
                "hidden_dim": HIDDEN_DIM,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "threshold": threshold,
                "dropout": DROPOUT,
                "loss_function": LOSS_FUNCTION,
                "optimizer": OPTIMIZER,
                "num_output_classes": len(labels),
            },
        },
        weight_path,
    )

    experiment_config = {
        "architecture": architecture,
        "embedding_dim": EMBEDDING_DIM,
        "hidden_dim": HIDDEN_DIM if architecture == "bilstm" else None,
        "dropout": DROPOUT if architecture == "bilstm" else None,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "max_epochs": epochs,
        "patience": PATIENCE,
        "num_output_classes": len(labels),
        "random_seed": seed,
        "optimizer": OPTIMIZER,
        "loss_function": LOSS_FUNCTION,
    }
    experiment_config_output = experiment_dir / "experiment_config.json"
    f = open(experiment_config_output, "w", encoding="utf-8")
    f.write(json.dumps(experiment_config, indent=2, sort_keys=True) + "\n")
    f.close()

    training_time = time.time() - experiment_start
    training_metadata = {
        "architecture": architecture,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "epochs_completed": stopped_epoch,
        "stopped_early": stopped_epoch < epochs,
        "training_time_seconds": training_time,
        "loss_history_path": str(loss_output),
        "loss_curve_path": str(curve_output),
        "checkpoint_path": str(weight_path),
    }
    training_metadata_output = experiment_dir / "training_metadata.json"
    f = open(training_metadata_output, "w", encoding="utf-8")
    f.write(json.dumps(training_metadata, indent=2, sort_keys=True) + "\n")
    f.close()

    with torch.no_grad():
        val_logits = model(val_x)
        probabilities = torch.softmax(val_logits, dim=1)

    pred_path = experiment_dir / "validation_predictions.csv"

    f = open(pred_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(
        f,
        fieldnames=["id", "queue", "confidence"],
    )
    writer.writeheader()

    for position in range(len(val)):
        queue, confidence_value = route_from_probabilities(
            probabilities[position],
            label_to_index,
            intent_to_queue,
            threshold,
        )

        writer.writerow({
            "id": val.iloc[position]["id"],
            "queue": queue,
            "confidence": format(confidence_value, ".6f"),
        })
    f.close()

    print("Saved model artifact: " + str(weight_path))
    print("Saved validation predictions: " + str(pred_path))
    print("Saved loss log: " + str(loss_output))
    print("Saved experiment config: " + str(experiment_config_output))
    print("Saved training metadata: " + str(training_metadata_output))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate reproducible 78-class PyTorch neural experiments."
    )
    parser.add_argument(
        "--architecture",
        choices=["mean_embedding", "bilstm"],
        required=True,
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--train", default=TRAIN_SPLIT_PATH)
    parser.add_argument("--oos-train", default=OOS_TRAIN_PATH)
    parser.add_argument("--val", default=VAL_SPLIT_PATH)
    parser.add_argument("--intent-map", default=INTENT_MAP_PATH)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.threshold < 0.0 or args.threshold > 1.0:
        print("STOP: --threshold must be between 0 and 1.", file=sys.stderr)
        return 1

    try:
        train(
            args.architecture,
            args.seed,
            args.epochs,
            args.threshold,
            args.train,
            args.oos_train,
            args.val,
            args.intent_map,
        )
    except (ValueError, RuntimeError, OSError) as error:
        print("STOP: " + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
