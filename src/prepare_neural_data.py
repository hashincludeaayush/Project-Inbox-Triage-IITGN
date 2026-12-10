"""
Prepare the neural training dataset in the old-fashioned Kaggle-style.

This script only reads the approved split files and writes derived artifacts
under data/neural/.  It never changes or regenerates a canonical CSV file.
"""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

try:
    from .neural_config import DERIVED_TRAIN_PATH
    from .neural_config import DATA_AUDIT_PATH
    from .neural_config import INTENT_MAP_PATH
    from .neural_config import LABEL_MAP_PATH
    from .neural_config import OOS_TRAIN_PATH
    from .neural_config import TRAIN_SPLIT_PATH
except ImportError:
    from neural_config import DERIVED_TRAIN_PATH
    from neural_config import DATA_AUDIT_PATH
    from neural_config import INTENT_MAP_PATH
    from neural_config import LABEL_MAP_PATH
    from neural_config import OOS_TRAIN_PATH
    from neural_config import TRAIN_SPLIT_PATH


OUT_OF_SCOPE = "OUT_OF_SCOPE"
OUTPUT_COLUMNS = ["id", "text", "queue", "intent"]


def normalize_text(text):
    text = re.sub(r"[^a-z0-9 ]", " ", str(text).lower())
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def sha256_file(path):
    h = hashlib.sha256()
    f = open(path, "rb")
    block = f.read(1024 * 1024)
    while block:
        h.update(block)
        block = f.read(1024 * 1024)
    f.close()
    return h.hexdigest()


def read_csv(path, required_columns):
    path = Path(path)
    if not path.exists():
        raise ValueError("Missing required file: " + str(path))

    f = open(path, "r", newline="", encoding="utf-8-sig")
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    if fields is None:
        f.close()
        raise ValueError(str(path) + ": no header row")

    missing = []
    for column in required_columns:
        if column not in fields:
            missing.append(column)
    if missing:
        f.close()
        raise ValueError(str(path) + ": missing columns: " + ", ".join(missing))

    rows = []
    line_number = 1
    for row in reader:
        line_number = line_number + 1
        cleaned = {}
        blank = []
        for column in fields:
            value = str(row[column]).strip()
            cleaned[column] = value
            if column in required_columns and value == "":
                blank.append(column)
        if blank:
            f.close()
            raise ValueError(
                str(path)
                + ":"
                + str(line_number)
                + ": blank required fields: "
                + ", ".join(blank)
            )
        rows.append(cleaned)
    f.close()
    return rows


def check_duplicate_ids(rows, source):
    counts = Counter()
    for row in rows:
        counts[row["id"]] = counts[row["id"]] + 1

    duplicates = []
    for row_id in counts:
        if counts[row_id] > 1:
            duplicates.append(row_id)
    duplicates.sort()

    if duplicates:
        raise ValueError(
            source + ": duplicate IDs: " + ", ".join(duplicates[:10])
        )


def prepare_dataset(
    train_path=TRAIN_SPLIT_PATH,
    oos_path=OOS_TRAIN_PATH,
    intent_map_path=INTENT_MAP_PATH,
):
    banking = read_csv(train_path, ["id", "text", "queue", "intent"])
    oos = read_csv(oos_path, ["text", "queue"])
    intent_map = read_csv(intent_map_path, ["intent", "queue"])

    if len(banking) != 8006:
        raise ValueError(
            str(train_path) + ": expected 8006 rows, found " + str(len(banking))
        )
    if len(oos) != 100:
        raise ValueError(
            str(oos_path) + ": expected 100 rows, found " + str(len(oos))
        )

    check_duplicate_ids(banking, str(train_path))

    official_intents = {}
    for row in intent_map:
        if row["intent"] in official_intents:
            raise ValueError("Duplicate intent in official map: " + row["intent"])
        official_intents[row["intent"]] = row["queue"]

    if len(official_intents) != 77:
        raise ValueError(
            str(intent_map_path)
            + ": expected 77 intents, found "
            + str(len(official_intents))
        )

    combined = []
    reserved_ids = set()
    for row in banking:
        intent = row["intent"]
        if intent not in official_intents:
            raise ValueError("Unexpected banking intent: " + intent)
        if row["queue"] != official_intents[intent]:
            raise ValueError(
                "Intent/queue mismatch for "
                + row["id"]
                + ": "
                + intent
                + " -> "
                + row["queue"]
            )

        combined.append({
            "id": row["id"],
            "text": row["text"],
            "queue": row["queue"],
            "intent": intent,
        })
        reserved_ids.add(row["id"])

    position = 1
    for row in oos:
        if row["queue"] != OUT_OF_SCOPE:
            raise ValueError(
                "Unexpected OOS training queue at row "
                + str(position)
                + ": "
                + row["queue"]
            )

        generated_id = "OOS-T-" + str(position).zfill(4)
        if generated_id in reserved_ids:
            raise ValueError("Generated OOS ID collision: " + generated_id)

        combined.append({
            "id": generated_id,
            "text": row["text"],
            "queue": OUT_OF_SCOPE,
            "intent": OUT_OF_SCOPE,
        })
        position = position + 1

    if len(combined) != 8106:
        raise ValueError(
            "Combined training data must contain 8106 rows, found "
            + str(len(combined))
        )

    labels = []
    for row in combined:
        if row["intent"] not in labels:
            labels.append(row["intent"])
    labels.sort()

    if len(labels) != 78:
        raise ValueError(
            "Expected 78 training classes, found " + str(len(labels))
        )
    if OUT_OF_SCOPE not in labels:
        raise ValueError("OUT_OF_SCOPE class is missing")

    label_to_index = {}
    index_to_label = {}
    for index in range(len(labels)):
        label = labels[index]
        label_to_index[label] = index
        index_to_label[str(index)] = label

    normalized_counts = Counter()
    for row in combined:
        normalized_counts[normalize_text(row["text"])] += 1

    normalized_duplicates = 0
    for text in normalized_counts:
        if normalized_counts[text] > 1:
            normalized_duplicates += normalized_counts[text] - 1

    intent_counts = Counter()
    for row in combined:
        intent_counts[row["intent"]] += 1

    audit = {
        "source": {
            "train_path": str(train_path),
            "oos_train_path": str(oos_path),
            "intent_map_path": str(intent_map_path),
            "train_sha256": sha256_file(train_path),
            "oos_train_sha256": sha256_file(oos_path),
        },
        "counts": {
            "banking_train": len(banking),
            "oos_train": len(oos),
            "combined_train": len(combined),
            "classes": len(labels),
            "normalized_duplicate_extra_rows": normalized_duplicates,
        },
        "labels": {
            "label_to_index": label_to_index,
            "index_to_label": index_to_label,
            "intent_counts": dict(sorted(intent_counts.items())),
        },
        "leakage": {
            "frozen_test_read": False,
            "note": "Frozen test is excluded from model development.",
        },
        "protection": {
            "canonical_files_modified": False,
            "oos_validation_added_to_training": False,
        },
    }
    return combined, label_to_index, audit


def write_outputs(
    combined,
    label_to_index,
    audit,
    train_output=DERIVED_TRAIN_PATH,
    label_output=LABEL_MAP_PATH,
    audit_output=DATA_AUDIT_PATH,
):
    train_output = Path(train_output)
    label_output = Path(label_output)
    audit_output = Path(audit_output)

    train_output.parent.mkdir(parents=True, exist_ok=True)
    f = open(train_output, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
    writer.writeheader()
    writer.writerows(combined)
    f.close()

    index_to_label = {}
    for label in label_to_index:
        index = label_to_index[label]
        index_to_label[str(index)] = label

    mapping = {
        "label_to_index": label_to_index,
        "index_to_label": index_to_label,
    }

    f = open(label_output, "w", encoding="utf-8")
    f.write(json.dumps(mapping, indent=2, sort_keys=True) + "\n")
    f.close()

    f = open(audit_output, "w", encoding="utf-8")
    f.write(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    f.close()


def main():
    parser = argparse.ArgumentParser(
        description="Build the owner-controlled 78-class neural training dataset."
    )
    parser.add_argument("--train", default=TRAIN_SPLIT_PATH)
    parser.add_argument("--oos-train", default=OOS_TRAIN_PATH)
    parser.add_argument("--intent-map", default=INTENT_MAP_PATH)
    args = parser.parse_args()

    try:
        combined, label_to_index, audit = prepare_dataset(
            args.train,
            args.oos_train,
            args.intent_map,
        )
        write_outputs(combined, label_to_index, audit)
    except (ValueError, OSError) as error:
        print("STOP: " + str(error), file=sys.stderr)
        return 1

    print("Wrote " + str(len(combined)) + " training rows to " + str(DERIVED_TRAIN_PATH))
    print("Wrote 78-class mapping to " + str(LABEL_MAP_PATH))
    print("Wrote audit to " + str(DATA_AUDIT_PATH))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
