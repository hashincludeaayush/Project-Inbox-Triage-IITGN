import argparse
import hashlib
import re
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd


SEED = 42
TRAIN_FRACTION = 0.20

ROOT = Path(__file__).resolve().parent.parent
TRAIN_INPUT = ROOT / "data" / "raw" / "banking77_train.csv"
OOS_VAL_INPUT = ROOT / "data" / "oos_val.csv"
INTENT_MAP_INPUT = ROOT / "client" / "intent_to_queue.csv"
TRAIN_OUTPUT = ROOT / "data" / "splits" / "train.csv"
VAL_OUTPUT = ROOT / "data" / "splits" / "val.csv"

ALLOWED_QUEUES = {
    "ACCOUNT",
    "CARDS",
    "CASH",
    "CHARGES",
    "FRAUD",
    "TOPUPS",
    "TRANSFERS",
}
OUTPUT_COLUMNS = ["id", "text", "queue", "intent"]


def normalise_text(text: str) -> str:
    """Return the same comparison text as client/accept.py."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def require_columns(frame: pd.DataFrame, required: Iterable[str], source: Path) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{source}: missing required columns: {', '.join(missing)}")


def require_no_missing(frame: pd.DataFrame, columns: Iterable[str], source: str) -> None:
    for column in columns:
        missing_count = int(frame[column].isna().sum())
        blank_count = int(frame[column].fillna("").astype(str).str.strip().eq("").sum())
        if missing_count or blank_count:
            raise ValueError(
                f"{source}: column '{column}' has {missing_count + blank_count} missing/blank values"
            )


def load_official_map(path: Path) -> pd.DataFrame:
    intent_map = pd.read_csv(path, dtype=str, keep_default_na=False)
    require_columns(intent_map, ["intent", "queue"], path)
    require_no_missing(intent_map, ["intent", "queue"], str(path))

    intent_map["intent"] = intent_map["intent"].str.strip()
    intent_map["queue"] = intent_map["queue"].str.strip()

    duplicate_intents = intent_map["intent"][intent_map["intent"].duplicated()].unique()
    if len(duplicate_intents):
        raise ValueError(
            "Official intent map has duplicate intents: "
            + ", ".join(sorted(duplicate_intents))
        )

    if intent_map["intent"].nunique() != 77:
        raise ValueError(
            f"Official intent map must contain exactly 77 unique intents; "
            f"found {intent_map['intent'].nunique()}"
        )

    invalid_queues = sorted(set(intent_map["queue"]) - ALLOWED_QUEUES)
    if invalid_queues:
        raise ValueError(
            "Official intent map has invalid queues: " + ", ".join(invalid_queues)
        )

    mapped_queue_count = intent_map["queue"].nunique()
    if mapped_queue_count != len(ALLOWED_QUEUES):
        raise ValueError(
            f"Official intent map must use all seven queues; found {mapped_queue_count}"
        )

    print(
        f"Official map validated: {intent_map['intent'].nunique()} intents "
        f"mapped to {mapped_queue_count} queues"
    )
    return intent_map


def load_banking77(path: Path, intent_map: pd.DataFrame) -> pd.DataFrame:
    banking = pd.read_csv(path, dtype=str, keep_default_na=False)
    require_columns(banking, ["text", "category"], path)
    require_no_missing(banking, ["text", "category"], str(path))

    banking["category"] = banking["category"].str.strip()
    banking["text"] = banking["text"].fillna("").astype(str)

    banking = banking.rename(columns={"category": "intent"})
    banking["id"] = [
        f"B77-{row_position:05d}"
        for row_position in range(1, len(banking) + 1)
    ]
    banking["source_position"] = range(1, len(banking) + 1)
    banking["normalised_text"] = banking["text"].map(normalise_text)

    banking = banking.merge(
        intent_map,
        how="left",
        on="intent",
        validate="many_to_one",
    )
    unmapped = sorted(banking.loc[banking["queue"].isna(), "intent"].unique())
    if unmapped:
        raise ValueError(
            "Banking77 intents with no official queue mapping: "
            + ", ".join(unmapped)
        )

    return banking


def load_oos_validation(path: Path) -> pd.DataFrame:
    oos = pd.read_csv(path, dtype=str, keep_default_na=False)
    require_columns(oos, ["text", "queue"], path)
    require_no_missing(oos, ["text", "queue"], str(path))

    oos["text"] = oos["text"].fillna("").astype(str)
    oos["queue"] = oos["queue"].str.strip()
    oos["intent"] = "out_of_scope"
    oos["id"] = [
        f"OOS-V-{row_position:04d}"
        for row_position in range(1, len(oos) + 1)
    ]

    invalid_queues = sorted(set(oos["queue"]) - {"OUT_OF_SCOPE"})
    if invalid_queues:
        raise ValueError(
            "OOS validation file has invalid queues: " + ", ".join(invalid_queues)
        )
    if len(oos) != 100:
        raise ValueError(f"OOS validation must contain 100 rows; found {len(oos)}")

    return oos


def audit_duplicates(banking: pd.DataFrame) -> pd.DataFrame:
    exact_text = (
        banking.groupby(["text"], dropna=False, sort=True)
        .size()
        .rename("row_count")
        .reset_index()
    )
    exact_duplicates = exact_text.loc[exact_text["row_count"] > 1]

    normalised_groups = banking.groupby(
        "normalised_text",
        dropna=False,
        sort=True,
    )
    normalised_counts = normalised_groups.size()
    duplicate_groups = normalised_counts.loc[normalised_counts > 1]

    intent_diversity = normalised_groups["intent"].nunique()
    conflicting_intent_groups = intent_diversity.loc[intent_diversity > 1]

    queue_diversity = normalised_groups["queue"].nunique()
    conflicting_queue_groups = queue_diversity.loc[queue_diversity > 1]

    same_intent_groups = 0
    for _, group in normalised_groups:
        if len(group) > 1 and group["intent"].nunique() == 1:
            same_intent_groups += 1

    print("\nDuplicate audit")
    print("-" * 60)
    print(f"Exact duplicate rows: {int(exact_duplicates['row_count'].sum() - len(exact_duplicates))}")
    print(f"Normalised duplicate groups: {len(duplicate_groups)}")
    print(f"Same-intent duplicate groups: {same_intent_groups}")
    print(f"Conflicting-intent groups: {len(conflicting_intent_groups)}")
    print(f"Conflicting-queue groups: {len(conflicting_queue_groups)}")

    conflicting_ids = set()
    if len(conflicting_intent_groups):
        print("\nConflicting-intent examples:")
        for normalised_text in conflicting_intent_groups.index:
            examples = banking.loc[
                banking["normalised_text"] == normalised_text,
                ["id", "text", "intent", "queue"],
            ].drop_duplicates()
            conflicting_ids.update(examples["id"].tolist())
            print(examples.to_string(index=False))
            print()

    if len(conflicting_queue_groups):
        print("\nConflicting-queue examples:")
        for normalised_text in conflicting_queue_groups.index:
            examples = banking.loc[
                banking["normalised_text"] == normalised_text,
                ["id", "text", "intent", "queue"],
            ].drop_duplicates()
            conflicting_ids.update(examples["id"].tolist())
            print(examples.to_string(index=False))
            print()

    approved_conflict_ids = {"B77-02003", "B77-03161"}
    if conflicting_ids != approved_conflict_ids:
        raise ValueError(
            "Unexpected conflicting records. DEC-002 approves exclusion only "
            f"of {sorted(approved_conflict_ids)}; found {sorted(conflicting_ids)}."
        )

    cleaned = banking.loc[~banking["id"].isin(approved_conflict_ids)].copy()
    print(
        "\nDEC-002 exclusions: "
        f"{len(approved_conflict_ids)} conflicting records excluded from modelling"
    )
    print(
        "Retained duplicate summary: "
        f"{same_intent_groups} same-intent normalized duplicate groups kept intact"
    )
    return cleaned


def stratify_by_intent(
    banking_groups: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    import random

    rng = random.Random(seed)
    train_ids = []
    val_ids = []
    underrepresented = []

    for intent, intent_groups in banking_groups.groupby("intent", sort=True):
        normalised_units = [
            unit.copy()
            for _, unit in intent_groups.groupby("normalised_text", sort=True)
        ]
        rng.shuffle(normalised_units)

        if len(normalised_units) == 0:
            raise ValueError(f"Intent '{intent}' has no independent message groups")
        if len(normalised_units) == 1:
            underrepresented.append(intent)
            train_ids.extend(normalised_units[0]["id"].tolist())
            continue

        target_val = max(1, round(len(normalised_units) * TRAIN_FRACTION))
        target_val = min(target_val, len(normalised_units) - 1)
        for unit in normalised_units[:target_val]:
            val_ids.extend(unit["id"].tolist())
        for unit in normalised_units[target_val:]:
            train_ids.extend(unit["id"].tolist())

    if underrepresented:
        print(
            "Intents with only one independent group (kept in train): "
            + ", ".join(sorted(underrepresented))
        )

    train = banking_groups[
        banking_groups["id"].isin(train_ids)
    ].copy()
    val = banking_groups[
        banking_groups["id"].isin(val_ids)
    ].copy()

    train["split"] = "train"
    val["split"] = "val"
    return train, val


def validate_integrity(
    train: pd.DataFrame,
    val: pd.DataFrame,
) -> None:
    train_output = train[OUTPUT_COLUMNS].copy()
    val_output = val[OUTPUT_COLUMNS].copy()

    for name, frame in [("train", train_output), ("validation", val_output)]:
        require_no_missing(frame, OUTPUT_COLUMNS, name)

        invalid_queues = sorted(set(frame["queue"]) - (ALLOWED_QUEUES | {"OUT_OF_SCOPE"}))
        if invalid_queues:
            raise ValueError(
                f"{name}: invalid queues: " + ", ".join(invalid_queues)
            )

    all_ids = pd.concat([train_output["id"], val_output["id"]], ignore_index=True)
    if all_ids.duplicated().any():
        duplicates = sorted(all_ids[all_ids.duplicated()].unique())
        raise ValueError(
            "Duplicate IDs across split files: " + ", ".join(duplicates)
        )

    train_text = set(train["normalised_text"].dropna())
    val_text = set(val["normalised_text"].dropna()) if "normalised_text" in val else set()
    if "normalised_text" in val:
        overlap = train_text & val_text
        if overlap:
            raise ValueError(
                f"Normalised text overlap between train and val: {len(overlap)} groups"
            )

    train_normalised = set(
        train_output["text"].map(normalise_text)
    )
    val_normalised = set(
        val_output["text"].map(normalise_text)
    )
    overlap = train_normalised & val_normalised
    if overlap:
        raise ValueError(
            f"Normalised text overlap between train and val: {len(overlap)} rows"
        )

    approved_conflict_ids = {"B77-02003", "B77-03161"}
    split_ids = set(train_output["id"]) | set(val_output["id"])
    excluded_present = approved_conflict_ids & split_ids
    if excluded_present:
        raise ValueError(
            "Approved conflicting records are present in modelling splits: "
            + ", ".join(sorted(excluded_present))
        )

    banking_train = train.loc[train["id"].str.startswith("B77-", na=False)].copy()
    banking_val = val.loc[val["id"].str.startswith("B77-", na=False)].copy()
    banking_train["integrity_split"] = "train"
    banking_val["integrity_split"] = "val"
    for _, group in pd.concat(
        [banking_train, banking_val],
        ignore_index=True,
    ).groupby(
        ["normalised_text", "intent"],
        sort=False,
    ):
        if group["integrity_split"].nunique() > 1:
            raise ValueError(
                "A normalized-text group was split across train and validation"
            )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_split(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[OUTPUT_COLUMNS].sort_values("id").to_csv(
        path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the fixed, leak-free Banking77 training and validation split."
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--train-input", type=Path, default=TRAIN_INPUT)
    parser.add_argument("--oos-val-input", type=Path, default=OOS_VAL_INPUT)
    parser.add_argument("--intent-map", type=Path, default=INTENT_MAP_INPUT)
    parser.add_argument("--train-output", type=Path, default=TRAIN_OUTPUT)
    parser.add_argument("--val-output", type=Path, default=VAL_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    intent_map = load_official_map(args.intent_map)
    banking = load_banking77(args.train_input, intent_map)

    if banking["intent"].nunique() != 77:
        raise ValueError(
            f"Banking77 input must contain all 77 intents; "
            f"found {banking['intent'].nunique()}"
        )

    banking_groups = audit_duplicates(banking)
    train, val_banking = stratify_by_intent(banking_groups, args.seed)

    oos_val = load_oos_validation(args.oos_val_input)
    oos_val["normalised_text"] = oos_val["text"].map(normalise_text)
    val = pd.concat([val_banking, oos_val], ignore_index=True)

    validate_integrity(train, val)
    write_split(args.train_output, train)
    write_split(args.val_output, val)

    print("\nSplit summary")
    print("-" * 60)
    print(f"Seed: {args.seed}")
    independent_units = banking_groups.groupby(
        ["normalised_text", "intent"],
        sort=True,
    ).ngroups
    print(f"Independent retained Banking77 groups: {independent_units}")
    print(f"Banking77 train rows: {len(train)}")
    print(f"Banking77 val rows: {len(val_banking)}")
    print(f"OOS val rows: {len(oos_val)}")
    print(f"Final val rows: {len(val)}")
    print(f"Train intent counts: {train['intent'].nunique()} of 77")
    print(f"Train output: {args.train_output}")
    print(f"Train SHA-256: {file_sha256(args.train_output)}")
    print(f"Val output: {args.val_output}")
    print(f"Val SHA-256: {file_sha256(args.val_output)}")
    print(
        "\nRun: python client/accept.py leaks "
        "--train data/splits/train.csv --val data/splits/val.csv"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        raise SystemExit(1)
