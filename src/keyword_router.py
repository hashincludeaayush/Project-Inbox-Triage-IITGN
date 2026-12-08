import argparse
import csv
import re
import sys
from pathlib import Path

from config import (
    ALLOWED_QUEUES,
    FALLBACK_QUEUE,
    RULES_PATH,
    VAL_PRED_PATH,
    VAL_SPLIT_PATH,
)


def prepare_text(text: str) -> str:
    """Lowercase and collapse whitespace without stripping regex-relevant characters."""
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def load_rules(rules_path: Path) -> list[tuple[str, re.Pattern]]:
    """Load ordered (queue, compiled_regex) rules from client/keyword_rules.csv."""
    if not rules_path.exists():
        sys.exit(f"STOP: Rules file not found at {rules_path}")

    rules: list[tuple[str, re.Pattern]] = []
    with open(rules_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "queue" not in reader.fieldnames:
            sys.exit(f"STOP: {rules_path} must contain a 'queue' column.")

        pattern_col = next(
            (c for c in ("pattern", "regex", "keywords", "keyword") if c in reader.fieldnames),
            None,
        )
        if pattern_col is None:
            sys.exit(f"STOP: {rules_path} needs a pattern/regex/keywords column.")

        for line_num, row in enumerate(reader, start=2):
            queue = row["queue"].strip().upper()
            if queue not in ALLOWED_QUEUES:
                sys.exit(f"STOP: Invalid queue '{queue}' on line {line_num} of {rules_path}.")

            raw_pattern = row[pattern_col].strip()
            if not raw_pattern:
                continue

            try:
                compiled = re.compile(raw_pattern, flags=re.IGNORECASE)
            except re.error as exc:
                sys.exit(f"STOP: Invalid regex on line {line_num} ({raw_pattern!r}): {exc}")

            rules.append((queue, compiled))

    return rules


def route_message(text: str, rules: list[tuple[str, re.Pattern]]) -> str:
    """Evaluate compiled regex rules in order; return first matching queue or HUMAN."""
    cleaned = prepare_text(text)
    if not cleaned:
        return FALLBACK_QUEUE

    for queue, pattern in rules:
        if pattern.search(cleaned):
            return queue

    return FALLBACK_QUEUE


def run_router(rules_path: Path, input_path: Path, output_path: Path) -> None:
    """Read input CSV (id,text), route every message, and save id,queue predictions."""
    if not input_path.exists():
        sys.exit(f"STOP: Input file not found at {input_path}")

    rules = load_rules(rules_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(input_path, mode="r", newline="", encoding="utf-8") as infile:
        reader = csv.DictReader(infile)
        if not reader.fieldnames or not {"id", "text"}.issubset(reader.fieldnames):
            sys.exit(f"STOP: {input_path} must contain 'id' and 'text' columns.")

        predictions = [
            {"id": row["id"].strip(), "queue": route_message(row["text"], rules)}
            for row in reader
        ]

    with open(output_path, mode="w", newline="", encoding="utf-8") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=["id", "queue"])
        writer.writeheader()
        writer.writerows(predictions)

    print(f"Wrote {len(predictions)} predictions to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic regex keyword router.")
    parser.add_argument("--rules", type=Path, default=RULES_PATH, help="Path to keyword_rules.csv")
    parser.add_argument("--input", type=Path, default=VAL_SPLIT_PATH, help="Path to input CSV")
    parser.add_argument("--output", type=Path, default=VAL_PRED_PATH, help="Path to output CSV")
    args = parser.parse_args()

    run_router(args.rules, args.input, args.output)


if __name__ == "__main__":
    main()