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


def normalize_text(text: str) -> str:
    """Lowercase, replace non-alphanumerics with spaces, and collapse whitespace."""
    cleaned = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def load_rules(rules_path: Path) -> list[tuple[str, list[re.Pattern]]]:
    """Load ordered (queue, compiled_patterns) rules from client/keyword_rules.csv."""
    if not rules_path.exists():
        sys.exit(f"STOP: Rules file not found at {rules_path}")

    rules: list[tuple[str, list[re.Pattern]]] = []
    with open(rules_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "queue" not in reader.fieldnames:
            sys.exit(f"STOP: {rules_path} must contain a 'queue' column.")

        # Support 'keywords', 'keyword', or 'pattern' column names
        kw_col = next(
            (c for c in ("keywords", "keyword", "pattern") if c in reader.fieldnames),
            None,
        )
        if kw_col is None:
            sys.exit(f"STOP: {rules_path} needs a 'keywords' or 'keyword' column.")

        for row in reader:
            queue = row["queue"].strip().upper()
            if queue not in ALLOWED_QUEUES:
                sys.exit(f"STOP: Invalid queue '{queue}' in {rules_path}.")

            # Split on '|' or ',' in case a single row lists multiple keywords
            raw_terms = re.split(r"[|,]", row[kw_col])
            patterns = []
            for term in raw_terms:
                norm_term = normalize_text(term)
                if norm_term:
                    # Word-boundary match prevents partial-word false positives
                    patterns.append(re.compile(rf"\b{re.escape(norm_term)}\b"))

            if patterns:
                rules.append((queue, patterns))

    return rules


def route_message(text: str, rules: list[tuple[str, list[re.Pattern]]]) -> str:
    """Return the queue of the first matching rule, or HUMAN if none match."""
    norm_msg = normalize_text(text)
    if not norm_msg:
        return FALLBACK_QUEUE

    for queue, patterns in rules:
        if any(pattern.search(norm_msg) for pattern in patterns):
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
    parser = argparse.ArgumentParser(description="Run deterministic keyword router.")
    parser.add_argument("--rules", type=Path, default=RULES_PATH, help="Path to keyword_rules.csv")
    parser.add_argument("--input", type=Path, default=VAL_SPLIT_PATH, help="Path to input CSV")
    parser.add_argument("--output", type=Path, default=VAL_PRED_PATH, help="Path to output CSV")
    args = parser.parse_args()

    run_router(args.rules, args.input, args.output)


if __name__ == "__main__":
    main()