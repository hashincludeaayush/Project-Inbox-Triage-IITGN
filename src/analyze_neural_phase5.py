"""
Phase 5: inspect Mean Embedding validation routing misroutes.

This script does not retrain or fine-tune the model. It creates an explicit
no-intervention before/after control because no narrow, evidence-supported
inference change is justified by the available 21 queue-level misroutes.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
VAL_PATH = ROOT_DIR / "data" / "splits" / "val.csv"
INTENT_MAP_PATH = ROOT_DIR / "client" / "intent_to_queue.csv"
PROBABILITY_PATH = (
    ROOT_DIR
    / "results"
    / "neural"
    / "phase3"
    / "mean_embedding"
    / "validation_probabilities.csv"
)
ORIGINAL_PREDICTION_PATH = (
    ROOT_DIR
    / "results"
    / "val"
    / "mean_embedding_predictions.csv"
)
ERROR_SHEET_PATH = ROOT_DIR / "docs" / "ERROR_SHEET.csv"
BEFORE_PREDICTION_PATH = ROOT_DIR / "results" / "val" / "phase5_before_predictions.csv"
AFTER_PREDICTION_PATH = ROOT_DIR / "results" / "val" / "phase5_after_predictions.csv"
BEFORE_SCORE_PATH = ROOT_DIR / "results" / "val" / "phase5_before_scores.json"
AFTER_SCORE_PATH = ROOT_DIR / "results" / "val" / "phase5_after_scores.json"
COMPARISON_PATH = ROOT_DIR / "results" / "val" / "phase5_comparison.csv"
ERROR_SUMMARY_PATH = ROOT_DIR / "results" / "val" / "phase5_error_summary.csv"
R5_AUDIT_PATH = ROOT_DIR / "results" / "val" / "phase5_r5_audit.md"
DIAGNOSTIC_COUNTS_PATH = ROOT_DIR / "results" / "val" / "phase5_diagnostic_counts.csv"

SELECTED_THRESHOLD = 0.80
OUT_OF_SCOPE = "OUT_OF_SCOPE"
HUMAN = "HUMAN"


CAUSES = {
    "B77-00645": (
        "two_queues",
        "The message mentions a debit fee, which could reasonably concern charges or suspicious-card activity.",
        "Ordinary cross-queue confusion. No fraud wording is explicit.",
        "The text and queue mismatch indicate semantic overlap, not a model-specific fraud signal.",
    ),
    "B77-00920": (
        "two_queues",
        "Currency availability is an in-scope question but the word 'currencies' overlaps card-support and charge/FX intents.",
        "Ordinary cross-queue confusion.",
        "The text is genuine and no narrow high-precision rule is demonstrated.",
    ),
    "B77-02915": (
        "two_queues",
        "Currency and card handling are both relevant to this short question.",
        "Ordinary cross-queue confusion.",
        "This ambiguity may require human context, but no single reliable rule is supported.",
    ),
    "B77-03345": (
        "two_queues",
        "The message involves sending money and waiting to receive it, overlapping top-up and transfer concepts.",
        "Ordinary cross-queue confusion.",
        "Multiple banking concepts are present, but no recurring rule is demonstrated.",
    ),
    "B77-03758": (
        "other",
        "Updating a phone number is a personal-details/account request, but the model assigned a high-confidence FRAUD route.",
        "Ordinary cross-queue confusion with no explicit fraud wording.",
        "There is no evidence for a safe fraud-rule intervention.",
    ),
    "B77-07943": (
        "two_queues",
        "Adding money to an account overlaps top-up and bank-transfer concepts.",
        "Ordinary cross-queue confusion.",
        "No narrow routing rule is consistently supported by the available examples.",
    ),
    "B77-08097": (
        "two_queues",
        "A card purchase-fee question overlaps physical-card and charge topics.",
        "Ordinary cross-queue confusion.",
        "No recurring unique phrase establishes a change.",
    ),
    "B77-08786": (
        "fraud_signal_missed",
        "The message reports a cash withdrawal that the customer did not make, which may indicate possible fraud.",
        "High business significance: possible fraud was routed to CASH instead of FRAUD.",
        "A fraud rule would need a narrowly scoped pattern with evidence from this one example before implementation.",
    ),
    "B77-09144": (
        "two_queues",
        "Topping up overlaps both TOPUPS and CHARGES.",
        "Ordinary cross-queue confusion.",
        "The phrase 'topping up' alone does not justify a global routing rule.",
    ),
    "B77-09387": (
        "two_queues",
        "The message combines an ATM cash-withdrawal fee and a CHARGES intent.",
        "Ordinary cross-queue confusion.",
        "Cash-withdrawal and charge concepts overlap but no cost-effective intervention is demonstrated.",
    ),
    "B77-09891": (
        "two_queues",
        "Card mailing and country availability overlap CARDS and ACCOUNT support.",
        "Ordinary cross-queue confusion.",
        "No one change reliably separates both country-support examples.",
    ),
    "B77-09961": (
        "two_queues",
        "Card availability in the United States overlaps country support and card information.",
        "Ordinary cross-queue confusion.",
        "Both country-support examples suggest a broader classification issue, not a safe narrow rule.",
    ),
}


def load_inputs():
    gold = pd.read_csv(VAL_PATH, dtype=str, keep_default_na=False)
    predictions = pd.read_csv(
        ORIGINAL_PREDICTION_PATH,
        dtype=str,
        keep_default_na=False,
    )
    probabilities = pd.read_csv(
        PROBABILITY_PATH,
        dtype=str,
        keep_default_na=False,
    )

    if len(gold) != 2095:
        raise ValueError("Validation must contain 2095 rows.")
    if gold["id"].duplicated().any():
        raise ValueError("Duplicate validation gold IDs.")
    if predictions["id"].duplicated().any():
        raise ValueError("Duplicate validation prediction IDs.")

    gold_ids = set(gold["id"].tolist())
    prediction_ids = set(predictions["id"].tolist())
    if gold_ids != prediction_ids:
        missing = sorted(gold_ids - prediction_ids)
        extra = sorted(prediction_ids - gold_ids)
        raise ValueError(
            "Prediction ID mismatch. Missing="
            + str(len(missing))
            + " extra="
            + str(len(extra))
        )

    intent_map = pd.read_csv(
        INTENT_MAP_PATH,
        dtype=str,
        keep_default_na=False,
    )
    map_dict = {}
    for position in range(len(intent_map)):
        intent = intent_map.iloc[position]["intent"]
        queue = intent_map.iloc[position]["queue"]
        map_dict[intent] = queue

    return gold, predictions, probabilities, map_dict


def find_predicted_intent(probability_row, probability_columns):
    predicted_intent = None
    predicted_value = -1.0
    for intent in probability_columns:
        value = float(probability_row[intent])
        if value > predicted_value:
            predicted_value = value
            predicted_intent = intent
    return predicted_intent


def create_error_sheet():
    gold, predictions, probabilities, map_dict = load_inputs()

    gold_join = gold.rename(columns={"queue": "queue_gold"})
    prediction_join = predictions.rename(columns={"queue": "queue_pred"})
    joined = gold_join.merge(
        prediction_join,
        on="id",
        how="left",
        validate="one_to_one",
    )

    misroutes = []
    for position in range(len(joined)):
        row = joined.iloc[position]
        gold_queue = str(row["queue_gold"])
        predicted_queue = str(row["queue_pred"])
        if predicted_queue == HUMAN:
            continue
        if gold_queue != predicted_queue:
            misroutes.append(row)

    if len(misroutes) != 21:
        raise ValueError(
            "Expected 21 genuine official routing misroutes, found "
            + str(len(misroutes))
        )

    probability_columns = []
    excluded_columns = [
        "id",
        "text",
        "queue",
        "intent",
        "queue_gold",
        "queue_pred",
        "confidence",
        "FRAUD",
        "CARDS",
        "CHARGES",
        "TRANSFERS",
        "TOPUPS",
        "ACCOUNT",
        "CASH",
        "OUT_OF_SCOPE",
    ]
    for column in probabilities.columns:
        if column not in excluded_columns:
            probability_columns.append(column)

    label_mapping_path = (
        ROOT_DIR
        / "data"
        / "neural"
        / "label_mapping.json"
    )
    f = open(label_mapping_path, "r", encoding="utf-8")
    label_mapping = json.load(f)
    f.close()

    probability_columns = []
    for index in range(78):
        index_text = str(index)
        if index_text in label_mapping["index_to_label"]:
            probability_columns.append(
                label_mapping["index_to_label"][index_text]
            )

    probability_by_id = {}
    for position in range(len(probabilities)):
        probability_row = probabilities.iloc[position]
        probability_by_id[str(probability_row["id"])] = probability_row

    same_queue_count = 0
    for position in range(len(joined)):
        row = joined.iloc[position]
        message_id = str(row["id"])
        gold_intent = str(row["intent"])
        if gold_intent == "out_of_scope":
            gold_intent = OUT_OF_SCOPE

        probability_row = probability_by_id[message_id]
        predicted_intent = find_predicted_intent(
            probability_row,
            probability_columns,
        )
        predicted_queue = str(row["queue_pred"])

        if gold_intent == OUT_OF_SCOPE:
            gold_queue = OUT_OF_SCOPE
        else:
            gold_queue = map_dict.get(gold_intent)

        if (
            predicted_intent != gold_intent
            and predicted_queue != HUMAN
            and predicted_queue == gold_queue
        ):
            same_queue_count = same_queue_count + 1

    misroutes.sort(key=lambda row: float(row["confidence"]), reverse=True)

    sheet_rows = []
    cause_counts = {}
    fraud_related_count = 0
    cross_queue_count = 0
    oos_count = 0

    for row in misroutes:
        message_id = str(row["id"])
        gold_intent = str(row["intent"])
        gold_queue = str(row["queue_gold"])
        predicted_queue = str(row["queue_pred"])
        confidence = float(row["confidence"])

        probability_row = probability_by_id[message_id]
        predicted_intent = find_predicted_intent(
            probability_row,
            probability_columns,
        )

        if message_id.startswith("OOS-V-"):
            cause_tag = "oos_as_banking"
            error_type = "oos_as_banking"
            cause_explanation = (
                "The message is outside the Banking77 scope and was treated "
                "as an in-scope queue."
            )
            business_impact = (
                "Out-of-scope auto-routing: avoidable queue capacity cost "
                "and irrelevant handling."
            )
            proposed_relevance = (
                "No narrow OOS keyword rule is supported; the 9 examples are "
                "diverse and have high queue confidence."
            )
            is_fraud_related = "no"
            oos_count = oos_count + 1
        else:
            cause_tag = CAUSES[message_id][0]
            if cause_tag == "fraud_signal_missed":
                error_type = "fraud_wrong_queue"
            else:
                error_type = "queue_misroute"
            cause_explanation = CAUSES[message_id][1]
            business_impact = CAUSES[message_id][2]
            proposed_relevance = CAUSES[message_id][3]
            if gold_queue == "FRAUD" or cause_tag == "fraud_signal_missed":
                is_fraud_related = "yes"
                fraud_related_count = fraud_related_count + 1
            else:
                is_fraud_related = "no"

            if gold_queue != predicted_queue:
                cross_queue_count = cross_queue_count + 1

        if cause_tag not in cause_counts:
            cause_counts[cause_tag] = 0
        cause_counts[cause_tag] = cause_counts[cause_tag] + 1

        sheet_rows.append({
            "message_id": message_id,
            "message_text": str(row["text"]),
            "gold_intent": gold_intent,
            "gold_queue": gold_queue,
            "predicted_intent": predicted_intent,
            "predicted_queue": predicted_queue,
            "queue_confidence": format(confidence, ".6f"),
            "is_auto_routed": "yes",
            "error_type": error_type,
            "is_fraud_related": is_fraud_related,
            "error_cause": cause_tag,
            "cause_explanation": cause_explanation,
            "business_impact": business_impact,
            "proposed_change_relevance": proposed_relevance,
            "reviewer": "Pending peer review",
            "cause_tag": cause_tag,
            "note": cause_explanation,
        })

    ERROR_SHEET_PATH.parent.mkdir(parents=True, exist_ok=True)
    sheet_columns = [
        "message_id",
        "message_text",
        "gold_intent",
        "gold_queue",
        "predicted_intent",
        "predicted_queue",
        "queue_confidence",
        "is_auto_routed",
        "error_type",
        "is_fraud_related",
        "error_cause",
        "cause_explanation",
        "business_impact",
        "proposed_change_relevance",
        "cause_tag",
        "note",
        "reviewer",
    ]
    f = open(ERROR_SHEET_PATH, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=sheet_columns)
    writer.writeheader()
    writer.writerows(sheet_rows)
    f.close()

    summary_rows = []
    for cause_tag in sorted(cause_counts):
        count = cause_counts[cause_tag]
        summary_rows.append({
            "metric": cause_tag,
            "count": count,
            "percentage": count * 100.0 / len(sheet_rows),
        })
    summary_rows.append({
        "metric": "fraud_related_errors",
        "count": fraud_related_count,
        "percentage": fraud_related_count * 100.0 / len(sheet_rows),
    })
    summary_rows.append({
        "metric": "cross_queue_errors",
        "count": cross_queue_count,
        "percentage": cross_queue_count * 100.0 / len(sheet_rows),
    })
    summary_rows.append({
        "metric": "same_queue_intent_confusions",
        "count": same_queue_count,
        "percentage": same_queue_count * 100.0 / len(joined),
    })
    summary_rows.append({
        "metric": "oos_errors",
        "count": oos_count,
        "percentage": oos_count * 100.0 / len(sheet_rows),
    })

    pd.DataFrame(summary_rows).to_csv(
        ERROR_SUMMARY_PATH,
        index=False,
    )
    return len(sheet_rows), cause_counts, fraud_related_count


def create_diagnostic_counts():
    gold, predictions, probabilities, map_dict = load_inputs()

    gold = gold.rename(columns={"queue": "gold_queue"})
    predictions = predictions.rename(columns={"queue": "pred_queue"})
    joined = gold.merge(
        predictions,
        on="id",
        how="left",
        validate="one_to_one",
    )

    probability_by_id = {}
    for position in range(len(probabilities)):
        row = probabilities.iloc[position]
        probability_by_id[str(row["id"])] = row

    label_mapping_path = ROOT_DIR / "data" / "neural" / "label_mapping.json"
    f = open(label_mapping_path, "r", encoding="utf-8")
    label_mapping = json.load(f)
    f.close()

    intent_columns = []
    for index in range(78):
        intent_columns.append(
            label_mapping["index_to_label"][str(index)]
        )

    intent_correct = 0
    intent_wrong = 0
    queue_correct_auto = 0
    queue_wrong_auto = 0
    human_count = 0
    oos_total = 0
    oos_auto = 0
    fraud_total = 0
    fraud_wrong = 0
    intent_only_same_queue = 0

    for position in range(len(joined)):
        row = joined.iloc[position]
        gold_intent = str(row["intent"])
        if gold_intent == "out_of_scope":
            gold_intent = OUT_OF_SCOPE
            oos_total = oos_total + 1

        probability_row = probability_by_id[str(row["id"])]
        pred_intent = find_predicted_intent(
            probability_row,
            intent_columns,
        )

        if pred_intent == gold_intent:
            intent_correct = intent_correct + 1
        else:
            intent_wrong = intent_wrong + 1

        if gold_intent == "FRAUD" or row["gold_queue"] == "FRAUD":
            fraud_total = fraud_total + 1

        pred_queue = str(row["pred_queue"])
        if gold_intent == OUT_OF_SCOPE:
            gold_queue = OUT_OF_SCOPE
        else:
            gold_queue = map_dict[gold_intent]

        if pred_queue == HUMAN:
            human_count = human_count + 1
        else:
            if pred_queue == gold_queue:
                queue_correct_auto = queue_correct_auto + 1
            else:
                queue_wrong_auto = queue_wrong_auto + 1
                if gold_queue == OUT_OF_SCOPE:
                    oos_auto = oos_auto + 1
                if gold_queue == "FRAUD" and pred_queue != "FRAUD":
                    fraud_wrong = fraud_wrong + 1

        if (
            pred_intent != gold_intent
            and pred_queue != HUMAN
            and pred_queue == gold_queue
        ):
            intent_only_same_queue = intent_only_same_queue + 1

    if fraud_total != 159:
        raise ValueError(
            "Expected 159 fraud validation rows, found "
            + str(fraud_total)
        )

    count_rows = [
        ("total_validation_messages", len(joined)),
        ("correct_intent_predictions", intent_correct),
        ("incorrect_intent_predictions", intent_wrong),
        ("correct_queue_auto_predictions", queue_correct_auto),
        ("incorrect_queue_auto_predictions", queue_wrong_auto),
        ("human_decisions", human_count),
        ("oos_messages", oos_total),
        ("oos_auto_routed", oos_auto),
        ("fraud_messages", fraud_total),
        ("fraud_wrong_queue", fraud_wrong),
        ("intent_only_errors_with_correct_queue", intent_only_same_queue),
    ]
    count_frame = pd.DataFrame(count_rows, columns=["metric", "count"])
    count_frame.to_csv(DIAGNOSTIC_COUNTS_PATH, index=False)

    audit_text = (
        "# Phase 5 R5 Investigation Audit\n\n"
        "## Project brief interpretation\n\n"
        "The repository's exact R5 convention is: validation misroutes are "
        "auto-routed messages whose predicted queue differs from the gold "
        "queue. This is stated in docs/ERROR_TAGS.md and in the staged "
        "read-and-tag requirement. Intent-level errors are separate diagnostic "
        "classification errors. A HUMAN prediction is not an incorrect queue "
        "assignment; an OOS message auto-routed to a banking queue is both an "
        "OOS routing error and an overall routing misroute.\n\n"
        "The C2_W10_Build3_Project_Brief.pdf was not present in the repository "
        "workspace, so the repository's copied brief conventions are the "
        "available source of truth for this implementation.\n\n"
        "## Error count reconciliation\n\n"
        "| Metric | Count |\n"
        "|---|---:|\n"
        "| Total validation messages | "
        + str(len(joined))
        + " |\n"
        "| Correct intent predictions | "
        + str(intent_correct)
        + " |\n"
        "| Incorrect intent predictions | "
        + str(intent_wrong)
        + " |\n"
        "| Correctly routed auto predictions | "
        + str(queue_correct_auto)
        + " |\n"
        "| Queue-level misroutes | "
        + str(queue_wrong_auto)
        + " |\n"
        "| HUMAN decisions | "
        + str(human_count)
        + " |\n"
        "| OOS messages | "
        + str(oos_total)
        + " |\n"
        "| OOS messages auto-routed | "
        + str(oos_auto)
        + " |\n"
        "| Fraud wrong-queue routes | "
        + str(fraud_wrong)
        + " |\n"
        "| Intent-only errors with correct auto queue | "
        + str(intent_only_same_queue)
        + " |\n\n"
        "## 30-example verdict\n\n"
        "Thirty intent-level errors are available: 350 distinct messages have "
        "an incorrect argmax intent. This can be used for a broader intent "
        "diagnostic study, but it is not the same result as 30 queue-level "
        "misroutes. Under the repository's supported R5 definition, only 21 "
        "distinct queue-level misroutes are available. Therefore 30 valid "
        "R5 misroutes cannot be established and the existing sheet should "
        "not be padded or duplicated.\n\n"
        "R5 verdict: PARTIALLY COMPLETE — all available queue-level misroutes "
        "were read and the no-change decision was evaluated, but the 30-row "
        "requirement cannot be fulfilled from the approved validation set."
    )
    f = open(R5_AUDIT_PATH, "w", encoding="utf-8")
    f.write(audit_text + "\n")
    f.close()

    return intent_correct, intent_wrong, queue_wrong_auto


def copy_predictions_without_change():
    original = pd.read_csv(
        ORIGINAL_PREDICTION_PATH,
        dtype=str,
        keep_default_na=False,
    )
    original.to_csv(BEFORE_PREDICTION_PATH, index=False)
    original.to_csv(AFTER_PREDICTION_PATH, index=False)


def run_official_scorer(prediction_path, score_output_path):
    command = [
        sys.executable,
        str(ROOT_DIR / "client" / "accept.py"),
        "score",
        "--gold",
        str(VAL_PATH.relative_to(ROOT_DIR)),
        "--pred",
        str(prediction_path.relative_to(ROOT_DIR)),
        "--out",
        str(score_output_path.relative_to(ROOT_DIR)),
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
            "Official scorer failed for "
            + str(prediction_path)
        )


def compare_before_after():
    f = open(BEFORE_SCORE_PATH, "r", encoding="utf-8")
    before = json.load(f)
    f.close()

    f = open(AFTER_SCORE_PATH, "r", encoding="utf-8")
    after = json.load(f)
    f.close()

    keys = [
        "fraud_missed",
        "oos_auto",
        "mis",
        "auto",
        "cost",
    ]
    comparison_rows = []
    for key in keys:
        before_value = before[key]
        after_value = after[key]
        comparison_rows.append({
            "metric": key,
            "before": before_value,
            "after": after_value,
            "absolute_change": after_value - before_value,
        })

    pd.DataFrame(comparison_rows).to_csv(
        COMPARISON_PATH,
        index=False,
    )
    return before, after


def main():
    error_count, cause_counts, fraud_count = create_error_sheet()
    intent_correct, intent_wrong, queue_wrong_auto = create_diagnostic_counts()
    copy_predictions_without_change()

    run_official_scorer(
        BEFORE_PREDICTION_PATH,
        BEFORE_SCORE_PATH,
    )
    run_official_scorer(
        AFTER_PREDICTION_PATH,
        AFTER_SCORE_PATH,
    )
    before, after = compare_before_after()

    print("Genuine routing misroutes inspected:", error_count)
    print("Mandatory 30-example sheet satisfied: no")
    print("Intent predictions correct:", intent_correct)
    print("Intent predictions incorrect:", intent_wrong)
    print("Queue-level misroutes:", queue_wrong_auto)
    print("Cause counts:", cause_counts)
    print("Before and after scorer metrics unchanged")
    print("Before score:", before["fraud_missed"], before["oos_auto"],
          before["mis"], before["auto"], before["cost"])
    print("After score:", after["fraud_missed"], after["oos_auto"],
          after["mis"], after["auto"], after["cost"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
