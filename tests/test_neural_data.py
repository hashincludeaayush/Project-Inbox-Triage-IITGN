import unittest
from pathlib import Path
import json
import hashlib

import pandas as pd
import torch
import torch.nn as nn

from src.neural import BiLSTMClassifier
from src.neural import MeanEmbeddingNet
from src.neural import OUT_OF_SCOPE
from src.neural import HUMAN
from src.neural import aggregate_queue_probabilities
from src.neural import route_from_probabilities
from src.neural import check_training_data_ids
from src.neural import check_validation_data_ids
from src.neural import check_train_validation_overlap
from src.prepare_neural_data import prepare_dataset
from src.neural_config import MAX_EPOCHS
from src.neural_config import PATIENCE
from src.neural_config import DROPOUT
from src.evaluate_neural_phase3 import evaluate_thresholds
from src.evaluate_neural_phase3 import choose_operating_point


class NeuralDataPreparationTests(unittest.TestCase):
    def test_approved_sources_build_8106_rows_and_78_classes(self):
        combined, label_to_index, audit = prepare_dataset()

        self.assertEqual(len(combined), 8106)
        self.assertEqual(len(label_to_index), 78)
        self.assertIn("OUT_OF_SCOPE", label_to_index)
        self.assertEqual(audit["counts"]["banking_train"], 8006)
        self.assertEqual(audit["counts"]["oos_train"], 100)
        self.assertFalse(audit["leakage"]["frozen_test_read"])
        self.assertFalse(audit["protection"]["oos_validation_added_to_training"])

    def test_oos_ids_are_unique_and_collide_free(self):
        combined, _, _ = prepare_dataset()
        ids = [row["id"] for row in combined]

        self.assertEqual(len(ids), len(set(ids)))
        oos_ids = [row["id"] for row in combined if row["intent"] == "OUT_OF_SCOPE"]
        self.assertEqual(len(oos_ids), 100)
        self.assertTrue(all(row_id.startswith("OOS-T-") for row_id in oos_ids))


class NeuralPhaseOneTests(unittest.TestCase):
    def test_phase2_configuration(self):
        self.assertEqual(MAX_EPOCHS, 20)
        self.assertEqual(PATIENCE, 3)
        self.assertEqual(DROPOUT, 0.2)

    def test_mean_embedding_forward_shape(self):
        model = MeanEmbeddingNet(
            vocab_size=100,
            num_classes=78,
            embedding_dim=16,
        )
        encoded = torch.tensor([
            [1, 2, 3, 0, 0],
            [4, 5, 0, 0, 0],
        ])
        logits = model(encoded)
        self.assertEqual(tuple(logits.shape), (2, 78))

    def test_bilstm_forward_shape_and_padding(self):
        model = BiLSTMClassifier(
            vocab_size=100,
            num_classes=78,
            embedding_dim=16,
            hidden_dim=8,
        )
        encoded = torch.tensor([
            [1, 2, 3, 0, 0],
            [4, 5, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ])
        logits = model(encoded)
        self.assertEqual(tuple(logits.shape), (3, 78))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_mean_embedding_backward_pass(self):
        model = MeanEmbeddingNet(100, 78, 16)
        encoded = torch.tensor([[1, 2, 0], [3, 4, 5]])
        targets = torch.tensor([0, 77])
        logits = model(encoded)
        loss = nn.CrossEntropyLoss()(logits, targets)
        loss.backward()

        has_gradients = False
        for parameter in model.parameters():
            if parameter.grad is not None:
                has_gradients = True
                break
        self.assertTrue(has_gradients)

    def test_bilstm_backward_pass(self):
        model = BiLSTMClassifier(100, 78, 16, 8)
        encoded = torch.tensor([[1, 2, 0], [3, 4, 5]])
        targets = torch.tensor([0, 77])
        logits = model(encoded)
        loss = nn.CrossEntropyLoss()(logits, targets)
        loss.backward()

        has_gradients = False
        for parameter in model.parameters():
            if parameter.grad is not None:
                has_gradients = True
                break
        self.assertTrue(has_gradients)

    def test_queue_probability_aggregation(self):
        probabilities = [0.31, 0.28, 0.17, 0.09, 0.15, 0.0]
        label_to_index = {
            "cash_withdrawal_charge": 0,
            "card_payment_not_recognised": 1,
            "cash_withdrawal_not_recognised": 2,
            "card_swallowed": 3,
            "balance_not_updated": 4,
            OUT_OF_SCOPE: 5,
        }
        intent_to_queue = {
            "cash_withdrawal_charge": "CHARGES",
            "card_payment_not_recognised": "FRAUD",
            "cash_withdrawal_not_recognised": "FRAUD",
            "card_swallowed": "FRAUD",
            "balance_not_updated": "ACCOUNT",
        }

        queue_probabilities = aggregate_queue_probabilities(
            probabilities,
            label_to_index,
            intent_to_queue,
        )
        self.assertAlmostEqual(queue_probabilities["CHARGES"], 0.31)
        self.assertAlmostEqual(queue_probabilities["FRAUD"], 0.54)

        queue, confidence = route_from_probabilities(
            probabilities,
            label_to_index,
            intent_to_queue,
            0.20,
        )
        self.assertEqual(queue, "FRAUD")
        self.assertAlmostEqual(confidence, 0.54)

    def test_oos_and_below_threshold_routing(self):
        probabilities = [0.20, 0.10, 0.60]
        label_to_index = {
            "cash_withdrawal_charge": 0,
            "balance_not_updated": 1,
            OUT_OF_SCOPE: 2,
        }
        intent_to_queue = {
            "cash_withdrawal_charge": "CHARGES",
            "balance_not_updated": "ACCOUNT",
        }

        queue, confidence = route_from_probabilities(
            probabilities,
            label_to_index,
            intent_to_queue,
            0.50,
        )
        self.assertEqual(queue, HUMAN)
        self.assertAlmostEqual(confidence, 0.60)

        probabilities = [0.30, 0.20, 0.10]
        queue, confidence = route_from_probabilities(
            probabilities,
            label_to_index,
            intent_to_queue,
            0.50,
        )
        self.assertEqual(queue, HUMAN)
        self.assertAlmostEqual(confidence, 0.30)

    def test_duplicate_and_overlap_id_checks(self):
        training_duplicate = pd.DataFrame({
            "id": ["B77-00001", "B77-00001"],
        })
        with self.assertRaises(ValueError) as context:
            check_training_data_ids(training_duplicate)
        self.assertIn("Duplicate training IDs", str(context.exception))

        training = pd.DataFrame({
            "id": ["B77-00001", "OOS-T-0001"],
        })
        check_training_data_ids(training)

        validation_duplicate = pd.DataFrame({
            "id": ["B77-00002", "B77-00002"],
        })
        with self.assertRaises(ValueError) as context:
            check_validation_data_ids(validation_duplicate)
        self.assertIn("Duplicate validation IDs", str(context.exception))

        validation = pd.DataFrame({
            "id": ["B77-00002"],
        })
        overlap_training = pd.DataFrame({
            "id": ["B77-00002"],
        })
        with self.assertRaises(ValueError) as context:
            check_train_validation_overlap(overlap_training, validation)
        self.assertIn("Train-validation ID overlap", str(context.exception))

        collision_training = pd.DataFrame({
            "id": ["OOS-T-0001", "OOS-T-0001"],
        })
        with self.assertRaises(ValueError):
            check_training_data_ids(collision_training)

    def test_phase4_prediction_integrity(self):
        root = Path(__file__).resolve().parent.parent
        val = pd.read_csv(root / "data" / "splits" / "val.csv", dtype=str)
        val_ids = set(val["id"].tolist())

        for architecture in ["mean_embedding", "bilstm"]:
            prediction_path = (
                root
                / "results"
                / "val"
                / (architecture + "_predictions.csv")
            )
            predictions = pd.read_csv(prediction_path, dtype=str)

            self.assertEqual(len(predictions), 2095)
            self.assertEqual(predictions["id"].nunique(), 2095)
            self.assertEqual(set(predictions["id"].tolist()), val_ids)

            allowed = {
                "FRAUD",
                "CARDS",
                "CHARGES",
                "TRANSFERS",
                "TOPUPS",
                "ACCOUNT",
                "CASH",
                "HUMAN",
            }
            for queue in predictions["queue"]:
                self.assertIn(queue, allowed)

        mean_per_intent = pd.read_csv(
            root
            / "results"
            / "val"
            / "mean_embedding_per_intent_f1.csv"
        )
        bilstm_per_intent = pd.read_csv(
            root
            / "results"
            / "val"
            / "bilstm_per_intent_f1.csv"
        )
        self.assertEqual(len(mean_per_intent), 78)
        self.assertEqual(len(bilstm_per_intent), 78)
        self.assertEqual(
            mean_per_intent["intent"].tolist(),
            bilstm_per_intent["intent"].tolist(),
        )

    def test_phase4_thresholds_and_comparison(self):
        root = Path(__file__).resolve().parent.parent
        comparison = pd.read_csv(
            root / "results" / "val" / "model_comparison.csv"
        )
        thresholds = dict(
            zip(comparison["model"].tolist(),
                comparison["selected_threshold"].tolist())
        )
        self.assertEqual(thresholds["mean_embedding"], 0.80)
        self.assertEqual(thresholds["bilstm"], 0.90)

    def test_phase5_error_sheet_and_no_change_control(self):
        root = Path(__file__).resolve().parent.parent
        val = pd.read_csv(
            root / "data" / "splits" / "val.csv",
            dtype=str,
        )
        val_ids = set(val["id"].tolist())

        error_sheet = pd.read_csv(
            root / "docs" / "ERROR_SHEET.csv",
            dtype=str,
        )
        self.assertEqual(len(error_sheet), 21)
        self.assertEqual(error_sheet["message_id"].nunique(), 21)
        self.assertTrue(
            set(error_sheet["message_id"].tolist()).issubset(val_ids)
        )
        self.assertFalse(
            error_sheet["error_cause"].fillna("").eq("").any()
        )
        self.assertFalse(
            error_sheet["cause_explanation"].fillna("").eq("").any()
        )

        before = pd.read_csv(
            root / "results" / "val" / "phase5_before_predictions.csv",
            dtype=str,
        )
        after = pd.read_csv(
            root / "results" / "val" / "phase5_after_predictions.csv",
            dtype=str,
        )
        original = pd.read_csv(
            root / "results" / "val" / "mean_embedding_predictions.csv",
            dtype=str,
        )

        self.assertEqual(len(before), 2095)
        self.assertEqual(len(after), 2095)
        self.assertEqual(set(before["id"].tolist()), val_ids)
        self.assertEqual(set(after["id"].tolist()), val_ids)
        pd.testing.assert_frame_equal(before, after)
        pd.testing.assert_frame_equal(before, original)

        comparison = pd.read_csv(
            root / "results" / "val" / "phase5_comparison.csv"
        )
        for position in range(len(comparison)):
            self.assertEqual(
                float(comparison.iloc[position]["absolute_change"]),
                0.0,
            )

    def test_phase5_diagnostic_reconciliation(self):
        root = Path(__file__).resolve().parent.parent
        diagnostic = pd.read_csv(
            root / "results" / "val" / "phase5_diagnostic_counts.csv"
        )
        counts = dict(
            zip(diagnostic["metric"].tolist(),
                diagnostic["count"].tolist())
        )
        self.assertEqual(counts["total_validation_messages"], 2095)
        self.assertEqual(counts["correct_intent_predictions"], 1745)
        self.assertEqual(counts["incorrect_intent_predictions"], 350)
        self.assertEqual(counts["correct_queue_auto_predictions"], 1569)
        self.assertEqual(counts["incorrect_queue_auto_predictions"], 21)
        self.assertEqual(counts["human_decisions"], 505)
        self.assertEqual(counts["oos_messages"], 100)
        self.assertEqual(counts["oos_auto_routed"], 9)
        self.assertEqual(counts["fraud_messages"], 159)
        self.assertEqual(counts["fraud_wrong_queue"], 1)
        summary = pd.read_csv(
            root / "results" / "val" / "phase5_error_summary.csv"
        )
        summary_counts = dict(
            zip(summary["metric"].tolist(),
                summary["count"].tolist())
        )
        self.assertEqual(
            summary_counts["same_queue_intent_confusions"],
            122,
        )
        self.assertTrue(
            (root / "results" / "val" / "phase5_r5_audit.md").exists()
        )

    def test_phase3_artifacts_and_probability_integrity(self):
        root = Path(__file__).resolve().parent.parent
        for architecture in ["mean_embedding", "bilstm"]:
            base = root / "results" / "neural" / "phase3" / architecture
            probability_path = base / "validation_probabilities.csv"
            threshold_path = base / "threshold_results.csv"
            chart_path = base / "threshold_tradeoff.png"
            config_path = base / "phase3_config.json"

            self.assertTrue(probability_path.exists())
            self.assertTrue(threshold_path.exists())
            self.assertTrue(chart_path.exists())
            self.assertTrue(config_path.exists())

            frame = pd.read_csv(probability_path)
            self.assertEqual(len(frame), 2095)
            self.assertEqual(frame["id"].nunique(), 2095)

            label_columns = [
                column for column in frame.columns
                if column not
                in ["id", "FRAUD", "CARDS", "CHARGES", "TRANSFERS",
                    "TOPUPS", "ACCOUNT", "CASH", "OUT_OF_SCOPE"]
            ]
            self.assertEqual(len(label_columns), 78)

            for index in range(len(frame)):
                class_sum = 0.0
                aggregate_sum = 0.0
                for column in label_columns:
                    class_sum += float(frame.iloc[index][column])
                for column in [
                    "FRAUD", "CARDS", "CHARGES", "TRANSFERS",
                    "TOPUPS", "ACCOUNT", "CASH", "OUT_OF_SCOPE"
                ]:
                    aggregate_sum += float(frame.iloc[index][column])
                self.assertAlmostEqual(class_sum, 1.0, places=4)
                self.assertAlmostEqual(aggregate_sum, 1.0, places=4)

            threshold_frame = pd.read_csv(threshold_path)
            self.assertGreaterEqual(len(threshold_frame), 3)

            f = open(config_path, "r", encoding="utf-8")
            config = json.load(f)
            f.close()
            self.assertEqual(config["architecture"], architecture)
            self.assertIn("selected_threshold", config)

    def test_phase3_decisions_documented(self):
        root = Path(__file__).resolve().parent.parent
        decision_path = root / "docs" / "DECISIONS.md"
        f = open(decision_path, "r", encoding="utf-8")
        decisions = f.read()
        f.close()
        self.assertIn("DEC-005", decisions)
        self.assertIn("DEC-006", decisions)
        self.assertIn("Threshold 0.80", decisions)
        self.assertIn("Threshold 0.90", decisions)

    def test_phase3_threshold_metrics(self):
        val = pd.DataFrame({
            "id": ["V1", "V2", "V3", "V4"],
            "queue": ["FRAUD", "CHARGES", "OUT_OF_SCOPE", "ACCOUNT"],
        })
        probabilities = torch.tensor([
            [0.80, 0.10, 0.10],
            [0.10, 0.80, 0.10],
            [0.10, 0.10, 0.80],
            [0.20, 0.20, 0.60],
        ])
        label_to_index = {
            "fraud_intent": 0,
            "charges_intent": 1,
            OUT_OF_SCOPE: 2,
        }
        intent_to_queue = {
            "fraud_intent": "FRAUD",
            "charges_intent": "CHARGES",
        }

        rows = evaluate_thresholds(
            val,
            probabilities,
            label_to_index,
            intent_to_queue,
            [0.50],
        )
        row = rows[0]
        self.assertEqual(row["total_messages"], 4)
        self.assertEqual(row["auto_routed"], 2)
        self.assertEqual(row["human_routed"], 2)
        self.assertEqual(row["misroutes"], 0)
        self.assertEqual(row["fraud_wrong_queue"], 0)
        self.assertEqual(row["oos_auto_routed"], 0)

        selected = choose_operating_point(rows)
        self.assertEqual(selected["threshold"], 0.50)

    def test_phase6_field_integrity_and_results(self):
        root = Path(__file__).resolve().parent.parent

        field_a = pd.read_csv(
            root / "data" / "field_a.csv",
            dtype=str,
        )
        field_b = pd.read_csv(
            root / "data" / "field_b.csv",
            dtype=str,
        )
        self.assertEqual(len(field_a), 360)
        self.assertEqual(len(field_b), 40)
        self.assertEqual(field_a["id"].nunique(), 360)
        self.assertEqual(field_b["id"].nunique(), 40)

        allowed = {
            "FRAUD",
            "CARDS",
            "CHARGES",
            "TRANSFERS",
            "TOPUPS",
            "ACCOUNT",
            "CASH",
            "OUT_OF_SCOPE",
        }
        for queue in field_a["queue"]:
            self.assertIn(queue, allowed)
        for queue in field_b["queue"]:
            self.assertIn(queue, allowed)

        for field_name, total in [
            ("field_a", 360),
            ("field_b", 40),
        ]:
            predictions = pd.read_csv(
                root
                / "results"
                / "field"
                / (field_name + "_predictions.csv"),
                dtype=str,
            )
            self.assertEqual(len(predictions), total)
            self.assertEqual(predictions["id"].nunique(), total)
            for queue in predictions["queue"]:
                self.assertIn(
                    queue,
                    allowed | {"HUMAN"},
                )
            confidences = pd.to_numeric(
                predictions["confidence"],
                errors="coerce",
            )
            self.assertFalse(confidences.isna().any())
            self.assertTrue((confidences >= 0.0).all())
            self.assertTrue((confidences <= 1.0).all())

            self.assertTrue(
                (
                    root
                    / "results"
                    / "field"
                    / (field_name + "_scores.json")
                ).exists()
            )
            self.assertTrue(
                (
                    root
                    / "results"
                    / "field"
                    / (field_name + "_misroutes.csv")
                ).exists()
            )

        manifest_path = (
            root
            / "results"
            / "field"
            / "neural_run_manifest.json"
        )
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        self.assertEqual(
            manifest["model"]["architecture"],
            "Mean Embedding",
        )
        self.assertEqual(
            manifest["model"]["number_of_output_classes"],
            78,
        )
        self.assertEqual(
            manifest["model"]["selected_threshold"],
            0.80,
        )
        self.assertEqual(
            manifest["git"]["training_commit_recovery"],
            "The checkpoint metadata does not contain a Git commit or training timestamp.",
        )
        checkpoint_path = root / manifest["model"]["checkpoint_path"]
        checkpoint_hash = hashlib.sha256(
            checkpoint_path.read_bytes()
        ).hexdigest()
        self.assertEqual(
            manifest["model"]["checkpoint_sha256"],
            checkpoint_hash,
        )

        field_a_fraud = pd.read_csv(
            root
            / "results"
            / "field"
            / "field_a_fraud_errors.csv",
            dtype=str,
        )
        field_b_fraud = pd.read_csv(
            root
            / "results"
            / "field"
            / "field_b_fraud_errors.csv",
            dtype=str,
        )
        self.assertEqual(len(field_a_fraud), 16)
        self.assertEqual(len(field_b_fraud), 1)
        for fraud_table in [field_a_fraud, field_b_fraud]:
            for probability_column in [
                "queue_confidence",
                "fraud_aggregated_probability",
                "highest_queue_probability",
                "second_queue_probability",
                "oos_probability",
                "highest_minus_second",
            ]:
                values = pd.to_numeric(
                    fraud_table[probability_column],
                    errors="coerce",
                )
                self.assertFalse(values.isna().any())
                self.assertTrue((values >= 0.0).all())
                self.assertTrue((values <= 1.0).all())

        field_a_score = json.loads(
            (
                root
                / "results"
                / "field"
                / "field_a_scores.json"
            ).read_text(encoding="utf-8")
        )
        field_b_score = json.loads(
            (
                root
                / "results"
                / "field"
                / "field_b_scores.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(field_a_score["fraud_missed"], 16)
        self.assertEqual(field_b_score["fraud_missed"], 1)

        agreement = json.loads(
            (
                root
                / "results"
                / "field"
                / "field_b_agreement.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(agreement["messages"], 40)
        self.assertEqual(agreement["matching_labels"], 40)
        self.assertEqual(agreement["raw_agreement_percent"], 100.0)
        self.assertEqual(agreement["cohen_kappa"], 1.0)
        self.assertEqual(agreement["disagreement_count"], 0)

    def test_neural_pm_artifacts_and_peer_reviews(self):
        root = Path(__file__).resolve().parent.parent
        neural_score = json.loads(
            (root / "results" / "val" / "neural.json").read_text(encoding="utf-8")
        )
        self.assertTrue(neural_score["all_terms_pass"])
        self.assertEqual(neural_score["n"], 2095)
        self.assertEqual(neural_score["auto"], 1590)
        self.assertEqual(neural_score["mis"], 21)
        self.assertEqual(neural_score["fraud_missed"], 1)
        self.assertEqual(neural_score["oos_auto"], 9)

        error_sheet = pd.read_csv(root / "docs" / "ERROR_SHEET.csv", dtype=str)
        self.assertFalse(
            error_sheet["reviewer"].str.contains("Pending", case=False, na=True).any()
        )
        readme = (root / "README.md").read_text(encoding="utf-8")
        self.assertRegex(readme.lower(), r"stopping rule|early stopping|patience")


if __name__ == "__main__":
    unittest.main()
