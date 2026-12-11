import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from baseline import export_error_sheet, load_prediction_csv
from config import SELECTED_FRAUD_THRESHOLD, SELECTED_THRESHOLD


class PredictionCsvTest(unittest.TestCase):
    def test_selected_baseline_operating_point(self):
        self.assertEqual(SELECTED_THRESHOLD, 0.44)
        self.assertEqual(SELECTED_FRAUD_THRESHOLD, 0.42)

    def test_load_prediction_csv_accepts_required_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            pd.DataFrame({
                "id": ["one"],
                "queue": ["CARDS"],
                "confidence": [0.75],
            }).to_csv(path, index=False)

            result = load_prediction_csv(path)

            self.assertEqual(result.loc[0, "queue"], "CARDS")

    def test_load_prediction_csv_rejects_missing_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            pd.DataFrame({"id": ["one"], "queue": ["CARDS"]}).to_csv(path, index=False)

            with self.assertRaises(ValueError):
                load_prediction_csv(path)

    def test_export_error_sheet_preserves_annotations_by_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "errors.csv"
            pd.DataFrame({
                "id": ["keep", "new"],
                "gold_queue": ["ACCOUNT", "CHARGES"],
                "predicted_queue": ["CARDS", "CASH"],
                "cause_tag": ["two_queues", ""],
                "note": ["Reviewed note", ""],
                "reviewer": ["reviewer1", ""],
            }).to_csv(path, index=False)
            val_df = pd.DataFrame({
                "id": ["keep", "new"],
                "text": ["First message", "Second message"],
                "queue": ["ACCOUNT", "CHARGES"],
            })
            pred_df = pd.DataFrame({
                "id": ["keep", "new"],
                "queue": ["CARDS", "CASH"],
                "confidence": [0.9, 0.8],
            })

            export_error_sheet(val_df, pred_df, path, top_k=30)

            result = pd.read_csv(path).set_index("id")
            self.assertEqual(result.loc["keep", "cause_tag"], "two_queues")
            self.assertEqual(result.loc["keep", "note"], "Reviewed note")
            self.assertEqual(result.loc["keep", "reviewer"], "reviewer1")
            self.assertTrue(pd.isna(result.loc["new", "cause_tag"]))

    def test_export_error_sheet_refuses_to_replace_changed_reviewed_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "errors.csv"
            original = pd.DataFrame({
                "id": ["one"],
                "gold_queue": ["ACCOUNT"],
                "predicted_queue": ["CARDS"],
                "cause_tag": ["two_queues"],
                "note": ["Reviewed note"],
                "reviewer": ["reviewer1"],
            })
            original.to_csv(path, index=False)
            val_df = pd.DataFrame({
                "id": ["one"],
                "text": ["First message"],
                "queue": ["ACCOUNT"],
            })
            pred_df = pd.DataFrame({
                "id": ["one"],
                "queue": ["FRAUD"],
                "confidence": [0.9],
            })

            with self.assertRaisesRegex(ValueError, "misroute sample changed"):
                export_error_sheet(val_df, pred_df, path, top_k=30)

            pd.testing.assert_frame_equal(pd.read_csv(path), original)

    def test_baseline_and_neural_error_sheets_are_distinct(self):
        baseline_sheet = pd.read_csv(ROOT_DIR / "docs" / "ERROR_SHEET_baseline.csv")
        neural_sheet = pd.read_csv(ROOT_DIR / "docs" / "ERROR_SHEET.csv")

        self.assertEqual(len(baseline_sheet), 30)
        self.assertEqual(len(neural_sheet), 21)
        self.assertIn("id", baseline_sheet.columns)
        self.assertIn("message_id", neural_sheet.columns)


if __name__ == "__main__":
    unittest.main()
