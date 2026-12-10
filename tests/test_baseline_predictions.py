import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from baseline import load_prediction_csv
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

    def test_baseline_and_neural_error_sheets_are_distinct(self):
        baseline_sheet = pd.read_csv(ROOT_DIR / "docs" / "ERROR_SHEET_baseline.csv")
        neural_sheet = pd.read_csv(ROOT_DIR / "docs" / "ERROR_SHEET.csv")

        self.assertEqual(len(baseline_sheet), 30)
        self.assertEqual(len(neural_sheet), 21)
        self.assertIn("id", baseline_sheet.columns)
        self.assertIn("message_id", neural_sheet.columns)


if __name__ == "__main__":
    unittest.main()
