import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from baseline import load_prediction_csv


class PredictionCsvTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
