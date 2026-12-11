import json
import sys
import unittest
from pathlib import Path

import joblib
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from baseline import clean_text  # noqa: E402
from baseline_v2 import build_augmented_training_frame  # noqa: E402
from config import (  # noqa: E402
    BASELINE_V2_FRAUD_THRESHOLD,
    BASELINE_V2_MODEL_PATH,
    BASELINE_V2_SCORE_PATH,
    BASELINE_V2_THRESHOLD,
    FIELD_DIR,
    OOS_TRAIN_PATH,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)

VALID_ERROR_TAGS = {
    "label_noise",
    "two_queues",
    "map_disagreement",
    "unseen_word",
    "negation",
    "two_requests",
    "too_short",
    "oos_as_banking",
    "fraud_signal_missed",
    "other",
}


class BaselineV2AndFieldTests(unittest.TestCase):
    def test_baseline_v2_operating_point_and_bundle(self):
        self.assertEqual(BASELINE_V2_THRESHOLD, 0.54)
        self.assertEqual(BASELINE_V2_FRAUD_THRESHOLD, 0.42)
        self.assertTrue(BASELINE_V2_MODEL_PATH.is_file())
        self.assertLess(BASELINE_V2_MODEL_PATH.stat().st_size, 50 * 1024 * 1024)

        bundle = joblib.load(BASELINE_V2_MODEL_PATH)
        self.assertIn("out_of_scope", bundle["classifier"].classes_)
        self.assertEqual(len(bundle["classifier"].classes_), 78)
        self.assertEqual(bundle["threshold"], 0.54)
        self.assertEqual(bundle["fraud_threshold"], 0.42)

    def test_dg002_training_has_no_validation_leakage(self):
        train_df = pd.read_csv(TRAIN_SPLIT_PATH)
        oos_df = pd.read_csv(OOS_TRAIN_PATH)
        val_df = pd.read_csv(VAL_SPLIT_PATH)

        aug_df = build_augmented_training_frame(train_df, oos_df)
        self.assertEqual(len(aug_df), len(train_df) + len(oos_df))

        val_norms = set(val_df["text"].apply(clean_text))
        aug_norms = set(aug_df["clean_text"])
        self.assertEqual(len(val_norms & aug_norms), 0)

    def test_baseline_v2_validation_scorer_output(self):
        data = json.loads(BASELINE_V2_SCORE_PATH.read_text(encoding="utf-8"))
        self.assertTrue(data["all_terms_pass"])
        self.assertEqual(data["n"], 2095)
        self.assertEqual(data["auto"], 1552)
        self.assertEqual(data["mis"], 15)
        self.assertEqual(data["fraud_missed"], 0)
        self.assertEqual(data["oos_auto"], 4)

    def test_field_baseline_scores_and_reviews(self):
        expected_sizes = {
            "a_baseline.json": 360,
            "a_baseline_v2.json": 360,
            "b_baseline.json": 40,
            "b_baseline_v2.json": 40,
        }
        for filename, expected_n in expected_sizes.items():
            path = FIELD_DIR / filename
            self.assertTrue(path.is_file(), f"Missing {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["n"], expected_n)

        fraud_err = pd.read_csv(FIELD_DIR / "b_baseline_v2_fraud_errors.csv")
        self.assertEqual(len(fraud_err), 2)
        self.assertTrue((fraud_err["reviewed_by"] == "Aayush").all())

    def test_baseline_error_sheet_reviewed_and_valid(self):
        sheet = pd.read_csv(ROOT_DIR / "docs" / "ERROR_SHEET_baseline.csv")
        self.assertEqual(len(sheet), 30)
        self.assertTrue(set(sheet["cause_tag"]).issubset(VALID_ERROR_TAGS))
        self.assertTrue(sheet["note"].fillna("").str.strip().ne("").all())
        self.assertTrue((sheet["reviewer"] == "Aayush").all())


if __name__ == "__main__":
    unittest.main()
