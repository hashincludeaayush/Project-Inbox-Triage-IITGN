import sys
import unittest
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from scripts.evaluate_baseline_testing import (
    classification_summary,
    route_summary,
)


class BaselineTestingPipelineTests(unittest.TestCase):
    def test_classification_summary_has_required_metrics(self):
        result = classification_summary(
            ["CARDS", "FRAUD", "CARDS"],
            ["CARDS", "FRAUD", "TOPUPS"],
            ["CARDS", "FRAUD", "TOPUPS"],
        )
        self.assertIn("accuracy", result)
        self.assertIn("macro_f1", result)
        self.assertIn("confusion_matrix", result)
        self.assertEqual(len(result["per_class"]), 3)

    def test_route_summary_counts_human_and_missed_fraud(self):
        rows = [
            {"true_queue": "FRAUD"},
            {"true_queue": "CARDS"},
            {"true_queue": "OUT_OF_SCOPE"},
        ]
        result = route_summary(rows, ["HUMAN", "CARDS", "CARDS"])
        self.assertEqual(result["total_messages"], 3)
        self.assertEqual(result["sent_to_human"], 1)
        self.assertEqual(result["fraud_routed_to_wrong_non_fraud_queue"], 0)
        self.assertEqual(result["out_of_scope_automatically_routed"], 1)


if __name__ == "__main__":
    unittest.main()
