"""Unit tests for the Streamlit web app backend (src/webapp_backend.py)."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from webapp_backend import (  # noqa: E402
    SAMPLE_MESSAGES,
    evaluate_val_probs_at_threshold,
    load_all_models,
    load_confidence_distribution_data,
    load_error_inspector_data,
    load_field_generalisation_data,
    load_threshold_sweep_df,
    load_validation_benchmark,
    predict_batch,
    predict_message_detailed,
)


class WebappBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = load_all_models()

    def test_empty_and_oov_route_to_human_across_learned_models(self):
        for model_key in ("mean_embedding", "bilstm", "tfidf_lr", "tfidf_lr_v2", "keyword"):
            empty_res = predict_message_detailed("   ", model_key, self.models)
            self.assertEqual(empty_res["queue"], "HUMAN", msg=f"{model_key} empty")
            self.assertEqual(empty_res["confidence"], 0.0)

            oov_res = predict_message_detailed("asdf qwer blorp zzz", model_key, self.models)
            self.assertEqual(oov_res["queue"], "HUMAN", msg=f"{model_key} oov")

    def test_fraud_sample_routes_to_fraud_across_models(self):
        clear_fraud_msg = "My card was stolen and there is a payment I do not recognise."
        for model_key in ("mean_embedding", "tfidf_lr", "tfidf_lr_v2", "keyword"):
            res = predict_message_detailed(clear_fraud_msg, model_key, self.models)
            self.assertEqual(res["queue"], "FRAUD", msg=f"{model_key} clear fraud")

        # Domain-shifted Indian phrasing should route safely (FRAUD or HUMAN, never wrong queue)
        indian_fraud_msg = SAMPLE_MESSAGES["Fraud Alert"]
        for model_key in ("mean_embedding", "bilstm", "tfidf_lr", "tfidf_lr_v2", "keyword"):
            res = predict_message_detailed(indian_fraud_msg, model_key, self.models)
            self.assertIn(res["queue"], ("FRAUD", "HUMAN"), msg=f"{model_key} preset fraud")

    def test_oos_sample_routes_to_human_for_oos_trained_models(self):
        oos_msg = SAMPLE_MESSAGES["OOS Query"]
        for model_key in ("mean_embedding", "bilstm", "tfidf_lr_v2"):
            res = predict_message_detailed(oos_msg, model_key, self.models)
            self.assertEqual(res["queue"], "HUMAN", msg=f"{model_key} OOS")

    def test_batch_prediction_returns_expected_columns(self):
        df = pd.DataFrame(
            {
                "id": ["M1", "M2", "M3"],
                "text": [
                    SAMPLE_MESSAGES["Fraud Alert"],
                    SAMPLE_MESSAGES["Double Charge"],
                    "",
                ],
            }
        )
        out = predict_batch(df, "mean_embedding", self.models, threshold=0.80)
        self.assertEqual(list(out.columns), ["id", "text", "queue", "confidence", "reason"])
        self.assertEqual(len(out), 3)
        self.assertEqual(out.loc[2, "queue"], "HUMAN")

    def test_validation_benchmark_and_sweeps_load(self):
        bench = load_validation_benchmark()
        self.assertEqual(len(bench), 6)
        self.assertIn("TF-IDF + LR v1", bench["model"].tolist())
        self.assertIn("TF-IDF + LR v2", bench["model"].tolist())
        self.assertIn("Mean Embedding", bench["model"].tolist())

        sim_me = evaluate_val_probs_at_threshold("mean_embedding", 0.80)
        self.assertEqual(sim_me["n"], 2095)
        self.assertTrue(sim_me["all_pass"])

        sim_v2 = evaluate_val_probs_at_threshold("tfidf_lr_v2", 0.54, fraud_threshold=0.42)
        self.assertEqual(sim_v2["fraud_missed"], 0)
        self.assertTrue(sim_v2["all_pass"])

        sweep = load_threshold_sweep_df("mean_embedding")
        self.assertFalse(sweep.empty)

        sweep_v2 = load_threshold_sweep_df("tfidf_lr_v2")
        self.assertFalse(sweep_v2.empty)

    def test_threshold_fallback_when_probabilities_file_missing(self):
        with patch("webapp_backend.Path.is_file", return_value=False):
            sim = evaluate_val_probs_at_threshold("mean_embedding", 0.80)
            self.assertEqual(sim["n"], 2095)
            self.assertTrue(sim["all_pass"])

    def test_field_and_error_loaders(self):
        for mk in ("mean_embedding", "tfidf_lr_v2", "tfidf_lr"):
            field = load_field_generalisation_data(mk)
            self.assertEqual(len(field["summary_df"]), 3)
            self.assertFalse(field["queue_dist_df"].empty)

        for key in (
            "val_mean_embedding",
            "val_baseline",
            "field_a_fraud",
            "field_b_fraud",
            "field_a_baseline_v2_fraud",
            "field_b_baseline_v2_fraud",
        ):
            err_df = load_error_inspector_data(key)
            self.assertFalse(err_df.empty, msg=key)

        conf_df = load_confidence_distribution_data("mean_embedding")
        self.assertEqual(len(conf_df), 2095)


if __name__ == "__main__":
    unittest.main()
