import unittest
from unittest.mock import patch

import torch

from src.neural import HUMAN
from src.predict import MODEL_PATH
from src.predict import load_predictor
from src.predict import predict_message


class SavedPredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = load_predictor()

    def test_empty_message_goes_to_human(self):
        self.assertEqual(predict_message("   ", self.predictor), (HUMAN, 0.0))

    def test_all_unknown_tokens_go_to_human(self):
        self.assertEqual(
            predict_message("asdf qwer blorp", self.predictor),
            (HUMAN, 0.0),
        )

    def test_non_banking_message_goes_to_human(self):
        queue, confidence = predict_message(
            "Please suggest a good place for dinner near my office.",
            self.predictor,
        )
        self.assertEqual(queue, HUMAN)
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)

    def test_uncertain_fraud_message_is_handed_to_human(self):
        queue, confidence = predict_message(
            "Mere account se ek UPI payment gaya hai jo maine approve nahi kiya.",
            self.predictor,
        )
        self.assertEqual(queue, HUMAN)
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)

    def test_uses_and_validates_checkpoint_threshold(self):
        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True,
        )
        checkpoint["settings"]["threshold"] = 0.37
        with patch("src.predict.torch.load", return_value=checkpoint):
            predictor = load_predictor()

        known_token = next(
            token for token in predictor[1] if token not in ("<PAD>", "<UNK>")
        )
        with patch("src.predict.route_from_probabilities") as route:
            route.return_value = (HUMAN, 0.0)
            predict_message(known_token, predictor)
        self.assertEqual(route.call_args.args[3], 0.37)

        checkpoint["settings"]["threshold"] = 1.01
        with patch("src.predict.torch.load", return_value=checkpoint):
            with self.assertRaisesRegex(ValueError, "threshold"):
                load_predictor()


if __name__ == "__main__":
    unittest.main()
