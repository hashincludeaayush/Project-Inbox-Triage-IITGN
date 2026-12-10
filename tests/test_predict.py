import unittest

from src.neural import HUMAN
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


if __name__ == "__main__":
    unittest.main()
