import math
import unittest
from pathlib import Path

from personality_predictor import load_model_parameters, predict_personality


MODEL_PATH = Path(__file__).resolve().parent / "personality_model.json"
EXPECTED_RESULTS = {
    0.0: (2, [2.5218363902724514e-08, 1.0818610090024264e-28, 0.9999999747816362]),
    5.0: (0, [0.9999849328463585, 1.7515033157690084e-07, 1.4892003309903627e-05]),
    10.0: (1, [1.3983615885092205e-07, 0.9999998601638411, 7.820882110946721e-25]),
}


class PersonalityPredictorTests(unittest.TestCase):
    def test_predictions_match_saved_classifier(self) -> None:
        parameters = load_model_parameters(MODEL_PATH)

        for value, (expected_class, expected_scores) in EXPECTED_RESULTS.items():
            with self.subTest(value=value):
                answers = {feature: value for feature in parameters["feature_names"]}
                predicted_class, scores = predict_personality(answers, parameters)

                self.assertEqual(predicted_class, expected_class)
                self.assertAlmostEqual(sum(scores.values()), 1.0)
                for class_id, expected_score in zip(parameters["classes"], expected_scores):
                    self.assertTrue(
                        math.isclose(
                            scores[class_id],
                            expected_score,
                            rel_tol=1e-9,
                            abs_tol=1e-30,
                        ),
                        f"class {class_id}: {scores[class_id]} != {expected_score}",
                    )


if __name__ == "__main__":
    unittest.main()
