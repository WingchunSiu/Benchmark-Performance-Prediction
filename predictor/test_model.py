"""Check probability scoring, repeated-answer weighting, and portable inference."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from model import SuccessPredictor, blend_predictions, fit_head, score


class PredictorTests(unittest.TestCase):
    def test_counts_match_individual_binary_outcome_scores(self):
        p = np.array([0.8, 0.2])
        result = score([3, 0], [4, 4], p, ["a", "b"])
        binary = np.array([1, 1, 1, 0, 0, 0, 0, 0])
        repeated = np.repeat(p, 4)
        expected = -np.mean(binary * np.log(repeated) + (1 - binary) * np.log1p(-repeated))
        self.assertAlmostEqual(result["nll"], expected)
        self.assertAlmostEqual(result["brier"], np.mean((repeated - binary) ** 2))

    def test_each_group_has_equal_weight(self):
        result = score([1, 1, 0], [1, 1, 1], [0.9, 0.9, 0.9], ["large", "large", "small"])
        self.assertAlmostEqual(result["equal_group_nll"], (-np.log(.9) - np.log(.1)) / 2)
        self.assertNotAlmostEqual(result["equal_group_nll"], result["nll"])

    def test_fraction_fit_matches_explicit_equal_question_outcomes(self):
        x = np.array([[-2, 0], [-1, 2], [0, -1], [1, 1], [2, -2]], dtype=np.float32)
        c = np.array([0, 1, 0, 2, 2])
        model = fit_head(x, c, np.full(5, 2), C=.3)
        scaler = StandardScaler().fit(x)
        labels = np.array([v for count in c for v in [1] * count + [0] * (2 - count)])
        explicit = LogisticRegression(C=.3, max_iter=3000, tol=1e-5).fit(
            np.repeat(scaler.transform(x), 2, axis=0), labels, sample_weight=np.full(10, .5))
        np.testing.assert_allclose(model.predict(x, bounds=None),
                                   explicit.predict_proba(scaler.transform(x))[:, 1], atol=2e-5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "head.npz"
            model.save(path)
            np.testing.assert_array_equal(model.predict(x), SuccessPredictor.load(path).predict(x))
        # More repeats with the same fraction must not increase a question's weight.
        repeated = fit_head(x, c * 4, np.full(5, 8), C=.3)
        np.testing.assert_array_equal(model.predict(x), repeated.predict(x))

    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fit_head(np.ones((2, 3)), [1, 0], [0, 2])
        with self.assertRaises(ValueError):
            score([2], [1], [.5])
        model = SuccessPredictor(np.zeros(3), np.ones(3), np.zeros(3), 0)
        with self.assertRaises(ValueError):
            model.predict(np.ones((1, 4)))

    def test_blend_uses_probabilities_and_preserves_endpoints(self):
        a, b = np.array([.8, .001]), np.array([.2, .9])
        np.testing.assert_array_equal(blend_predictions(a, b, 0), np.clip(a, .005, .995))
        np.testing.assert_array_equal(blend_predictions(a, b, 1), np.clip(b, .005, .995))
        self.assertAlmostEqual(blend_predictions(a, b, .25)[0], .65)
        with self.assertRaises(ValueError):
            blend_predictions(a, b, 1.1)


if __name__ == "__main__":
    unittest.main()
