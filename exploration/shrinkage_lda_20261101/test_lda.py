"""Check the weighted implementation against independent sklearn fits."""
import unittest

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from lda import fit_lda_path


class TestShrinkageLDA(unittest.TestCase):
    def test_matches_explicit_answer_lda(self):
        rng = np.random.default_rng(467)
        x = rng.normal(size=(24, 5)).astype(np.float32)
        x[:, 1] += 0.8 * x[:, 0]
        # Include soft outcomes and unequal priors, as in the actual experiment.
        c = np.array([0, 1, 2] * 4 + [2] * 12)
        n = np.full(len(x), 2)
        grid = [.01, .3, 1.0]
        models, _ = fit_lda_path(x, c, n, grid)
        z = StandardScaler().fit_transform(x)
        repeated = np.repeat(z, 2, axis=0)
        labels = np.concatenate([np.r_[np.ones(k), np.zeros(2 - k)] for k in c])
        for alpha in grid:
            reference = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=alpha)
            reference.fit(repeated.astype(np.float64), labels)
            np.testing.assert_allclose(models[alpha].predict(x, bounds=None),
                                       reference.predict_proba(z)[:, 1], atol=1e-10)

    def test_repeated_outcomes_do_not_increase_question_weight(self):
        rng = np.random.default_rng(468)
        x = rng.normal(size=(12, 3)).astype(np.float32)
        c, n = np.array([0, 1, 2] * 4), np.full(12, 2)
        a, _ = fit_lda_path(x, c, n, [.2])
        multiplier = np.arange(1, 13)
        b, _ = fit_lda_path(x, c * multiplier, n * multiplier, [.2])
        np.testing.assert_array_equal(a[.2].predict(x), b[.2].predict(x))

    def test_singular_covariance_has_finite_predictions(self):
        rng = np.random.default_rng(469)
        x = rng.normal(size=(8, 20)).astype(np.float32)
        x[:, -1] = 1
        models, diag = fit_lda_path(x, [0, 1] * 4, [1] * 8, [.001, 1])
        self.assertLessEqual(diag["numerical_covariance_rank"], 7)
        for model in models.values():
            self.assertTrue(np.isfinite(model.predict(x)).all())
            self.assertTrue(np.isfinite(model.predict(rng.normal(size=(4, 20)))).all())

    def test_invalid_counts_and_shrinkage(self):
        x = np.eye(3, dtype=np.float32)
        for grid in ([0], [-.1], [1.1], [float("nan")], [.1, .1], []):
            with self.assertRaises(ValueError):
                fit_lda_path(x, [0, 1, 1], [1, 1, 1], grid)
        with self.assertRaises(ValueError):
            fit_lda_path(x, [0, 2, 1], [1, 1, 1], [.1])
        with self.assertRaises(ValueError):
            fit_lda_path(x, [1, 1, 1], [1, 1, 1], [.1])


if __name__ == "__main__":
    unittest.main()
