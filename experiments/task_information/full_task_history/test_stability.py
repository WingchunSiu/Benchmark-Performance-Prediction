import unittest
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from stability_core import draws_within_groups, factorial_variance, matrix_metrics, weighted_auc


class StabilityTests(unittest.TestCase):
    def test_bootstrap_preserves_subject_counts_and_separates_rng(self):
        groups = np.array(['a']*7 + ['b']*5)
        draws = draws_within_groups(groups, 20, 123)
        self.assertTrue(np.all((groups[draws] == 'a').sum(axis=1) == 7))
        self.assertTrue(np.all((groups[draws] == 'b').sum(axis=1) == 5))
        self.assertFalse(np.array_equal(draws, draws_within_groups(groups, 20, 124)))
        x = np.arange(36).reshape(12, 3).astype(float)
        counts = np.bincount(draws[0], minlength=12)
        a = StandardScaler().fit(x[draws[0]])
        b = StandardScaler().fit(x, sample_weight=counts)
        np.testing.assert_allclose(a.mean_, b.mean_)
        np.testing.assert_allclose(a.scale_, b.scale_)

    def test_auc_ties_and_multiplicities(self):
        y = np.array([0, 1, 1, 0, 1, 0.])
        p = np.array([.1, .4, .4, .4, .8, .9])
        counts = np.array([[1, 1, 1, 1, 1, 1], [2, 0, 3, 1, 2, 4]])
        expected = [roc_auc_score(y, p, sample_weight=c) for c in counts]
        np.testing.assert_allclose(weighted_auc(y, p, counts), expected)
        metric, _ = matrix_metrics(y, p, np.array(['g']*6))
        self.assertAlmostEqual(float(metric['auroc']), expected[0])

    def test_crossed_variance_recovers_known_effects(self):
        a = np.array([-1., 0, 1])[:, None, None]
        b = np.array([-2., 2])[None, :, None]
        values = np.broadcast_to(a + b + a*b*.1, (3, 2, 4))
        result = factorial_variance(values)
        self.assertAlmostEqual(result['mean_variance']['training'], 2/3)
        self.assertAlmostEqual(result['mean_variance']['development'], 4)
        self.assertAlmostEqual(result['mean_variance']['interaction'], (2/3)*4*.01)

    def test_probability_average_brier_identity(self):
        rng = np.random.default_rng(9)
        p = rng.uniform(.05, .95, (8, 30))
        y = rng.integers(0, 2, 30)
        self.assertAlmostEqual(np.mean((p-y)**2), np.mean((p.mean(axis=0)-y)**2) + p.var(axis=0).mean())


if __name__ == '__main__':
    unittest.main()
