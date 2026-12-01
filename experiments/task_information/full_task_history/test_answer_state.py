import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score

from answer_state_core import binary_metrics, combine, positions


class AnswerStateTests(unittest.TestCase):
    def test_replay_boundaries_including_empty_answer(self):
        self.assertEqual(positions(7, 0), (6, 6))
        self.assertEqual(positions(7, 3), (6, 9))
        self.assertEqual(positions(1, 1), (0, 1))
        with self.assertRaises(ValueError):
            positions(0, 2)

    def test_metrics_match_independent_implementations(self):
        y = np.array([0, 1, 0, 1, 1])
        p = np.array([.1, .6, .4, .5, .8])
        metrics = binary_metrics(y, p)
        self.assertAlmostEqual(metrics['nll'].mean(), log_loss(y, p))
        self.assertAlmostEqual(metrics['brier'].mean(), brier_score_loss(y, p))
        self.assertAlmostEqual(metrics['accuracy'].mean(), accuracy_score(y, p >= .5))

    def test_duplicate_fusion_preserves_l2_fit(self):
        rng = np.random.default_rng(467)
        x = rng.normal(size=(120, 8))
        y = (x[:, 0] + rng.normal(size=120) > 0).astype(int)
        duplicate = combine(x, x, np.zeros((len(x), 1)))['prefill_plus_post']
        a = LogisticRegression(C=.1, tol=1e-10).fit(x, y)
        b = LogisticRegression(C=.1, tol=1e-10).fit(duplicate, y)
        np.testing.assert_allclose(a.predict_proba(x), b.predict_proba(duplicate), atol=1e-7)


if __name__ == '__main__':
    unittest.main()
