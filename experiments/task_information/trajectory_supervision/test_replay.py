"""Pure-CPU checks for permutation and scoring; no benchmark artifacts needed."""

import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np
from behavior_modes import marginal
from fit import batches, shuffled_donors
from scoring import auc, bootstrap_auc
from sklearn.metrics import roc_auc_score


class ReplayTests(unittest.TestCase):
    def test_softmax_marginal(self):
        p = np.array([[.04, .15, .02, .19, .10, .03, .22, .25], [.125] * 8])
        np.testing.assert_allclose(marginal(p), [.60, .50])

    def test_shuffle_never_crosses_strata_and_preserves_donor_counts(self):
        train = np.arange(37)
        y = np.r_[np.zeros(17), np.ones(20)]
        groups = np.array(['math'] * 36 + ['other'])
        records = [{'group': g} for g in groups]
        traces = {i: SimpleNamespace(origin='source') for i in train}
        responses = {i: list(range(i)) for i in train}
        shuffled = shuffled_donors(train, records, traces, y, responses, 467)
        self.assertEqual(Counter(shuffled.values()), Counter(train))
        self.assertEqual(sum(i == j for i, j in shuffled.items()), 1)
        self.assertTrue(all(y[i] == y[j] and groups[i] == groups[j] for i, j in shuffled.items()))
        self.assertEqual(shuffled, shuffled_donors(train, records, traces, y, responses, 467))

    def test_batching_keeps_all_rows_in_order(self):
        opts = {'max_batch_rows': 3, 'max_padded_tokens': 10}
        self.assertEqual(list(batches([0, 1, 2, 3, 4], {0: 2, 1: 3, 2: 5, 3: 7, 4: 4}, opts)),
                         [[0, 1], [2], [3], [4]])

    def test_fractional_auc_ties_and_bootstrapping(self):
        y = np.array([0., .25, .5, .75, 1.])
        p = np.array([.3, .8, .6, .6, .9])
        for counts in ([1, 1, 1, 1, 1], [0, 0, 2, 1, 2]):
            take = np.repeat(np.arange(5), counts)
            yy, pp = y[take], p[take]
            oracle = roc_auc_score(np.r_[np.ones(5), np.zeros(5)], np.r_[pp, pp], sample_weight=np.r_[yy, 1-yy])
            self.assertAlmostEqual(auc(yy, pp)[0], oracle)
            self.assertAlmostEqual(bootstrap_auc(y, p, np.array([counts]))[0], oracle)


if __name__ == '__main__':
    unittest.main()
