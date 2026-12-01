import unittest
import numpy as np
from core import balanced_subset, primary_error, score_metrics, select_trial


class ScoreConfirmationTests(unittest.TestCase):
    def test_score_and_nll_selection_disagree_without_leakage(self):
        y, groups = np.array([1.,0.]), np.array(['a','a'])
        rows = []
        for c, p in enumerate([[.99,.49],[.4,.6]]):
            m = score_metrics(y, p, groups)
            rows.append(dict(config_value=c, dev_subject_mae_pp=m['subject_mae_pp'], dev_macro_nll=m['macro_nll']))
        self.assertEqual(select_trial(rows, 'score')['config_value'], 1)
        self.assertEqual(select_trial(rows, 'nll')['config_value'], 0)

    def test_run_errors_not_ensemble_error(self):
        y, s = np.array([0.,1.]), np.array(['suite','suite'])
        self.assertAlmostEqual(primary_error(y, [np.full(2,.2), np.full(2,.8)], s, ['suite']), 30.)

    def test_subject_error_is_not_pooled_error(self):
        m = score_metrics([1,0,0], [.5,.25,.25], ['a','b','b'])
        self.assertAlmostEqual(m['score_error_pp'], 0.)
        self.assertAlmostEqual(m['subject_mae_pp'], 37.5)

    def test_subsampling_respects_disjoint_roles_and_nested_budget(self):
        groups = np.array(['a','b','c']*10)
        train, dev = np.arange(21), np.arange(21,30)
        small = balanced_subset(train, groups, 6, 9)
        large = balanced_subset(train, groups, 12, 9)
        self.assertTrue(set(small) <= set(large))
        self.assertFalse(set(large) & set(dev))
        self.assertEqual(len(set(small)), 6)


if __name__ == '__main__':
    unittest.main()
