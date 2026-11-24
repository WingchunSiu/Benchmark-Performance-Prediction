import unittest

import numpy as np

import study


class ActiveEvaluationTest(unittest.TestCase):
    def test_allocation_respects_minimum_total_and_capacity(self):
        counts = study.allocate(8, [4, 2, 1, 1], [2, 2, 2, 2], [2, 3, 4, 4])
        self.assertEqual(counts.tolist(), [2, 2, 2, 2])
        counts = study.allocate(10, [1, 0, 0, 0], [1, 1, 1, 1], [2, 4, 4, 4])
        self.assertEqual(counts.sum(), 10)
        self.assertEqual(counts[0], 2)
        self.assertTrue((counts <= [2, 4, 4, 4]).all())

    def test_perfect_prediction_has_zero_corrected_error(self):
        rng = np.random.default_rng(467)
        y = rng.integers(0, 2, 80).astype(float)
        estimates = study.simulate(y, y.copy(), 16, 20, 123)
        for method in ['random_corrected', 'stratified_corrected', 'adaptive_corrected']:
            self.assertTrue(np.allclose(estimates[method], y.mean()), method)

    def test_replay_is_deterministic_and_paired(self):
        rng = np.random.default_rng(468)
        y = rng.integers(0, 2, 100).astype(float)
        p = np.clip(.6 * y + .2 + rng.normal(0, .1, 100), 0, 1)
        first = study.simulate(y, p, 16, 10, 1234)
        second = study.simulate(y, p, 16, 10, 1234)
        self.assertEqual(set(first), set(study.METHODS))
        for method in study.METHODS:
            self.assertTrue(np.array_equal(first[method], second[method]))
            self.assertEqual(first[method].shape, (10,))

    def test_stratified_mean_uses_population_group_sizes(self):
        y = np.array([0., 0., 1., 1., 1., 1.])
        groups = [np.array([0, 1]), np.array([2, 3, 4, 5])]
        draws = [np.array([0]), np.array([2, 3, 4, 5])]
        self.assertAlmostEqual(study.weighted_group_mean(y, groups, draws), 2 / 3)

    def test_protocol_registers_new_adaptive_question_and_no_rollouts(self):
        self.assertEqual(study.P['resources']['new_solver_rollouts'], 0)
        self.assertEqual(study.P['primary_budgets'], [32, 64])
        self.assertEqual(study.P['adaptive_details']['stage_combination_weights'], [.5, .5])
        self.assertIn('already tested', study.P['prior_work']['boundary'])


if __name__ == '__main__':
    unittest.main()
