import unittest

import numpy as np
from scipy.special import expit

import study


class PrefixReplayTest(unittest.TestCase):
    def test_observed_positions_use_prompt_end_and_cap_at_response_end(self):
        self.assertEqual(study.observed_positions(20, 100, [0, 8, 32, 128]), [19, 27, 51, 119])
        self.assertEqual(study.observed_positions(20, 10, [0, 8, 32, 128]), [19, 27, 29, 29])

    def test_macro_metric_weights_categories_equally(self):
        y = np.array([0, 1, 0, 0, 1, 1])
        cats = np.array(['a', 'a', 'a', 'a', 'b', 'b'])
        logits = np.array([-2., 2., -1., -1., 2., 2.])
        result = study.macro_metric(y, logits, cats)
        a = study.metric(y[:4], logits[:4])
        b = study.metric(y[4:], logits[4:])
        self.assertAlmostEqual(result['nll'], (a['nll'] + b['nll']) / 2)
        self.assertAlmostEqual(result['auroc'], 1.0)
        self.assertAlmostEqual(result['absolute_score_error_pp'], (abs(a['bias_pp']) + abs(b['bias_pp'])) / 2)

    def test_metric_probability_and_loss(self):
        y = np.array([0., 1.])
        logits = np.array([-1., 1.])
        result = study.metric(y, logits)
        p = expit(1)
        self.assertAlmostEqual(result['predicted'], 0.5)
        self.assertAlmostEqual(result['nll'], -np.log(p))
        self.assertAlmostEqual(result['brier'], (1 - p) ** 2)

    def test_protocol_keeps_early_and_run_level_targets_separate(self):
        self.assertIn('run-level', study.P['estimand'])
        self.assertEqual(study.P['prefix_tokens'], [0, 8, 32, 128])
        self.assertEqual(study.P['evaluation']['primary_panel'], 'common_early')
        self.assertEqual(study.P['resources']['new_solver_rollouts'], 0)


if __name__ == '__main__':
    unittest.main()
