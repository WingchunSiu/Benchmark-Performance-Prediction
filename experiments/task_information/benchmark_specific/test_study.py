import unittest

import numpy as np

import metrics
import study


class BenchmarkSpecificTest(unittest.TestCase):
    def test_rdrop_kl_is_zero_for_identical_outputs(self):
        p = np.array([.1, .5, .9])
        self.assertTrue(np.allclose(metrics.symmetric_bernoulli_kl(p, p), 0))
        self.assertGreater(float(metrics.symmetric_bernoulli_kl(p, 1 - p).sum()), 0)

    def test_suite_metric_weights_groups_equally(self):
        y = np.array([0., 0., 0., 1.])
        p = np.array([.2, .2, .2, .8])
        groups = np.array(['a', 'a', 'a', 'b'])
        result = metrics.suite_metric(y, p, groups)
        self.assertAlmostEqual(result['nll'], (metrics.metric(y[:3], p[:3])['nll'] + metrics.metric(y[3:], p[3:])['nll']) / 2)
        self.assertAlmostEqual(result['score_mae_pp'], 20.)

    def test_support_split_uses_96_train_and_32_dev(self):
        records = [{'index': 0, 'role': 'train', 'family': 'mmlu'},
                   {'index': 1, 'role': 'dev', 'family': 'mmlu'},
                   {'index': 2, 'role': 'query', 'family': 'ifeval'}]
        orders = {'ifeval': {'467': list(range(2, 130))}, 'ifbench': {'467': list(range(130, 258))}}
        scopes = study.make_scopes(records, orders, 467)
        self.assertEqual(len(scopes['ifeval'][0]), 96)
        self.assertEqual(len(scopes['ifeval'][1]), 32)
        self.assertEqual(len(scopes['global'][0]), 193)
        self.assertEqual(len(scopes['global'][1]), 65)

    def test_config_ties_use_simpler_regularization(self):
        trials = [(.5, {'weight_decay': .1, 'alpha': 4.}), (.5, {'weight_decay': .01, 'alpha': 4.})]
        self.assertEqual(study.choose_config(trials), {'weight_decay': .01, 'alpha': 4.})

    def test_protocol_uses_full_data_and_no_rollouts(self):
        self.assertEqual(study.P['resources']['new_solver_rollouts'], 0)
        self.assertIn('2,015', study.P['fit_scopes'][0]['train'])
        self.assertEqual(study.P['neural_training']['seeds'], [467, 468, 469])
        self.assertNotIn('global', [scope['id'] for scope in study.P['fit_scopes']])
        self.assertEqual(len(study.P['fit_scopes']) * len(study.P['methods']) * len(study.P['neural_training']['seeds']), 36)


if __name__ == '__main__':
    unittest.main()
