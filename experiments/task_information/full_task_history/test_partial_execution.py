import unittest
import numpy as np
from partial_execution_core import prefix_payload, cohort, macro_weights, metrics


class PartialExecutionTests(unittest.TestCase):
    def test_future_and_outcomes_excluded(self):
        row = {'prompt_tokens': [1, 2], 'response_tokens': [3, 4, 5, 6], 'label': 1, 'gold': 'secret'}
        a = prefix_payload(row, 7, 2)
        row['response_tokens'][2:] = [99] * 20
        self.assertEqual(a, prefix_payload(row, 7, 2))
        self.assertEqual(set(a), {'position', 'checkpoint', 'prompt_tokens', 'prefix_tokens'})
        self.assertEqual(a['prefix_tokens'], [3, 4])

    def test_finished_boundary_and_roles(self):
        row = {'prompt_tokens': [1], 'response_tokens': [2, 3]}
        self.assertIsNone(prefix_payload(row, 0, 2))
        self.assertIsNotNone(prefix_payload(row, 0, 1))
        np.testing.assert_array_equal(cohort(['train', 'train', 'query', 'dev'], [64, 65, 80, 80], 64, 'train'), [1])

    def test_equal_subject_weighting(self):
        g = np.array(['a', 'b', 'b', 'b'])
        w = macro_weights(g)
        self.assertAlmostEqual(w[g == 'a'].sum(), .5)
        self.assertAlmostEqual(w[g == 'b'].sum(), .5)
        y, p = np.array([1, 1, 0, 0]), np.array([.8, .8, .8, .8])
        score = metrics(y, p, g)['metrics']
        self.assertAlmostEqual(score['accuracy'], 2/3)
        self.assertAlmostEqual(score['micro_accuracy'], .5)

    def test_invalid_checkpoint(self):
        with self.assertRaises(ValueError):
            prefix_payload({'prompt_tokens': [1], 'response_tokens': [2]}, 0, 0)


if __name__ == '__main__':
    unittest.main()
