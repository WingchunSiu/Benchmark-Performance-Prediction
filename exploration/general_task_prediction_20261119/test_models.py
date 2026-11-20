import unittest

import numpy as np
import torch

from models import DifficultyReader


class MemoryEvidenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(467)
        self.config = {'width': 8, 'dropout': 0, 'history_gate_initial_logit': 0,
                       'history_temperature': .1, 'history_prior_strength': 2}
        self.model = DifficultyReader(6, 2, self.config, memory=True).eval()
        self.x = torch.randn(5, 6)
        self.policy = torch.zeros(5, 2)
        self.y = torch.tensor([0., 1., 0., 1., 0.])
        self.weight = torch.ones(5)

    def predict(self, y, exclude=None):
        return self.model(self.x[:1], self.policy[:1], history=(self.x, self.policy, None, y, self.weight), exclude=exclude)

    def test_excluded_task_label_has_no_effect(self):
        exclude = torch.tensor([[True, False, False, False, False]])
        changed = self.y.clone(); changed[0] = 1
        torch.testing.assert_close(self.predict(self.y, exclude), self.predict(changed, exclude))

    def test_task_outcome_memory_is_differentiable(self):
        value = self.predict(self.y)
        value.sum().backward()
        self.assertGreater(float(self.model.task[0].weight.grad.abs().sum()), 0)

    def test_history_order_does_not_change_prediction(self):
        order = torch.tensor([4, 2, 0, 3, 1])
        reordered = self.model(self.x[:1], self.policy[:1],
            history=(self.x[order], self.policy[order], None, self.y[order], self.weight[order]))
        torch.testing.assert_close(self.predict(self.y), reordered)


if __name__ == '__main__':
    unittest.main()
