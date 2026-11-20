import unittest
from collections import Counter

import numpy as np
from experiment import nested_order


class TestSampling(unittest.TestCase):
    def test_nested_proportional_membership_without_outcomes(self):
        records = [{"source": "math", "topic": str(group), "level": 1, "index": i}
                   for i, group in enumerate([0]*100+[1]*60+[2]*40)]
        indices = np.arange(200)
        a, b = nested_order(records, indices, 11), nested_order(records, indices, 23)
        np.testing.assert_array_equal(a, nested_order(records, indices, 11))
        self.assertEqual(set(a), set(indices))
        self.assertFalse(np.array_equal(a, b))
        for size in [20, 50, 100, 200]:
            counts = Counter(records[i]["topic"] for i in a[:size])
            for group, share in [("0", .5), ("1", .3), ("2", .2)]:
                self.assertLessEqual(abs(counts[group]-size*share), 1)
        self.assertTrue(set(a[:50]) < set(a[:100]))


if __name__ == "__main__": unittest.main()
