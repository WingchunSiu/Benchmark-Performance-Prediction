import unittest

from normalization import boxed, conic_codes, degree_amount, family


class FormatGuards(unittest.TestCase):
    def test_last_complete_box(self):
        self.assertEqual(boxed(r"\boxed{\frac{1}{2}} then \boxed{"), r"\boxed{\frac{1}{2}}")

    def test_conic_multiset(self):
        self.assertEqual(conic_codes(r"\boxed{\text{H, E}}"), conic_codes(r"\boxed{E, H}"))
        self.assertNotEqual(conic_codes(r"\boxed{C, C}"), conic_codes(r"\boxed{C, E}"))
        for bad in [r"\boxed{C}", r"\boxed{C+E}", r"\boxed{The answer is H, E}", r"\boxed{E, H, 2}"]:
            self.assertIsNone(conic_codes(bad))

    def test_degree_forms(self):
        for text in [r"\boxed{30^\circ.}", r"\boxed{30^{\circ}}", r"\boxed{30^\circ}"]:
            self.assertEqual(degree_amount(text), "30")
        self.assertEqual(degree_amount(r"\boxed{30.5^\circ.}"), "30.5")
        self.assertEqual(degree_amount(r"\boxed{30}", allow_bare=True), "30")
        self.assertNotEqual(degree_amount(r"\boxed{15^\circ}"), "30")

    def test_reject_unsafe_units_and_multiple_answers(self):
        for bad in [r"\boxed{30^\circ C}", r"\boxed{30^\circ,60^\circ}", r"\boxed{30%}", r"\boxed{x=30}"]:
            self.assertIsNone(degree_amount(bad, allow_bare=True))
        self.assertIsNone(degree_amount(r"\boxed{30}"))

    def test_scope(self):
        q='Which two conic types? C for circle, E for ellipse, H for hyperbola, P for parabola.'
        self.assertEqual(family(q, r"\boxed{\text{H, E}}"), "conic_categories")
        self.assertIsNone(family(q+' Give them in that order.', r"\boxed{\text{H, E}}"))
        self.assertIsNone(family('Find the temperature.', r"\boxed{30^\circ}"))
        self.assertEqual(family('How many degrees are in the angle?', r"\boxed{30^\circ.}"), "degree_notation")


if __name__ == '__main__':
    unittest.main()
