import unittest
from experiment import render


class TestPromptControls(unittest.TestCase):
    def test_wording_preserves_question_choices_and_output_requirement(self):
        choices = ["red", "blue", "green", "yellow"]
        a, suffix_a = render("Which color?", choices, "original")
        b, suffix_b = render("Which color?", choices, "wording")
        self.assertEqual(a, b)
        self.assertEqual(suffix_a.partition(". ")[2], suffix_b.partition(". ")[2])
        self.assertNotEqual(suffix_a, suffix_b)

    def test_numeric_format_preserves_choice_order_and_changes_explicit_response(self):
        choices = ["red", "blue", "green", "yellow"]
        text, suffix = render("Which color?", choices, "numbered")
        self.assertEqual(text.splitlines()[1:], ["1. red", "2. blue", "3. green", "4. yellow"])
        self.assertIn("option number", suffix)

    def test_free_response_wording_preserves_problem_and_answer_requirement(self):
        a, suffix_a = render("Compute 2+3.", None, "original")
        b, suffix_b = render("Compute 2+3.", None, "wording")
        self.assertEqual(a, b)
        self.assertEqual(suffix_a.partition(". ")[2], suffix_b.partition(". ")[2])


if __name__ == "__main__": unittest.main()
