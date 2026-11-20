"""Shared grading policy for source audit and fresh rollouts."""
from functools import lru_cache

from math_verify import LatexExtractionConfig, parse, verify

from prepare import boxed, number

GRADING_POLICY = "final-boxed-exact-rational-mathverify0.8-percent-optional-v2"

@lru_cache(maxsize=50000)
def expression(latex):
    return parse("$" + latex + "$", extraction_config=[LatexExtractionConfig()])


@lru_cache(maxsize=50000)
def grade_box(box, gold):
    if box is None:
        return 0, "no_final_boxed_answer"
    pred_num, gold_num = number(box), number(gold)
    if pred_num is not None and gold_num is not None:
        return int(pred_num == gold_num), "exact_rational"
    # MATH percent answers conventionally omit the percent sign when the
    # question asks 'what percent'. Match the numerical percent, and retain
    # Math-Verify's fraction-vs-percent equivalence for other representations.
    if "\\%" in gold and pred_num is not None:
        percent_number = number(gold.replace("\\%", ""))
        if percent_number is not None and pred_num == percent_number:
            return 1, "optional_percent_mark"
    gold_expr = expression(gold)
    if not gold_expr:
        return None, "unparsed_gold"
    pred_expr = parse("\\boxed{" + box + "}", extraction_config=[LatexExtractionConfig()])
    return int(verify(gold_expr, pred_expr)), "math_verify"


def grade(text, gold):
    box = boxed(text)
    y, method = grade_box(box, gold)
    return y, method, box
