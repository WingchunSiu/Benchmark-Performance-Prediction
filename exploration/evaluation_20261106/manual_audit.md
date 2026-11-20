# Bounded manual outcome review

Reviewed eight outcomes: one randomly selected successful answer and one randomly
selected failed answer from each group. Selection used seed 46711063 and did not
use predictor scores. This outcome-stratified sample does not estimate a source
error rate. Raw questions and responses remain on Modal.

| Record / answer | Review |
|---|---|
| 80 / 0, GSM8K | Correct travel-time calculation and accepted final answer. |
| 68 / 0, GSM8K | The answer changes a fixed-hours earnings comparison into an invented annual schedule. The recorded failure is consistent with the response. |
| 399 / 0, MATH | Correct repeated-decay calculation and accepted fraction. Source level is not a measurement of difficulty for this solver. |
| 232 / 1, MATH | The response makes the unknown vector parallel to the angle-bisector vector, rather than placing its endpoint on the indicated line. The reference satisfies endpoint collinearity and the reflected-ray condition. The failure is consistent with the response. |
| 537 / 0, MMLU math | Correct difference between the two totals; selected option matches the reference. |
| 415 / 1, MMLU math | Grader correctly compares the submitted and official option letters. Source statements depend on ring conventions that are not specified. Flagged for reference-context sensitivity. |
| 674 / 1, MMLU science | The selected weak-acid/conjugate-base pair matches the reference. |
| 658 / 1, MMLU science | Grader correctly compares option letters. The source provides an equation and claims, but no explicit instruction about which claim to select. Flagged for missing-context sensitivity. |

## Ring-convention check

The official answer at record 415 is not declared wrong. Under the usual commutative
unital convention, the familiar maximal-ideal results apply. If rings without an
identity are allowed, the result can differ. For example, consider the ring of even
integers and its ideal of multiples of four. The ideal is maximal, but the quotient
has a nonzero element whose square is zero. The quotient is not a field, and the
ideal is not prime. The unspecified convention therefore affects the answer.

## Actions

Retain all 800 questions and their official labels in the primary result. Apply the
two-item exclusion only in a separate, post-hoc sensitivity check for every frozen
method. No labels or predictor weights were changed.

Independent direct letter checks agree with the grader on all 686 canonical boxed
MMLU responses. This checks parsing and comparison, not source-reference validity.
LaTeX-wrapped or otherwise noncanonical answers are outside that direct regex check.
