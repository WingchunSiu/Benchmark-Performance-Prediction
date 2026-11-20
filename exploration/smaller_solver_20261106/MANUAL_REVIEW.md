# Bounded manual review of the 1.7B test

Reviewed November 6, 2026. A fixed seed (46711073) selects one officially successful
answer and one officially failed answer from each of the four groups. Selection
does not use predictor scores. Eight outcomes are descriptive checks, not an
estimate of error prevalence. The raw sample is stored only on Modal in
`manual_test_examples.json`. The driver prints it for review without a local export.

The probabilities below are frozen predictions for a question. One sampled answer
cannot establish whether that probability is correct.

| Current record / original test record | Official outcome | Prediction | Review |
|---|---|---:|---|
| 2689 / 33, GSM8K | Success | 0.506 | The time calculation matches the reference under the source's intended reading of the percentage. The accepted final number is consistent with that calculation. |
| 2803 / 147, GSM8K | Failure | 0.769 | The response replaces the stated one-half share with 15%. Correct shares give total revenue 131,250. This is a reading error before the arithmetic, not a parsing failure. |
| 2880 / 224, MATH level 5 | Success | 0.594 | The response updates which side is longer after each fold and obtains the reference value. The source's level-5 label does not imply that every item is hard for this solver. |
| 2882 / 226, MATH level 5 | Failure | 0.501 | The response derives the right circle constraint but overcounts its integer points, includes the fixed endpoints, and counts each remaining diagonal twice. There are 12 integer points, then 10 eligible points and 5 opposite pairs. The rejected answer is a real counting failure. |
| 3120 / 464, MMLU math | Success | 0.572 | The final option matches the multinomial calculation. Some intermediate prose contradicts the expression, so answer correctness does not certify each reasoning step. |
| 3072 / 416, MMLU math | Failure | 0.777 | Confirmed reference problem under the usual meaning of the symbols. The submitted option is True/False; the official option is False/True. The parser correctly compares the letters, but the reference reverses the mathematical truth values. See the proof and sensitivity below. |
| 3430 / 774, MMLU science | Success | 0.990 | The final astronomy option matches the reference. This is one accepted factual answer, not evidence about calibration by itself. |
| 3261 / 605, MMLU science | Failure | 0.916 | The response denies geographic separation even though the scenario says the ponds are disconnected. This is a direct reading inconsistency. The source also lacks an explicit question, so the intended inference about reproductive isolation is not fully stated. Retain the official outcome and flag the context limitation. |

## Independent reference check

For record 3072 (original test index 416), the frozen question and official option
match the original source record. This is a different item from the previously
flagged ring-convention question at original index 415.

An additive ring homomorphism is injective if and only if its kernel is zero:
if the images of two elements agree, their difference is in the kernel. A zero
kernel therefore makes the two elements equal. The converse follows from
injectivity. This argument does not depend on whether rings must have an identity.
The theorem also appears in
[Karen E. Smith's course notes](https://sites.lsa.umich.edu/kesmith/wp-content/uploads/sites/1309/2024/07/RingHomomorphism2018.pdf).

With the usual rational and real number sets, the rationals are not an ideal of
the reals. They contain 1, but multiplication by the real number sqrt(2) leaves
the rational set. These checks give True/False, which is the submitted option C.

The post-hoc check preserves the primary 800-question official-label result.
Excluding this item from both solvers and every method leaves the 1.7B MMLU-math
overestimate at **32.30 pp** (199 questions). Excluding it together with the prior
math convention flag leaves **32.08 pp** (198 questions). The new reference issue
does not explain the large error. Details and unchanged primary hashes are in
`reference_diagnostics.json`. No labels, model weights or primary metrics changed.

## What this sample supports

It shows real reading and counting failures, an answer that is correct despite
inconsistent intermediate prose, and one independently verified reference issue.
It does not establish the prevalence of these categories. Recorded parsing
failures and reference errors are separate issues. The primary score still uses
the fixed official references; sensitivity checks are reported separately.
