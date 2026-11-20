# Training-data audit

28 October 2026. Review was performed before predictor fitting and held-out test scoring. Raw review records remain in the Modal run directory.

## What the review improved

An initial random sample of 16 answers identified an ambiguous word problem. A further sample of 12 recorded successes and 12 recorded failures exposed a systematic percentage-unit mismatch. In questions explicitly asking for a percentage, a reference of `20` and a model answer of `20%` describe the same answer. Generic symbolic comparison interpreted the latter as the fraction 0.2. The question-aware correction removes the explicit percent unit for this narrowly defined comparison and records every changed grade.

The correction changed 18 of 4,800 training answer labels. Training references, original checker decisions, corrected decisions, and outputs are retained together. The same rule is applied to every split.

Four ambiguous GSM8K training questions were quarantined before fitting. Their ambiguity concerns pay per task versus total pay; cumulative savings versus increasing monthly deposits; unit versus total price; and an exact average requested from an unspecified extra duration. The exclusions and individual reasons are recorded in `quality_decisions.json`. The eligible training set has 2,396 questions. Matched comparisons each use 796 questions.

## Useful learning examples

The reviewed math failures include an incorrect unit-vector calculation, an incorrect remainder, missing a complementary angle, reading a sinusoid's vertical shift incorrectly, and a one-unit error in a sum of palindromes. These examples offer specific failure patterns for the predictor to learn. Correctly graded successes include exact fractions, equivalent decimals, radicals, answer-choice letters, and a factor-tree question represented as diagram source code.

Long-output cases inspected in the initial flags often repeat brute-force candidates or the same calculation until the output limit. Retain the stopping reason separately from the final-answer grade. A complete correct boxed answer is accepted even when a later repetition reaches the limit; unfinished outputs without a final answer are graded as failures under the fixed collection policy.

## Data recipe signal

Before quality exclusions, the 800 easy MATH questions produced 38 failures in 1,600 answers; the 800 harder MATH questions produced 278 failures. These pools have the same question and answer budget. The broader pool supplies substantially more information about when Qwen fails while retaining many successful answers.
