# Balanced success-prediction experiment

27 October 2026. The goal is better probability prediction for one fixed Qwen3-8B model. This is the next experiment after the historical MMLU layer study.

## Hypothesis

The layer-24 vector contains useful information, but the current predictor has learned too narrow a relationship between that information and success. Broader, consistently scored training outcomes may improve transfer. At a matched question budget, compare narrow training with a mixture of task types before attributing improvement to diversity.

## What balanced means

Difficulty and familiarity are distinct axes. Report each evaluation group separately and an equal-group average; also report the natural-distribution average. Do not enforce a 50/50 success/failure outcome ratio.

- ID: new questions from source/task families represented in the new predictor's training set.
- OOD: whole task families or sources reserved from that training set. This says nothing about the answering model's pretraining exposure.
- For MATH, use published levels 1–2, 3, and 4–5 as lower/middle/higher source difficulty. These are not asserted to equal Qwen's difficulty.
- Preserve QA alongside free-response math. Previously studied MMLU results remain a historical reference; new final-confirmation claims must come from reserved questions, not rebranding the repeatedly inspected MMLU test as untouched.
- Retain medium questions; neither only easy questions nor only difficult competition questions represents the intended use.

## First implementation

A development-only pilot samples 24 GSM8K training questions and 24 MATH training questions (six at each level 1, 2, 4, 5). Sampling is uniform within those predeclared groups, seed 4671027. Four stochastic answers per question. All pilot question hashes will be excluded from later confirmation sets. Pilot questions do not define ID/OOD evaluation; they test collection feasibility, success variation, truncation, and grading.

Pinned model: Qwen/Qwen3-8B, revision b968826d9c46dd6066d109eabc6255188de91218. Thinking disabled. Temperature 0.7, top-p 0.8, top-k 20. Same explicit boxed-answer instruction for both sources. Version 1 allows 2,048 output tokens. Version 2 reruns every question with an 8,192-token limit after the first pilot revealed truncation. These are two distinct answering policies and their labels must not be silently pooled.

Scoring: math-verify 0.8.0 checks only the final complete boxed answer against the reference. Missing final answers count as failures under this format policy, with truncation and parsing status reported separately. Raw traces remain available for manual checks. Version 1 was regraded with this stricter extraction rule; aggregate successes were unchanged. Neither run trains a new predictor.

## Full experiment after pilot

1. Freeze the answering policy after auditing pilot outputs. Preserve both prior pilot versions.
2. Create a question manifest before new generation. Start near 4,000 training / 500 development / 1,000 test questions, subject to available disjoint groups. Use official source split boundaries, question-stem deduplication, and whole-family exclusions. Count examples in all difficulty-by-familiarity cells before generation. Existing historical tests stay supplementary.
3. Collect 1–2 answers per training question initially and 8 per development/test question. Estimate question success as correct answers / samples. Eight samples still have substantial uncertainty; assess aggregate probability loss across questions rather than treating each fraction as exact truth. If results vary strongly by sample count, add samples to a fixed development subset.
4. Extract question-only layer-24 and final-layer vectors with the exact new answering prompt. Retrain both predictors on the new outcomes. Do not pretend that historical labels describe the new sampling policy.
5. Compare constant probability, final-layer logistic regression, and layer-24 logistic regression. Compare narrow versus diverse training at equal question budget and with fixed validation selection.
6. Test one small nonlinear residual head on layer-24 features. Keep the linear result as a comparator. Select capacity/regularization on development data; earlier historical-data nonlinear heads did not improve, so improvement is an empirical question.
7. Lock predictor choices and test predictions before reading final test outcomes. Report NLL (probability penalty), Brier (squared probability error), AUROC (success/failure ranking), predicted/observed averages, and reliability bins. For repeated samples, bootstrap by question, not by answer. Report each task/difficulty group and both equal-group and natural-weight averages.

## Decision rule

A useful result is lower probability error on reserved groups at matched training budget, not just an improved overall success-rate estimate. A new method should beat the layer-24 linear baseline without a large regression on familiar groups. If diversity improves ranking but leaves a probability offset, diagnose the affected families on development data before changing the head.

## Reproduction and storage

Run `modal run --detach experiments/controlled_math/collection_pilot/remote_pilot.py` for the 2k-token pilot and `modal run --detach experiments/controlled_math/collection_pilot/remote_pilot_long.py` for the 8k-token pilot. Run `--stage grade` to apply the current final-answer checker without generating again. Existing completed stages are reused.

Modal volume: cs467-public-outcomes-20261023. Run directories: /runs/cs467-balanced-math-20261027-v1 and -v2. Cache: cs467-self-success-cache. Only code, logs, and aggregate summaries are local. No unrelated Modal apps are touched.

## Executed follow-up — 28 October 2026

The controlled training-data comparison is complete in `../data_recipe/RESULTS.md`. It collected 3,160 questions and 9,360 answers, audited labels, compared matched training recipes, and tested question coverage versus repeated sampling. Mixed task/difficulty coverage and broader question coverage improved prediction. Use that experiment as the current data-development baseline.
