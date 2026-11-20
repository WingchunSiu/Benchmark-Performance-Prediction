# Training-data experiment — 28 October 2026

## Question
Which training examples make Qwen3-8B success probabilities more accurate on new math questions?

Use the working layer-24 linear predictor to isolate the effect of training data. Compare equal-size training sets from ordinary word problems, easy competition math, harder competition math, broad math, and a mixture. Then test the value of combining the available records.

## Collection
- Fixed Qwen3-8B revision and the pilot's successful 8,192-token answering policy; non-thinking, temperature 0.7, top-p 0.8, top-k 20.
- 2,400 training questions: 800 GSM8K, 800 MATH levels 1–2, 800 MATH levels 3–5. Two independent sampled answers per question.
- Development: 200 questions from represented families plus 60 geometry questions. Six answers per question.
- Test: 350 questions from represented families plus 150 counting/probability questions. Six answers per question.
- Training MATH families: algebra, intermediate algebra, number theory, prealgebra, precalculus. Geometry informs development selection; counting/probability is reserved for testing.
- Official test questions remain outside training/development. Select source/topic/level strata before outcomes; exclude previous pilot questions and duplicate normalized stems globally.
- Keep source revisions, original reference solutions, exact prompts, responses, seeds and stopping reasons on Modal. Extract internal vectors using the identical generation prompt.

## Label quality
Check that reference final answers parse and compare equal to themselves before collection. Grade only the final complete boxed answer using math-verify 0.8.0. Retain separate flags for missing/unparsed answers and token-limit endings. Inspect a fixed random sample of successful/failed training and development outputs, plus flagged cases. Fix checker bugs by regrading all applicable records; retain original outputs and revision history.

## Training comparison
At 800 questions and 1,600 answers per condition: GSM8K; easy math; harder math; broad math (400 easy + 400 harder); mixture (400 GSM8K + 200 easy + 200 harder). Additional scale conditions: all 1,600 math and all 2,400 questions.

For each question, fit the number of successes out of the number of sampled answers with a logistic predictor. Give each question equal total weight. Train-only feature scaling; L2 regularization chosen from C = 1e-5, 1e-4, 1e-3, 1e-2, 1e-1. Select using the average of development familiar-family macro NLL and geometry NLL. A macro average weights each family equally. Fix test predictions before test scoring.

Comparators: constant training success rate, input length features, TF-IDF word features, and final-layer internal vectors. TF-IDF records which words occur and how distinctive they are across questions.

## Reading the results
Report probability loss (NLL and Brier), predicted versus observed success, success/failure ranking, and probability bins. Show ordinary word problems, familiar math families, unseen counting/probability, and source difficulty groups separately. Compare methods on identical questions; confidence intervals resample questions with all their answers together.

Use development errors to choose a focused follow-up: collect additional relevant failures, diversify mathematical structures, or increase repeated answers where success varies. Retain the strongest data recipe and validate it on the reserved test questions.

## Quality decision before fitting

The early random review identified one ambiguous training word problem (cloud index 302), involving per-task versus total pay. Exclude both answers to this question from fitting. Match each controlled training condition to the smallest eligible pool, 796 questions after the completed pre-fit audit. Full-data conditions retain all other eligible records. Exact exclusions and reasons are in `quality_decisions.json`; collected records remain intact.

## Equal-answer-budget comparison

Before fitting, add two layer-24 conditions using the collected training outcomes: one answer per question across 2,388 questions (796 per source/difficulty pool), versus two answers each for 1,194 questions (398 per pool). Both use 2,388 generated answers. The first sample is selected consistently for the one-answer condition. Development selection and all evaluation remain shared. This tests whether the next collection budget should prioritize question coverage or repeated observations.

The fuller pre-fit audit quarantined three additional training word problems (399,775,778) for ambiguous recurrence, unit of price, or an unspecified exact quantity. All four exclusions are training-only. It also identified a systematic percentage-unit grading mismatch; apply the question-aware correction to all splits before fitting and scoring. Record changed grades explicitly.

As a diagnostic comparison, fit the same full-data predictor on the pre-correction percentage labels using identical eligible questions. Score it against the corrected evaluation labels. This measures the effect of the discovered grading issue. This known-bug comparator is excluded from final model selection.
