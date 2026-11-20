# Same-model data expansion and IDBD comparison

30 October 2026. Continue pre-execution probability prediction with frozen Qwen3.5-9B, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.

## Data

Retain the 2,396 audited training questions from the earlier mathematics study, but regenerate outcomes with this solver. Add 1,604 distinct DeepMath questions: 4,000 training questions total. Preserve the old 260 development and 500 test questions, add 200 disjoint DeepMath development and 200 test questions, and retain 60 external AIME questions. Total: 460 development and 760 test questions. Training questions get two attempts; development/test questions get four. Source questions, splits and hashes are fixed before generation. Exclude historical evaluation and pilot questions from new training selection.

All formal math attempts use thinking enabled, temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5, repetition penalty 1.0 and 8,192 output tokens. These are the model author’s general-thinking sampling settings. The first training-only pilot used the coding setting (temperature 0.6, no presence penalty): 9 of 24 answers exhausted the budget, including 3 of 8 elementary word-problem answers. Its completed answers were correct. That pilot is archived separately; it is not part of the formal labels. The policy was revised before generating any development/test outcomes. SWE keeps its published execution policy. Only attempts with valid final evaluation count as labels. Reuse the 795 filtered SWE attempts across 50 distinct tasks; report that task count separately from the expanded mathematical task count.

## Main comparisons

First restore mathematics prediction against training-rate and text baselines. Compare the earlier 2,396-question recipe with all 4,000 questions, using identical test questions and features. Then compare math-only, SWE-only and equal-domain-weight joint supervision on the existing five SWE task folds. Every repeat of a task remains in one fold. Math test questions are excluded from all fitting and selection.

Use the final normalized layer at the last prompt token as the primary representation, preserving the original feature convention. Keep solver parameters frozen. Fit the established L2-penalized logistic head as the primary method.

## IDBD

Implement the published linear squared-error IDBD algorithm (Sutton, 1992), not an invented NetworkIDBD reconstruction. Include a fixed-learning-rate least-mean-squares (LMS) control with the same inputs, squared-error objective, initialization and example order, plus batch ridge regression under that objective. All predictions are clipped to the same probability interval when scored. This separates learning-rate adaptation from changing the loss function.

Use development examples for hyperparameters; use three training-order seeds to measure stability. Report probability log loss and task-frequency error on held-out examples, along with train/test gaps and equal-task aggregate forecast error. Hyperparameters and data-order seeds are recorded. Validate the implementation against a scalar reference and check that zero meta-learning rate reproduces LMS.

All hidden-feature methods standardize each coordinate using training examples, then divide by the square root of feature dimension. This rescales the old standardized linear head without changing its function class. Logistic regularization is selected from C = 10, 100, 1,000, 10,000, 100,000 with total example weight one. Ridge uses alpha = 1, 0.1, 0.01, 0.001, 0.0001. Linear IDBD and LMS use 20 shuffled passes, initial learning rate 0.01, 0.1 or 0.3; IDBD meta-learning rate is 0.01, 0.1, 1, 10 or 100. The two larger values were added after the existing 8B training diagnostics showed almost unchanged feature learning rates at the smaller values, before generating the 9B evaluation outcomes. IDBD meta-updates are limited to ±2 and log learning rates to [-10, 2] for numerical stability. LMS is the same implementation with zero meta-learning rate. Predictions are clipped to [0.005, 0.995] for every method. Each training question contributes its observed success fraction with equal question weight; repeats improve the target estimate rather than increase the number of independent questions.

Select mathematics settings by equal-group development log loss. Repeat selected online settings with three fixed example-order seeds. For SWE-only heads, select settings with three inner task folds inside each of the five existing outer folds. For joint heads, retain settings selected on mathematics development data and give mathematics and SWE equal total weight. Online joint training interleaves each math pass with an equally sized sample of the SWE training tasks. The enlarged mathematics set and optimizer are therefore explicit, separately reported factors. The bias starts at the training success rate (domain-balanced for joint training).

For thinking-enabled math generation, score the boxed answer in the final response after the closing thinking tag. Exhausting the solver's token budget without a final answer is an observed failure under the fixed answering policy. Exceptions in the scoring process are saved separately as unscored attempts. The reference mathematical expression must parse before a question is admitted.

The representation and supervision remain fixed across optimizer comparisons. More mathematics supervision and IDBD are separate experimental factors. No BFCL whole-conversation outcomes enter this experiment.

Reference: https://cdn.aaai.org/AAAI/1992/AAAI92-027.pdf

The counting/probability MATH panel retains its historical split ID, but new DeepMath training can cover these topics. We therefore call it the MATH counting/probability panel, not an unseen-subject test for the expanded recipe. AIME remains a separate evaluation source; SWE is the cross-domain transfer test. A character-ngram overlap audit found one pair above 0.90 similarity: distinguishable balls / indistinguishable boxes versus the reverse. These are different mathematical problems, so both are retained.

Sampling reference: https://huggingface.co/Qwen/Qwen3.5-9B#best-practices . The published SWE trajectories retain their original coding configuration.

Before any formal 9B results were available, we added a primary joint-logistic comparison with regularization selected on three inner SWE folds inside the unchanged five outer folds. It uses the identical C grid and inner fold seeds as SWE-only logistic. Mathematics and SWE retain equal objective weight. `joint_tuned` runs after the main pipeline; the original math-selected joint settings remain an explicit transfer diagnostic. This prevents attributing an unsuitable transferred regularization setting to the mathematics data.

Collection parallelism increased from four to eight H100 workers after saving at least 1,408 questions. All saved records are reused, with a global completed-index check before repartitioning the remaining questions. Model, prompts, sampling distribution, question-specific seeds, and answer counts are retained.

Training-reference correction: question157 originally labeled500 grams says two people each make9 cakes with100g flour per cake and400g already available. The corrected reference is1400g. The original reference and arithmetic justification are saved in quality_decisions.json; prompts and features are unchanged.

After the user questioned GPU concurrency, the eight-worker app was stopped and remaining collection resumed with a hard maximum of two GPU containers. The eight logical partitions run in a queue; they do not imply eight GPUs. All committed records are reused.
