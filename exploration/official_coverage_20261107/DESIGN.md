# Prospective label-coverage study — November 7, 2026

## Problem and first-principles argument

The current predictor is trained on mathematics outcomes. In archived custom
diagnostics, its science forecasts are too high, while its mathematics development
mean has little bias. A predictor estimates a relation between prompt features
and success from the labels it sees. New subjects can change both the distribution
of features and the relation to success. A single mathematics calibration offset
does not supply examples of those relations in other subjects.

Test whether broader **label coverage** improves predictions on whole subjects
excluded from predictor training and development. This is a controlled refinement
of the training recipe, not a new head architecture. Fix label budget, features,
head families, shared development set, benchmark protocol, and question identities
across solvers. No test outcomes exist in this run when this plan is written.

## Fixed design

- Benchmark: MMLU-Pro, pinned author local generative CoT implementation and pinned
  dataset. Use author prompt construction, exemplar backoff, generation parameters,
  answer extraction and scoring unchanged. No chat template. Exact pins and file
  hashes are in `official_sources.json`.
- This is a predeclared category subset, not the full 14-category benchmark score.
  MMLU-Pro has appeared in earlier project work with custom protocols; disclose
  that source history. All outcomes here are collected anew under the author code.
- Predictor train A: 600 math questions. Train B: 200 math (nested in A),
  200 chemistry, 200 engineering. Both have 600 binary labels per solver.
- Shared dev: 60 math, 60 chemistry, 60 engineering, disjoint from both trains.
- Test: 256 biology and 256 physics. Neither subject supplies predictor labels or
  tuning outcomes. The official five-shot demonstrations remain part of each
  solver prompt, including test-subject demonstrations.
- Sample once by fixed seed before outcomes, without using correctness or
  difficulty filters. Exclude previously reserved question stems before sampling.
  Block exact normalized stem duplicates across selected records. Do not remove
  or regrade questions after generation. Keep all selected questions.
- Solvers: Qwen3-1.7B and Qwen3-8B at the existing project weight revisions.
  Fit separately with each solver's own outcomes; same questions and split roles.
- One greedy official answer per question; 1,692 unique outcomes per solver.
- Features: final normalized hidden state at last prompt token, BF16 forward,
  stored FP16. Full exact official prompt, no generated answer as input.
- Both label recipes share an unlabeled transform fit only on the 1,000-question
  training union, never dev/test. Both recipes therefore see the same unlabeled
  covariates. Compare L2 logistic heads; select C by equal-category dev NLL.
- Controls: each recipe's own training-rate constant, length/count features,
  and TF-IDF. No outcome resampling or class balancing. Same dev for all recipes.
- Freeze fitted heads and all test forecasts before generating test answers.

## Primary question and decision rule

Primary endpoint: mixed-minus-math change in held-out test NLL for the feature
head, macro averaged over biology and physics. Negative is better. Report the
paired 95% question-bootstrap interval. The preregistered operational support
criterion is a negative upper bound in **both** solvers. A difference in one
solver is a solver-specific result.

Also report each head's NLL minus its own training-rate constant. If mixed labels
only improve the constant to the same extent, interpret the gain as better
base-rate information. A more negative head-minus-constant change supports an
additional question-feature contribution. Report the size interaction rather
than assuming small solvers must benefit more.

Secondary endpoints: per-category score forecast, signed and absolute score
error, Brier, AUROC, reliability bins, dev selection tables, official extraction
fallback frequency and length-limit termination. Use stable raw-logit NLL; no
arbitrary probability clipping. Bootstrap 2,000 paired draws within test category;
these intervals condition on the fitted heads and the sampled training recipe.

If coverage does not help, inspect train/dev/test discrimination, simple baselines
and feature distribution summaries before selecting another intervention. Keep
the same official scores. This study changes the data recipe, not the benchmark.

## Execution and provenance

At most two A100-80GB GPUs, one per solver. Raw questions, answers, arrays,
tokenizers, weights and fitted heads stay on Modal volumes. Local artifacts are
code, versioned configuration, aggregate results, verification and figures.
Commit remote progress after each category. Record source/code/split/feature/head
hashes and a pre-test prediction lock. Author `save_res` uses random guesses for
unparsed answers and is called twice; preserve this behavior and reconstruct the
second returned pass for binary labels with exact RNG-state checks.

This study does not fulfill the course's additional nonlinear-method requirement;
that remains a separate method decision after this evidence.
