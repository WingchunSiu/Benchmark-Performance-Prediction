# Qwen3-8B future-confidence pilot

2026-10-21. Exploratory, fixed-policy success forecasting with actual neural-head training. The original solver is frozen.

## Question and setup

Does training-only future-confidence supervision improve question-only predictions beyond outcome labels, probability smoothing and matched calibration? No new routing or RL policy is trained.

Solver: `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`, bf16 thinking mode; temperature0.6/top-p0.95/top-k20, maximum16384 output tokens, context18432. Formal runtime enables CUDA graphs. This is success under this finite generation budget, not an estimate of unrestricted reasoning capability.

Question pool: `TIGER-Lab/MMLU-Pro` at `b189ec765aa7ed75c8acfea42df31fdae71f97be`. 11591 eligible source questions, 448 disjoint local forecasting questions. Published benchmark test questions supply this new local forecasting dataset; these are not official benchmark scores or evidence about the solver's pretraining contamination.

| Forecast split | Questions | Answers | Success | Truncated | Mean output tokens |
|---|---:|---:|---:|---:|---:|
| train | 256 | 512 | 74.22% | 26 | 4906 |
| validation | 64 | 128 | 75.00% | 4 | 4372 |
| test | 128 | 512 | 78.71% | 16 | 4912 |

Compute amendment recorded at 2026-10-21T11:43:43.637309+00:00: after the first completed training chunk took 505.6s, the original 512/128/256-question plan was reduced to 256/64/128 before reading formal labels or validation/test outcomes. Model, sampling, and learning rules were retained. The original protocol and source selection are archived in `original_larger_plan/`; `budget_amendment.json` records the change.

The correct-option annotation and provided source rationales never enter solver or feature-extraction GPU payloads; the question and all answer choices are the normal solver input. Grade the final response after `</think>` by exact option equality; normalize harmless option wrappers. Truncated/no-final responses fail.

## Task-selection scouts

| Independent scout | Questions | Attempts | Success | Truncation |
|---|---:|---:|---:|---:|
| MATH | 32 | 64 | 92.19% | 4.69% |
| Omni-MATH | 16 | 32 | 40.62% | 40.62% |

Scouts are excluded from formal fitting. MATH/Omni scout execution was eager; formal generation uses CUDA graphs. Their timing must not be conflated.

## What was actually trained

Frozen Qwen3 layer24 residual features, fitted training-only PCA128, then LayerNorm→Linear64→GELU→Dropout0.1→Linear1/sigmoid. Each neural head has 8,577 parameters; selected predictions average three independently initialized heads. The 8B transformer weights are not fine-tuned in this pilot.

The post-solution teacher is a separately trained logistic probe. Five-fold question-group cross-fitting produces training-only teacher targets; scaler/PCA are refitted within each teacher fold. Its privileged input is unavailable to the student at inference. Student outcome supervision uses empirical two-rollout rates as noisy Binomial observations, not exact probabilities.

The new scalar readout is attached to a cached intermediate state; it does not replace the solver's vocabulary softmax. Text-only baselines are also fitted to this specific solver's outcomes. They are valid fixed-solver controls, but would need new labels or explicit policy conditioning after changing the solver.

Validation selected `smooth_0.5` and `future_4.0`. Future training adds MSE toward out-of-fold teacher probabilities to the same outcome BCE. Teacher-only supervision and equal validation Platt calibration are controls. Layer24 was fixed before formal outcomes, not selected on test.

## Held-out forecast results

| Question-only predictor | Raw Brier ↓ | Calibrated Brier ↓ | Raw NLL ↓ | Raw AUROC ↑ |
|---|---:|---:|---:|---:|
| Prior | 0.1696 | 0.1689 | 0.5233 | 0.500 |
| TF-IDF | 0.1766 | 0.1776 | 0.5351 | 0.593 |
| Linear probe | 0.1565 | 0.1581 | 0.4854 | 0.704 |
| Outcome MLP | 0.1545 | 0.1538 | 0.4823 | 0.705 |
| Smoothed MLP | 0.1555 | 0.1555 | 0.4839 | 0.694 |
| Future + outcome | 0.1540 | 0.1514 | 0.4821 | 0.710 |
| Teacher-only MLP | 0.1582 | 0.1558 | 0.4920 | 0.674 |

![Held-out Brier](figures/brier.png)

![Calibration](figures/calibration.png)

![Repeated outcome counts](figures/repeat_counts.png)

Repeated success counts are noisy observations, not exact probability labels. The dashed curve is a descriptive homogeneous-probability reference fitted to the test mean; no formal hypothesis-test p-value is claimed.

## Paired comparisons

| Comparison | Brier difference | Exploratory 95% CI |
|---|---:|---:|
| future_minus_outcome | -0.0006 | [-0.0104, +0.0081] |
| smoothing_minus_outcome | +0.0010 | [-0.0053, +0.0072] |
| teacher_only_minus_outcome | +0.0036 | [-0.0119, +0.0189] |
| future_calibrated_minus_outcome_calibrated | -0.0024 | [-0.0088, +0.0040] |
| smoothing_calibrated_minus_outcome_calibrated | +0.0017 | [-0.0013, +0.0048] |
| future_minus_smoothing | -0.0015 | [-0.0104, +0.0068] |
| future_calibrated_minus_smoothing_calibrated | -0.0041 | [-0.0110, +0.0026] |
| outcome_minus_constant | -0.0151 | [-0.0345, +0.0059] |
| outcome_minus_tfidf | -0.0220 | [-0.0471, +0.0022] |
| future_minus_tfidf | -0.0226 | [-0.0442, -0.0032] |

The selected future-supervised head is not clearly better than outcome-only in this held-out pilot; the paired interval spans zero. This run does not establish the proposed improvement.

The post-generation teacher obtains Brier 0.1430, AUROC 0.769. It has already seen the generated answer and is a privileged diagnostic, not a cheap predictor or a guaranteed upper bound for every student architecture.

Independent repeated outcomes estimate the irreducible question-only rollout Brier as 0.0254, exploratory95%CI [0.0124, 0.0404], using S(K−S)/(K(K−1)). The outcome-only head's estimated reducible probability-MSE component is 0.1291. A post-generation teacher can go below this question-only floor by observing realized randomness. The floor is not guaranteed cheaply attainable; finite-sample estimates are uncertain.

Intervals resample questions while holding fitted predictors fixed; they exclude training/selection uncertainty and are not adjusted for multiple comparisons. Direct interval estimates against the already-prespecified smoothing/text/prior controls were added before any test grading; `comparison_addendum.json` records their timing. Three heads per candidate are an ensemble, not three independent complete dataset repetitions. Tiny per-category counts are diagnostic only. Full category metrics and completed-only sensitivity are in `test_results.json`.

A better post-answer predictor does not guarantee better pre-answer supervision: it can observe details of the realized answer that the question-only student cannot recover. An arbitrary teacher probe can also introduce conditional bias. This experiment tests the recipe empirically; it does not establish that future confidence is an unbiased per-question probability target.

## Validation-only representation diagnostic

After locking the primary predictors, cached layer12/24/36 features were compared using the same training/validation questions and outcome-head procedure. These are exploratory validation results, not additional test-selected predictors. The primary layer24 test recipe was retained.

| Layer | Validation linear Brier | Validation outcome MLP Brier | Post-answer teacher Brier |
|---|---:|---:|---:|
| 12 | 0.1736 | 0.1794 | 0.1507 |
| 24 | 0.1826 | 0.1793 | 0.1486 |
| 36 | 0.1731 | 0.1729 | 0.1420 |

The primary outcome head's training Brier is 0.0971, compared with validation Brier 0.1793. This is a descriptive generalization gap, not proof that sample size is the only bottleneck.

## Qualitative label-quality finding

Validation question271 presents the element's period and periodic-table row as separate choices. The reference accepts only I (row); both Qwen answers choose C (period). The [Royal Society of Chemistry](https://edu.rsc.org/cpd/the-periodic-table/3010823.article) identifies rows as periods, supporting an equivalent-option ambiguity. The primary labels and fitted selection were retained. This single inspected case does not estimate a benchmark error rate. Details and discovery timing are saved in `label_quality_note.json`.

Consequently, the measured target is reference-checker acceptance under a fixed solver policy. It is not a direct measure of scientific correctness for every item. Subsequent data-quality auditing should be independent of which predictor made errors.

## Compute, integrity, and limits

Recorded generation work including scouts: 80.6 H100 minutes; feature-extraction jobs: 5.7 minutes; generated output tokens: 6,324,204. CPU head training took 5.0s. These are measured successful work components, not the Modal bill; startup/idle/network overhead and any interrupted uncommitted work are additional.

Verified: no repeated normalized question stems across forecasting splits, no cross-fit question overlap, identical formal generation configuration, model-selection lock before test generation, and test predictions saved before test grading. All raw outputs, exact token IDs, trained head weights, PCA transforms, seeds and hashes are retained.

Limits: one solver, one main workload, limited labels per question, automated parsing, finite output budget, and one dataset split. No claim of special self-knowledge, algorithmic novelty, preserved long-tail learning, or an RL improvement. A useful predictor can still be valuable without a privileged-self-knowledge advantage.

Reproduction commands: `README.md`. Planned method details and selection rules: `protocol.json`. Full fitted artifacts: `predictors.joblib`.
