# Fixed-head evaluation — November 6, 2026

The answering model is the pinned Qwen3-8B, in non-thinking mode. The primary predictor is the original final-layer logistic head trained on 2,396 mathematics questions.

No predictor was trained, calibrated, or selected during this evaluation. The paused 8,000-question expansion was not resumed.

## New fixed question set

The run contains 800 questions and 1600 generated answers. Each group has 200 questions. MMLU has 50 questions per subject. The two MMLU groups use the same four-choice prompt template.

Scores describe these fixed project subsets. They are not official full-benchmark scores.

Question selection and all predictions were saved before answer generation. Official source revisions and file hashes are recorded in `prepare.json`. Exact text matches with the recorded controlled training, development, evaluations, and pilots were excluded.

The benchmark families were known before this run. Historical public MMLU data were used in other project experiments. This run adds new controlled-policy outcomes, not new-source evidence.

| Group | Predicted success | Observed success | Error | 95% question interval for error | Rollout SE, fixed questions |
|---|---:|---:|---:|---|---:|
| GSM8K | 94.28% | 95.25% | -1.0 pp | [-3.5, +1.8] pp | 0.56 pp |
| MATH level 5 | 73.51% | 66.25% | +7.3 pp | [+2.2, +12.5] pp | 1.44 pp |
| MMLU math | 86.94% | 88.75% | -1.8 pp | [-5.2, +1.7] pp | 1.15 pp |
| MMLU science | 89.26% | 90.50% | -1.2 pp | [-4.6, +2.4] pp | 1.00 pp |

Positive error means overestimation. The score forecast uses raw probabilities. NLL and Brier use the existing [0.005, 0.995] bounds.

![Evaluation overview](/Users/michaelx/school/cs467/project/experiments/controlled_math/four_group_eval/evaluation_overview.png)

Question intervals resample whole questions and preserve repeated answers. MMLU resampling preserves subject allocation. These intervals concern the source populations represented by the selected questions. The separate rollout SE estimates sampling error for the exact fixed questions, assuming independent answers. It is not a grading-error estimate.

## Probability quality and baselines

| Fixed method | Equal-group NLL | Brier | Mean absolute group score error |
|---|---:|---:|---:|
| Original final-layer head | 0.3533 | 0.1063 | 2.82 pp |
| Original layer-24 head | 1.3177 | 0.3687 | 35.94 pp |
| Length/count baseline | 0.4154 | 0.1229 | 6.73 pp |
| Word-feature baseline | 0.4330 | 0.1230 | 6.99 pp |
| Training-rate constant | 0.4433 | 0.1306 | 8.34 pp |

| Group | Final-head NLL | Constant NLL | Paired NLL difference, 95% interval | AUROC, 95% interval | Failed answers |
|---|---:|---:|---|---|---:|
| GSM8K | 0.1841 | 0.2003 | -0.0162 [-0.0406, +0.0126] | 0.690 [0.517, 0.831] | 19 / 400 |
| MATH level 5 | 0.5874 | 0.9007 | -0.3133 [-0.4212, -0.2086] | 0.731 [0.664, 0.794] | 135 / 400 |
| MMLU math | 0.3214 | 0.3573 | -0.0359 [-0.0813, +0.0069] | 0.724 [0.647, 0.795] | 45 / 400 |
| MMLU science | 0.3203 | 0.3150 | +0.0052 [-0.0238, +0.0315] | 0.573 [0.445, 0.694] | 38 / 400 |

Negative NLL difference favors the final-layer head. AUROC intervals use 500 whole-question bootstrap draws. They do not include predictor training variation.

## Task-level probability and aggregate score

| Group | Probability-average forecast | Hard-threshold forecast | Observed score | First-answer-only observed score |
|---|---:|---:|---:|---:|
| GSM8K | 94.28% | 100.00% | 95.25% | 95.50% |
| MATH level 5 | 73.51% | 87.00% | 66.25% | 66.00% |
| MMLU math | 86.94% | 98.50% | 88.75% | 92.00% |
| MMLU science | 89.26% | 100.00% | 90.50% | 89.00% |

The hard-threshold forecast counts predictions above 0.5. It is a descriptive comparator. The first-answer calculation reuses one pre-specified answer per question. It is a sampling sensitivity check, not a new trained predictor.

## Within-group risk ranking

| Group | Predicted-risk quartile, lowest success first | Mean predicted success | Observed success | Questions |
|---|---:|---:|---:|---:|
| GSM8K | 1 | 86.22% | 92.00% | 50 |
| GSM8K | 2 | 94.51% | 93.00% | 50 |
| GSM8K | 3 | 97.25% | 98.00% | 50 |
| GSM8K | 4 | 99.13% | 98.00% | 50 |
| MATH level 5 | 1 | 45.81% | 43.00% | 50 |
| MATH level 5 | 2 | 69.14% | 58.00% | 50 |
| MATH level 5 | 3 | 84.31% | 78.00% | 50 |
| MATH level 5 | 4 | 94.78% | 86.00% | 50 |
| MMLU math | 1 | 70.30% | 78.00% | 50 |
| MMLU math | 2 | 85.99% | 87.00% | 50 |
| MMLU math | 3 | 93.49% | 92.00% | 50 |
| MMLU math | 4 | 97.97% | 98.00% | 50 |
| MMLU science | 1 | 81.16% | 86.00% | 50 |
| MMLU science | 2 | 88.20% | 92.00% | 50 |
| MMLU science | 3 | 92.11% | 90.00% | 50 |
| MMLU science | 4 | 95.58% | 94.00% | 50 |

Quartiles are formed from predictions only, within each group. The per-question labels do not select the bins. Quartile differences are descriptive and have not been used for fitting.

## Outcome quality

| Group | Answers | Truncated | Unparsed final answer | Missing box | Percent-unit corrections | Canonical MC disagreements / checked |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 400 | 0 | 0 | 0 | 12 | — |
| MATH level 5 | 400 | 17 | 14 | 14 | 0 | — |
| MMLU math | 400 | 1 | 1 | 1 | 0 | 0 / 312 |
| MMLU science | 400 | 1 | 0 | 0 | 0 | 0 / 374 |

Truncated and unparsed answers remain in the score under the original policy. Canonical MMLU answers are independently checked with direct option-letter comparison. Parser agreement does not establish that every source reference is correct.

A bounded manual review is recorded in `manual_audit.md`.

## Source-context sensitivity

The manual review flagged one ring-convention question and one chemistry question with an absent instruction. These are ambiguity flags, not demonstrated parser errors. The primary 800-question official-label result is retained.

| Group | Primary questions | Sensitivity questions | Primary score error | Sensitivity score error |
|---|---:|---:|---:|---:|
| GSM8K | 200 | 200 | -1.0 pp | -1.0 pp |
| MATH level 5 | 200 | 200 | +7.3 pp | +7.3 pp |
| MMLU math | 200 | 199 | -1.8 pp | -2.3 pp |
| MMLU science | 200 | 199 | -1.2 pp | -1.7 pp |

The post-hoc exclusion is applied to every frozen method. It changes each affected MMLU mean error by less than 0.5 pp. Hard-math results are unchanged. The remaining questions receive equal weight; the affected MMLU subject has 49 questions instead of 50. The eight-outcome audit does not estimate the prevalence of reference issues.

## Predefined subjects and topics

| Group | Subject/topic | Questions | Predicted | Observed | Error | 95% question interval |
|---|---|---:|---:|---:|---:|---|
| MATH level 5 | algebra | 29 | 91.86% | 86.21% | +5.7 pp | [-3.5, +16.9] pp |
| MATH level 5 | counting_and_probability | 28 | 68.28% | 69.64% | -1.4 pp | [-15.9, +14.3] pp |
| MATH level 5 | geometry | 28 | 58.81% | 48.21% | +10.6 pp | [-4.7, +26.5] pp |
| MATH level 5 | intermediate_algebra | 29 | 65.33% | 41.38% | +24.0 pp | [+8.1, +39.7] pp |
| MATH level 5 | number_theory | 29 | 82.36% | 81.03% | +1.3 pp | [-9.5, +13.6] pp |
| MATH level 5 | prealgebra | 29 | 83.11% | 79.31% | +3.8 pp | [-7.6, +16.1] pp |
| MATH level 5 | precalculus | 28 | 63.81% | 57.14% | +6.7 pp | [-7.8, +22.2] pp |
| MMLU math | abstract_algebra | 50 | 85.60% | 76.00% | +9.6 pp | [-0.7, +20.1] pp |
| MMLU math | college_mathematics | 50 | 79.91% | 89.00% | -9.1 pp | [-15.4, -2.0] pp |
| MMLU math | elementary_mathematics | 50 | 96.59% | 100.00% | -3.4 pp | [-4.2, -2.7] pp |
| MMLU math | high_school_mathematics | 50 | 85.64% | 90.00% | -4.4 pp | [-10.2, +2.1] pp |
| MMLU science | astronomy | 50 | 89.76% | 94.00% | -4.2 pp | [-9.0, +1.7] pp |
| MMLU science | high_school_biology | 50 | 88.86% | 96.00% | -7.1 pp | [-11.7, -0.7] pp |
| MMLU science | high_school_chemistry | 50 | 91.59% | 90.00% | +1.6 pp | [-5.0, +9.3] pp |
| MMLU science | high_school_physics | 50 | 86.84% | 82.00% | +4.8 pp | [-3.8, +14.6] pp |

These metadata groups were fixed before grading. Intervals are pointwise and sample sizes are smaller than the main panels. No subgroup result selects or changes the predictor.

## Training data and feature diagnostics

| Training cohort | Questions | Successful answers | Failed answers | Questions with a failure |
|---|---:|---:|---:|---:|
| gsm8k | 796 | 1515 | 77 | 53 |
| easy_math | 800 | 1562 | 38 | 28 |
| harder_math | 800 | 1322 | 278 | 189 |

Class imbalance and topic coverage are separate. Natural high success is not itself a defect. This evaluation does not test a balancing intervention.

| New group | Standardized feature RMS, mean | Nearest training cosine similarity, mean |
|---|---:|---:|
| GSM8K | 1.033 | 0.971 |
| MATH level 5 | 0.853 | 0.985 |
| MMLU math | 1.169 | 0.931 |
| MMLU science | 2.051 | 0.773 |

Distances are descriptive. They do not establish that representation shift caused score errors. The layer-24 and final-layer heads also use different regularization settings, so their comparison does not isolate a layer effect.

## Earlier evaluations

These results reuse previously studied tests. They are a retrospective audit, not new independent evidence.

| Evaluation | Questions | Question-weighted NLL | Equal-group NLL | Probability-average score MAE | Threshold-at-0.5 score MAE |
|---|---:|---:|---:|---:|---:|
| first_test | 500 | 0.2705 | 0.2798 | 2.98 pp | 9.33 pp |
| broader | 1051 | 0.2926 | 0.3053 | 4.80 pp | 6.91 pp |
| fresh500 | 500 | 0.2965 | 0.2965 | 3.02 pp | 7.25 pp |

The first test uses seven topic/source groups in this audit. Its equal-group NLL is not the original question-weighted NLL. The broader test uses nine panels; the later test uses five.

| Earlier broader-test group | Predicted | Observed | Error | 95% question interval for error |
|---|---:|---:|---:|---|
| aime | 40.79% | 23.33% | +17.5 pp | [+9.8, +24.3] pp |
| arc_challenge | 90.55% | 95.97% | -5.4 pp | [-8.2, -2.0] pp |
| asdiv | 98.52% | 97.50% | +1.0 pp | [-0.9, +3.4] pp |
| deepmath | 78.35% | 71.50% | +6.9 pp | [+1.2, +12.7] pp |
| gsm8k_fresh | 95.37% | 96.25% | -0.9 pp | [-3.3, +2.2] pp |
| math_counting | 84.65% | 87.50% | -2.8 pp | [-7.2, +1.3] pp |
| math_familiar | 89.03% | 86.75% | +2.3 pp | [-2.8, +7.7] pp |
| math_geometry | 75.69% | 77.00% | -1.3 pp | [-6.7, +4.4] pp |
| svamp | 98.23% | 93.12% | +5.1 pp | [+2.1, +8.7] pp |

## What this run establishes

- It measures the fixed predictor on additional questions under the recorded answering policy.
- It compares aggregate score error with probability quality and within-group ranking.
- It expands the small same-format MMLU diagnostic to 200 questions per domain group.
- It records associations with training coverage and feature distances. These associations are not causal explanations.
- It does not test a smaller solver, a new checkpoint, training-data rebalancing, a new head, or a new calibration method.

No choice of predictor, representation, or training recipe was made from the new test labels.

## Artifacts

- `protocol.json`, `prepare.json`: fixed settings, source versions, exclusions and hashes.
- `evaluate.json`: new aggregate results and grading diagnostics.
- `historical_review.json`: retrospective metrics on the earlier tests.
- `feature_audit.json`: training counts and descriptive feature diagnostics.
- `subgroup_audit.json`: predefined subject/topic summaries.
- `reference_flags.json`, `reference_sensitivity.json`, `manual_audit.md`: bounded reference-context review and separate sensitivity.
- Remote run: `/runs/cs467-evaluation-20261106-v1`.
- Raw questions, responses, model weights and feature arrays remain on the Modal volume.

