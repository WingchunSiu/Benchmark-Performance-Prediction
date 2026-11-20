# Global calibration results

**Protocol classification — November 7:** Archived custom-protocol diagnostic. These runs use benchmark-source questions with custom generative prompts and checkers. Original and post-hoc scores are preserved separately. Formal benchmark comparisons follow the unchanged official evaluation implementation; custom regrading and prompt variants remain diagnostic results.

**November 7 answer-format audit update:** The MMLU scores below use the original strict checker. A separate audit recognizes explicit final-choice formats and recovers many correct 1.7B answers. Old MMLU-math success changes from 50.00% to 74.50%, reducing its bias from 32.53 to 8.03 pp; science changes from 62.25% to 70.00%. This also changes some baseline metric orderings. Read the [latest findings](../mmlu_dev_policy_20261107/FINDINGS.md) before interpreting these historical results as task-solving failures. Original numerical artifacts and model parameters remain unchanged.

A positive affine-logit transform is fitted on 260 existing mathematics development questions, with six outcomes each. The answering models, base heads, representations, questions and official labels remain fixed. Both model sizes and all three fitted heads get the same calibration opportunity.

The original development set already selected base-head C, and these test results have previously been examined. This is an exploratory comparison on fixed data, not an untouched confirmation test. No MMLU labels enter calibration fitting.

## Overall test results

| Solver | Method | NLL | Brier | Unclipped NLL | Four-group score MAE |
|---|---|---:|---:|---:|---:|
| Qwen3-1.7B | Representation head | 0.7694 | 0.2534 | 0.7694 | 19.17 pp |
| Qwen3-1.7B | Representation + calibration | 0.8173 | 0.2575 | 0.8178 | 19.29 pp |
| Qwen3-1.7B | Length/counts | 0.7278 | 0.2601 | 0.7278 | 17.17 pp |
| Qwen3-1.7B | Length/counts + calibration | 0.7023 | 0.2505 | 0.7023 | 14.32 pp |
| Qwen3-1.7B | TF-IDF | 0.7830 | 0.2783 | 0.7830 | 21.54 pp |
| Qwen3-1.7B | TF-IDF + calibration | 0.7626 | 0.2689 | 0.7626 | 19.50 pp |
| Qwen3-1.7B | Training-rate constant | 0.8131 | 0.2916 | 0.8131 | 22.53 pp |
| Qwen3-1.7B | Development-rate constant | 0.7402 | 0.2677 | 0.7402 | 18.54 pp |
| Qwen3-8B | Representation head | 0.3537 | 0.1064 | 0.3536 | 2.88 pp |
| Qwen3-8B | Representation + calibration | 0.3567 | 0.1069 | 0.3566 | 2.50 pp |
| Qwen3-8B | Length/counts | 0.4156 | 0.1229 | 0.4156 | 6.71 pp |
| Qwen3-8B | Length/counts + calibration | 0.4105 | 0.1220 | 0.4105 | 7.00 pp |
| Qwen3-8B | TF-IDF | 0.4111 | 0.1233 | 0.4111 | 6.92 pp |
| Qwen3-8B | TF-IDF + calibration | 0.4051 | 0.1219 | 0.4051 | 6.42 pp |
| Qwen3-8B | Training-rate constant | 0.4435 | 0.1306 | 0.4435 | 8.35 pp |
| Qwen3-8B | Development-rate constant | 0.4245 | 0.1273 | 0.4245 | 7.80 pp |

NLL and Brier use the preceding study's probability bounds [0.005,0.995]. Forecast means use raw probabilities without this metric clipping. All summaries weight the four groups equally. Unclipped NLL is computed stably from logits. Compare methods within each solver; raw NLL across solvers is not an equal-outcome-difficulty comparison.

![Method comparison](figures/method_comparison.png)

## Representation-head forecasts

| Solver | Group | Original forecast | Calibrated forecast | Observed | Calibrated bias | Joint 95% bias sensitivity |
|---|---|---:|---:|---:|---:|---|
| Qwen3-1.7B | GSM8K | 84.01% | 85.06% | 80.25% | +4.81 pp | [-1.00, +10.50] pp |
| Qwen3-1.7B | MATH level 5 | 57.87% | 54.90% | 45.75% | +9.15 pp | [+0.93, +17.22] pp |
| Qwen3-1.7B | MMLU math | 82.53% | 83.34% | 50.00% | +33.34 pp | [+26.78, +39.68] pp |
| Qwen3-1.7B | MMLU science | 90.51% | 92.12% | 62.25% | +29.87 pp | [+23.26, +35.48] pp |
| Qwen3-8B | GSM8K | 94.27% | 95.17% | 95.25% | -0.08 pp | [-3.15, +3.59] pp |
| Qwen3-8B | MATH level 5 | 73.69% | 75.66% | 66.25% | +9.41 pp | [+2.09, +17.02] pp |
| Qwen3-8B | MMLU math | 86.95% | 88.46% | 88.75% | -0.29 pp | [-5.21, +3.91] pp |
| Qwen3-8B | MMLU science | 89.19% | 90.72% | 90.50% | +0.22 pp | [-4.42, +4.99] pp |

Each group contains 200 questions and 400 answers. Joint intervals resample both calibration questions and test questions, preserving source/subject allocations and repeated outcomes. The original base head is fixed.

![Forecast errors](figures/forecast_errors.png)

## Development fitting

| Solver | Head | Original dev mean | Calibrated dev mean | Dev observed | Original dev NLL | Calibrated dev NLL |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | Representation head | 76.36% | 75.96% | 75.96% | 0.3893 | 0.3854 |
| Qwen3-1.7B | Length/counts | 78.59% | 75.96% | 75.96% | 0.4966 | 0.4939 |
| Qwen3-1.7B | TF-IDF | 79.18% | 75.96% | 75.96% | 0.5062 | 0.4990 |
| Qwen3-8B | Representation head | 87.34% | 88.53% | 88.53% | 0.2554 | 0.2545 |
| Qwen3-8B | Length/counts | 89.76% | 88.53% | 88.53% | 0.3241 | 0.3233 |
| Qwen3-8B | TF-IDF | 89.48% | 88.53% | 88.53% | 0.3337 | 0.3332 |

These are fitting statistics. Lower development loss and matched development means are not held-out evidence. Equal question weights are fixed for calibration; the base-head C selection used a different, geometry-balanced development objective. There is no test-selected weighting alternative.

## Paired frozen-calibrator comparisons

| Solver | Candidate minus reference | NLL difference | 95% question interval | Score MAE difference, pp | 95% question interval, pp |
|---|---|---:|---|---:|---|
| Qwen3-1.7B | Representation + calibration minus Representation head | +0.0478 | [+0.0384, +0.0567] | +0.12 | [-0.35, +0.28] |
| Qwen3-1.7B | Length/counts + calibration minus Length/counts | -0.0255 | [-0.0304, -0.0203] | -2.85 | [-3.11, -1.91] |
| Qwen3-1.7B | TF-IDF + calibration minus TF-IDF | -0.0204 | [-0.0265, -0.0141] | -2.05 | [-2.24, -1.83] |
| Qwen3-1.7B | Representation + calibration minus Length/counts + calibration | +0.1149 | [+0.0672, +0.1612] | +4.97 | [+2.46, +5.90] |
| Qwen3-1.7B | Representation + calibration minus Development-rate constant | +0.0771 | [+0.0297, +0.1213] | +0.75 | [-1.81, +3.10] |
| Qwen3-8B | Representation + calibration minus Representation head | +0.0030 | [-0.0001, +0.0065] | -0.38 | [-0.52, +1.18] |
| Qwen3-8B | Length/counts + calibration minus Length/counts | -0.0051 | [-0.0080, -0.0024] | +0.29 | [-0.46, +0.67] |
| Qwen3-8B | TF-IDF + calibration minus TF-IDF | -0.0060 | [-0.0079, -0.0043] | -0.50 | [-0.71, -0.16] |
| Qwen3-8B | Representation + calibration minus Length/counts + calibration | -0.0538 | [-0.0773, -0.0302] | -4.50 | [-5.03, -2.11] |
| Qwen3-8B | Representation + calibration minus Development-rate constant | -0.0679 | [-0.0926, -0.0434] | -5.30 | [-5.98, -3.16] |

Negative differences favor the candidate. These paired intervals use 2,000 test-question draws conditional on the fitted calibrators. They do not include calibration refitting. Separate joint-refit score/bias intervals are in the aggregate JSON and the forecast table above. All intervals are pointwise.

## Ranking and calibration

A strictly positive global slope preserves each head's ranking by construction; AUROC is unchanged in all four groups. The figure below uses the same question quartiles before and after correction. Both versions therefore share observed means and observed question intervals.

![1.7B calibration quartiles](figures/calibration_quartiles.png)

## Verification and scope

- No GPU, model loading, new solver outcome, new feature extraction, or reference-label change.
- All original method metrics replay exactly. Source artifacts and locked calibration predictions pass integrity checks.
- All six point fits converge. All 3,000 bootstrap fits pass numerical acceptance; two return a non-success optimizer flag but satisfy the predeclared projected-gradient tolerance.
- Test reuse and prior development selection limit confirmation claims. No new calibration form is selected from these results.
- Raw arrays, fitted coefficients and bootstrap fits remain in `/runs/cs467-calibration-20261107-v1` on Modal.
- See [FINDINGS.md](FINDINGS.md) for interpretation and [README.md](README.md) for the fixed design.
