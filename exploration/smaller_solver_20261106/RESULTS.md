# Smaller-solver matched replication

**Protocol classification — November 7:** Archived custom-protocol diagnostic. These runs use benchmark-source questions with custom generative prompts and checkers. Original and post-hoc scores are preserved separately. Formal benchmark comparisons follow the unchanged official evaluation implementation; custom regrading and prompt variants remain diagnostic results.

**November 7 answer-format audit update:** The MMLU scores below use the original strict checker. A separate audit recognizes explicit final-choice formats and recovers many correct 1.7B answers. Old MMLU-math success changes from 50.00% to 74.50%, reducing its bias from 32.53 to 8.03 pp; science changes from 62.25% to 70.00%. This also changes some baseline metric orderings. Read the [latest findings](../mmlu_dev_policy_20261107/FINDINGS.md) before interpreting these historical results as task-solving failures. Original numerical artifacts and model parameters remain unchanged.

Qwen3-1.7B and Qwen3-8B use the same question identities, split roles, answering settings and versioned checker. Each has its own outcomes, features, scaler, fitted head and training-rate baseline. The 8B comparator is refit from cached data; historical results remain unchanged.

The close cross-domain score forecasts from 8B do not replicate at 1.7B. The smaller solver retains ranking information and a clear hard-math gain, but overestimates both MMLU groups. Its final-layer head also has worse overall NLL than the length/count baseline. See [findings](FINDINGS.md) and [manual review](MANUAL_REVIEW.md).

## Overall results

| Solver | Training success | Final-head NLL | Own-constant NLL | NLL reduction | Score MAE |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 82.10% | 0.7694 | 0.8131 | 5.37% | 19.17 pp |
| Qwen3-8B | 91.82% | 0.3537 | 0.4435 | 20.26% | 2.88 pp |

NLL and Brier are equal-group averages. Score MAE averages the four absolute group forecast errors. NLL reductions use each solver's own constant; raw NLL across solvers is not an equal-outcome-difficulty comparison.

![Natural training outcome balance](figures/training_success.png)

## Fixed test forecasts

| Solver | Group | Forecast | Observed | Error, pp | 95% question interval, pp | AUROC |
|---|---|---:|---:|---:|---|---:|
| Qwen3-1.7B | GSM8K | 84.01% | 80.25% | +3.76 | [-0.97, +8.92] | 0.735 |
| Qwen3-1.7B | MATH level 5 | 57.87% | 45.75% | +12.12 | [+6.44, +17.52] | 0.723 |
| Qwen3-1.7B | MMLU math | 82.53% | 50.00% | +32.53 | [+26.68, +38.10] | 0.649 |
| Qwen3-1.7B | MMLU science | 90.51% | 62.25% | +28.26 | [+22.61, +34.16] | 0.681 |
| Qwen3-8B | GSM8K | 94.27% | 95.25% | -0.98 | [-3.43, +1.73] | 0.692 |
| Qwen3-8B | MATH level 5 | 73.69% | 66.25% | +7.44 | [+1.83, +12.61] | 0.730 |
| Qwen3-8B | MMLU math | 86.95% | 88.75% | -1.80 | [-5.28, +1.68] | 0.722 |
| Qwen3-8B | MMLU science | 89.19% | 90.50% | -1.31 | [-4.71, +2.63] | 0.569 |

Each test group has 200 questions and 400 answers. The lines connect two measured solvers only; no scaling law is fitted.

![Forecasts and measured success](figures/score_forecasts.png)

![Prediction gain and ranking](figures/prediction_quality.png)

## All fitted methods

| Solver | Method | NLL | Brier | Group score MAE |
|---|---|---:|---:|---:|
| Qwen3-1.7B | Final-layer head | 0.7694 | 0.2534 | 19.17 pp |
| Qwen3-1.7B | Length/counts | 0.7278 | 0.2601 | 17.17 pp |
| Qwen3-1.7B | TF-IDF | 0.7830 | 0.2783 | 21.54 pp |
| Qwen3-1.7B | Own training-rate constant | 0.8131 | 0.2916 | 22.53 pp |
| Qwen3-8B | Final-layer head | 0.3537 | 0.1064 | 2.88 pp |
| Qwen3-8B | Length/counts | 0.4156 | 0.1229 | 6.71 pp |
| Qwen3-8B | TF-IDF | 0.4111 | 0.1233 | 6.92 pp |
| Qwen3-8B | Own training-rate constant | 0.4435 | 0.1306 | 8.35 pp |

### Paired comparison with text baselines

| Solver | Comparison | Head minus baseline NLL | 95% question interval |
|---|---|---:|---|
| Qwen3-1.7B | Length/counts | +0.0416 | [+0.0039, +0.0796] |
| Qwen3-1.7B | TF-IDF | -0.0136 | [-0.0470, +0.0203] |
| Qwen3-8B | Length/counts | -0.0619 | [-0.0878, -0.0382] |
| Qwen3-8B | TF-IDF | -0.0575 | [-0.0829, -0.0335] |

Positive differences mean the final-layer head has worse NLL. These post-hoc comparisons use frozen predictions, 2,000 whole-question draws, and the same subject allocation. Intervals are pointwise and do not include retraining.


## Development choices

| Solver | C | Final-head development NLL |
|---|---:|---:|
| Qwen3-1.7B | 1e-05 | 0.50714 |
| Qwen3-1.7B | 0.0001 | 0.44882 |
| Qwen3-1.7B | 0.001 | 0.42918 |
| Qwen3-1.7B | 0.01 | 0.43225 |
| Qwen3-1.7B | 0.1 | 0.47674 |
| Qwen3-8B | 1e-05 | 0.34093 |
| Qwen3-8B | 0.0001 | 0.29914 |
| Qwen3-8B | 0.001 | 0.29051 |
| Qwen3-8B | 0.01 | 0.29453 |
| Qwen3-8B | 0.1 | 0.37001 |

Selection uses the original math development rule. The new test outcomes do not select C, representation, prompt, decoder or training mix. The head remains linear.

## Calibration and outcome quality

![Calibration by model size](figures/calibration_by_size.png)

Prediction quartiles use predictions only. Vertical intervals resample whole questions within each bin. A close aggregate score does not establish accurate probabilities for individual questions.

| Solver | Group | Truncated | Unparsed | Label changes versus legacy checker | Canonical MC checks |
|---|---|---:|---:|---:|---:|
| Qwen3-1.7B | GSM8K | 0 | 0 | 0 | 0 |
| Qwen3-1.7B | MATH level 5 | 7 | 7 | 0 | 0 |
| Qwen3-1.7B | MMLU math | 0 | 10 | 0 | 226 |
| Qwen3-1.7B | MMLU science | 1 | 10 | 0 | 310 |
| Qwen3-8B | GSM8K | 0 | 0 | 0 | 0 |
| Qwen3-8B | MATH level 5 | 17 | 14 | 0 | 0 |
| Qwen3-8B | MMLU math | 1 | 1 | 0 | 312 |
| Qwen3-8B | MMLU science | 1 | 0 | 0 | 374 |

Truncated and unparsed outputs remain under the fixed answering policy. Direct canonical option-letter comparisons must agree with the generic checker; this does not certify every source reference.

## Recorded H100 generation time

| Stage | Newly generated tokens | Warm generation seconds | Tokens / second | Outer batch questions |
|---|---:|---:|---:|---:|
| Training pilot | 125,409 | 235.2 | 533.2 | 32 |
| Remaining training/development | 3,862,906 | 2158.6 | 1789.6 | 256 |
| Fixed test | 1,063,892 | 610.6 | 1742.4 | 256 |

One H100 runs generation at a time, with at most 48 active sequences. The timer starts after model loading. These are component timings, excluding loading, grading, feature extraction and fitting. Pilot and full-run outer batches differ; this is not a matched hardware-speed benchmark.

## Scope and artifacts

- This is replication of the recipe across two solvers in one family, not direct transfer of an 8B head.
- The same test questions/families were previously studied for 8B. No untouched-source claim is made.
- Whole-question intervals preserve repeated answers and MMLU subject counts. They exclude predictor retraining variation.
- Pilot outcomes are reused within training. The paused expansion and subset baseline remain inactive.
- `protocol.json`, `prepare.json`, `evaluate.json`, `verification.json` record fixed design and aggregate evidence.
- Raw questions, answers, arrays and fitted heads remain in `/runs/cs467-smaller-solver-20261106-v1` on Modal.
