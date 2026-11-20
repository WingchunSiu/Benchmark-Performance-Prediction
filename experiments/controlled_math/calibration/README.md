# Global calibration control

**Protocol classification — November 7:** Archived custom-protocol diagnostic. These runs use benchmark-source questions with custom generative prompts and checkers. Original and post-hoc scores are preserved separately. Formal benchmark comparisons follow the unchanged official evaluation implementation; custom regrading and prompt variants remain diagnostic results.

**November 7 answer-format audit update:** The MMLU scores below use the original strict checker. A separate audit recognizes explicit final-choice formats and recovers many correct 1.7B answers. Old MMLU-math success changes from 50.00% to 74.50%, reducing its bias from 32.53 to 8.03 pp; science changes from 62.25% to 70.00%. This also changes some baseline metric orderings. Read the [latest findings](../instruction_diagnostic/FINDINGS.md) before interpreting these historical results as task-solving failures. Original numerical artifacts and model parameters remain unchanged.

Status: **completed**. Read [findings](FINDINGS.md), [results](RESULTS.md), and
[completion record](STATUS.md). Global calibration on mathematics dev does not
repair the 1.7B MMLU bias. The calibrated length/count baseline remains stronger.

November 7, 2026. This experiment fits a small probability correction to the
completed smaller-solver study. The solver, representations, fitted heads,
questions, decoder and official outcome labels stay fixed. No GPU or new rollout
is needed. Raw per-question arrays and calibration coefficients stay on Modal.

## Fixed design

For each frozen final-layer, length/count and TF-IDF head, fit
`sigmoid(a * logit + b)` on the existing 260 mathematics development questions,
with six answers each. Every question has equal total weight. Use binary
cross-entropy, no regularization or tuning grid, and a positive slope to preserve
ranking. Parameters start from the identity transform. Both 1.7B and 8B get their
own correction. The original four methods and a development-rate constant are
reported alongside the calibrated versions. Giving text baselines the same
calibration labels controls for their extra use by the representation head.

The original base-head C selection assigned half its objective to geometry and
half to six familiar groups. This calibration objective instead gives each of
the 260 questions equal weight. This choice is fixed before this experiment runs;
no alternative weighting will be selected using test performance.

The existing development questions already selected base-head C. Their fitted
calibration loss is descriptive, not an independent validation result. The
800-question test and both solvers' results have already been examined. This is
an exploratory comparison on fixed data. Any later method claim needs independent
confirmation questions. No MMLU labels enter calibration fitting.

## Evaluation and checks

Fit and lock coefficients and all predictions before this study parses test
labels. Report four-group forecast errors, NLL, Brier and AUROC under the same
metric convention as the preceding study. Also report unclipped NLL. Reproduce
the original metrics exactly before interpreting calibration changes.

Use 2,000 paired whole-question test draws, retaining repeated answers and MMLU
subject allocation. Report fixed-calibrator intervals. A separate sensitivity
uses 500 development bootstrap refits, preserving development role/source groups,
paired with 500 test-question draws. This includes calibration-fit sampling
variation, but not variation in fitting the original heads. Intervals are
pointwise. No test metrics select a calibrator or prompt.

Numerical checks recover a known calibration transform, check the analytic
gradient, confirm fractional-label likelihood equals the binary-outcome
likelihood, and verify order preservation. Source hashes protect the original
artifacts, including model files and labels.

## Execution

```sh
modal run cs467/project/experiments/controlled_math/calibration/remote.py --stage pipeline
```

The remote output root is `/runs/cs467-calibration-20261107-v1` on volume
`cs467-public-outcomes-20261023`. The local directory contains code, the fixed
protocol, aggregate exports and generated figures only. No new architecture,
hint experiment, subset baseline or paused expansion is launched here.
