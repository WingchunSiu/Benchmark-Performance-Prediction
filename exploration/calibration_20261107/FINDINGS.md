# Findings: global calibration on mathematics development data

**Protocol classification — November 7:** Archived custom-protocol diagnostic. These runs use benchmark-source questions with custom generative prompts and checkers. Original and post-hoc scores are preserved separately. Formal benchmark comparisons follow the unchanged official evaluation implementation; custom regrading and prompt variants remain diagnostic results.

**November 7 answer-format audit update:** The MMLU scores below use the original strict checker. A separate audit recognizes explicit final-choice formats and recovers many correct 1.7B answers. Old MMLU-math success changes from 50.00% to 74.50%, reducing its bias from 32.53 to 8.03 pp; science changes from 62.25% to 70.00%. This also changes some baseline metric orderings. Read the [latest findings](../mmlu_dev_policy_20261107/FINDINGS.md) before interpreting these historical results as task-solving failures. Original numerical artifacts and model parameters remain unchanged.

The fixed two-parameter calibration does not repair the 1.7B representation head's
cross-domain probability bias. Its four-group score MAE is essentially unchanged,
and its NLL increases. A length/count head given the same calibration labels is
a stronger baseline. These are exploratory comparisons on previously examined
test questions.

## What was tested

For each solver, freeze its answering policy, features, base heads and outcomes.
Fit a single positive affine-logit transform on the existing 260 mathematics
development questions, six outcomes each. Use binary likelihood with equal total
weight per question. There is no test-label fitting, subgroup-specific correction,
calibration grid or new solver generation. Final-layer, length/count and TF-IDF
heads all receive the same calibration opportunity. A development-rate constant
is an additional label-matched control.

Both the calibrator form and weighting were fixed before running this comparison.
Calibration coefficients, bootstrap refits and predictions were locked before
this study parsed test outcomes. The test outcomes had already been studied in
the preceding experiment, which limits confirmation claims.

## Primary 1.7B result

| Test group | Original forecast | Calibrated forecast | Observed success |
|---|---:|---:|---:|
| GSM8K | 84.01% | 85.06% | 80.25% |
| MATH level 5 | 57.87% | 54.90% | 45.75% |
| MMLU math | 82.53% | 83.34% | 50.00% |
| MMLU science | 90.51% | 92.12% | 62.25% |

The mean absolute score error changes from **19.17 to 19.29 pp**. The difference
is small, and its fixed-calibrator question interval includes zero. NLL rises
from **0.7694 to 0.8173**. The paired difference is +0.0478, with interval
[+0.0384, +0.0567] conditional on the fitted calibrator. Brier also rises from
0.2534 to 0.2575. Unclipped NLL gives the same qualitative outcome, so the chosen
probability bounds do not explain the result.

MATH level 5 has a smaller mean overestimate, from 12.12 to 9.15 pp. Its NLL
change is -0.0094 with interval [-0.0208, +0.0019]; do not describe this as a clear
probability-quality improvement. MMLU math and science overestimation increases
to **33.34 and 29.87 pp**. Separate intervals including development refits remain
well above zero: [26.78, 39.68] and [23.26, 35.48] pp.

![Forecast errors before and after calibration](figures/forecast_errors.png)

## Development data did not show the large test bias

The original 1.7B representation head averages **76.36%** on development; actual
development success is **75.96%**. Fitting calibration makes the dev mean 75.96%
and lowers its fitting NLL from 0.3893 to 0.3854. Mean agreement is not evidence
of accurate per-question probabilities, and loss on the fitting data is not
independent validation.

This gives a concrete limit of the control: the mathematics development set does
not exhibit the 28–33 pp MMLU overestimate. The fitted global transform does not
learn that correction. This experiment does not distinguish insufficient task
coverage, representation effects, prompt policy, or base-head model selection
as the cause of that mismatch. It also does not rule out other calibrators or
calibration with relevant new labels.

## Label-matched simple baselines matter

| 1.7B method | NLL | Brier | Four-group score MAE |
|---|---:|---:|---:|
| Original representation head | 0.7694 | 0.2534 | 19.17 pp |
| Calibrated representation head | 0.8173 | 0.2575 | 19.29 pp |
| Original length/count head | 0.7278 | 0.2601 | 17.17 pp |
| Calibrated length/count head | 0.7023 | 0.2505 | 14.32 pp |
| Development-rate constant | 0.7402 | 0.2677 | 18.54 pp |

The calibrated representation head has worse NLL than calibrated length/counts
by 0.1149, with fixed-calibrator interval [0.0672, 0.1612]. Its score MAE is worse
by 4.97 pp, interval [2.46, 5.90]. The Brier difference has an interval including
zero. Do not claim statistical separation for every metric.

On development fitting loss, the representation head is better than length/counts
(0.3854 versus 0.4939), whereas their cross-domain test NLL ordering is reversed.
The development advantage does not establish an advantage on the full test mix.
It is premature to assume that adding nonlinear capacity will fix this mismatch.

![All heads receive the same calibration opportunity](figures/method_comparison.png)

## 8B comparator

The 8B representation head's score MAE changes from 2.88 to 2.50 pp. NLL changes
from 0.3537 to 0.3567; its paired difference interval includes zero. MATH level 5
overestimation increases from 7.44 to 9.41 pp while the other three aggregate
forecasts move closer to the observed means. The small overall score-MAE change
does not establish a robust calibration gain.

## Verification and uncertainty

All original method metrics replay exactly from frozen arrays and labels. The
31 integrity/numerical checks pass, including source hashes, prediction locks,
gradient checks and order preservation. Positive slopes leave AUROC unchanged by
construction. No source reference or answer label was edited.

The main paired comparison intervals resample 2,000 whole test questions, preserving
repeated outcomes and MMLU subject allocation. They condition on fitted calibrators.
A separate 500-draw development-refit plus test-question sensitivity is reported
for score MAE and group bias. It excludes refitting the base heads. All intervals
are pointwise. All six point fits converge. Two of 3,000 bootstrap fits have an
optimizer non-success flag but pass the fixed numerical gradient acceptance.

The original development set already selected base-head C; calibration reuses
those labels. The fixed test has also been examined before. Retain these results
as exploratory evidence, not a new untouched confirmation set.

## Next decision

Retain this calibration control and the calibrated text baselines in comparisons.
The current evidence does not justify selecting conditional nonlinear correction
as a remedy yet. First use independent diagnostic development questions to check
whether the large MMLU error persists and to separate coverage from answer-policy
sensitivity. Keep question content and choices fixed for a policy comparison.

If relevant target-domain labels are later used to learn a correction, report that
as target-domain adaptation and give all baselines equal access. Reserve separate
questions for confirmation. The course-required new nonlinear method remains
pending; hints, the random-subset baseline and the paused expansion remain deferred.

Full tables and all fixed design details are in [RESULTS.md](RESULTS.md) and
[README.md](README.md). Raw arrays and fitted parameters remain on Modal.
