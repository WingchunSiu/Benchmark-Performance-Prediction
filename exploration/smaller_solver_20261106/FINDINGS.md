# Findings from the matched smaller-solver replication

**Protocol classification — November 7:** Archived custom-protocol diagnostic. These runs use benchmark-source questions with custom generative prompts and checkers. Original and post-hoc scores are preserved separately. Formal benchmark comparisons follow the unchanged official evaluation implementation; custom regrading and prompt variants remain diagnostic results.

**November 7 answer-format audit update:** The MMLU scores below use the original strict checker. A separate audit recognizes explicit final-choice formats and recovers many correct 1.7B answers. Old MMLU-math success changes from 50.00% to 74.50%, reducing its bias from 32.53 to 8.03 pp; science changes from 62.25% to 70.00%. This also changes some baseline metric orderings. Read the [latest findings](../mmlu_dev_policy_20261107/FINDINGS.md) before interpreting these historical results as task-solving failures. Original numerical artifacts and model parameters remain unchanged.

The close cross-domain score forecasts from Qwen3-8B do not replicate with
Qwen3-1.7B. The smaller model's representations still contain useful ranking
information, with a clear gain on hard mathematics. They do not give reliable
absolute probabilities on the two MMLU groups under the current training recipe.

## Question and controlled change

The study asks whether the same simple prediction recipe works when the answering
model makes more errors. It fixes 3,456 question identities, their split roles,
formatted prompts, sampling settings, label policy and head-selection procedure.
The 1.7B model gets its own answers, features, scaler and fitted heads. The 8B
comparison is refit from cached answers under the common checker. This tests the
recipe across two sizes in one family; it does not transfer an existing head.

The main competing explanation was that high success made the 8B aggregate
forecasts look easier. Both solvers therefore have their own training-rate
constant and the same length/count and TF-IDF baselines. All four test groups
are reported. Predictions were locked before the new test answers were generated.

## Observations

**More failures are measured, rather than assumed.** On the same 4,792 training
outcomes, failures increase from 392 at 8B to 858 at 1.7B. Success falls from
91.82% to 82.10%. On harder training mathematics it falls from 82.69% to 68.75%.
The smaller model reduces saturation, but this change alone does not establish
better prediction.

**Aggregate score accuracy weakens.** The final head's mean absolute error across
the four test groups is 19.17 percentage points at 1.7B, compared with 2.88 at 8B.
The 1.7B results are:

| Group | Forecast | Observed | Signed error | 95% question interval for error |
|---|---:|---:|---:|---|
| GSM8K | 84.01% | 80.25% | +3.76 pp | [-0.97, +8.92] pp |
| MATH level 5 | 57.87% | 45.75% | +12.12 pp | [+6.44, +17.52] pp |
| MMLU math | 82.53% | 50.00% | +32.53 pp | [+26.68, +38.10] pp |
| MMLU science | 90.51% | 62.25% | +28.26 pp | [+22.61, +34.16] pp |

**The head does not beat every simple baseline.** Its overall NLL is 0.7694,
compared with 0.8131 for its training-rate constant, 0.7278 for length/counts,
and 0.7830 for TF-IDF. The paired head-minus-length difference is +0.0416,
with interval [+0.0039, +0.0796]. Thus length/counts has better overall NLL in this
fixed experiment. Its score MAE is also lower at 17.17 pp. The head does have
lower Brier error (0.2534 versus 0.2601), so the ordering depends on the metric.
The overall NLL difference from TF-IDF has an interval that includes zero.

**Hard mathematics remains a useful setting.** On level-5 MATH, the 1.7B head
reduces NLL relative to its own constant by 37.82%. Its paired NLL difference
from length/counts is -0.2432, with interval [-0.3131, -0.1751]. AUROC is 0.723,
with interval [0.660, 0.775]. This is useful information even though the forecast
still overestimates the mean by 12.12 pp.

**Ranking and probability calibration separate.** AUROC is 0.649 on MMLU math
and 0.681 on MMLU science; both pointwise intervals are above 0.5. Yet the mean
probabilities are too high by 28–33 pp. On science, NLL is worse than the constant
by 0.1864, with interval [+0.1129, +0.2648]. Ranking does not establish accurate
benchmark forecasts.

**Model ordering can also fail.** On science, the 1.7B head forecasts 90.51%
and the 8B head forecasts 89.19%. Actual success is 62.25% and 90.50%, respectively.
The predicted 1.7B-minus-8B gap is +1.31 pp, with interval [+0.19, +2.42]; the
observed gap is -28.25 pp, with interval [-34.26, -22.25]. Each head was fitted
separately. Their outputs cannot yet be treated as a common capability scale.

![Frozen forecasts and measured success](figures/score_forecasts.png)

## Checks on competing explanations

The same versioned checker is applied to both solvers. All test labels agree with
the legacy checker in this run; the audited training-reference change and the
development format fixes are therefore not the cause of the new MMLU test gap.
Canonical option-letter comparisons agree for all 536 eligible 1.7B and 686
eligible 8B outcomes. These are checks of comparison logic, not certificates of
reference validity.

There are 10 unparsed 1.7B answers out of 400 in each MMLU group. Even if all of
them were counted correct, the overestimate would remain at least 30.03 pp in
math and 25.76 pp in science. This bounds the recorded parsing-failure category;
it does not bound all possible grading or source errors.

The [eight-outcome manual review](MANUAL_REVIEW.md) found a further reference issue
at original test index 416. A proof supports the model's submitted math option,
and the source match was verified. A separate exclusion leaves the 1.7B math
bias at 32.30 pp. Excluding both this item and the prior math context flag leaves
32.08 pp. The primary official-label results remain unchanged.

## What remains unresolved

The study does not isolate why MMLU calibration fails. Task coverage, subject,
question format, output instruction and success rate change together. More failure
labels do not ensure adequate task coverage. A smaller hidden dimension, different
feature quality or mathematics-only development selection could also matter.
These are possible explanations, not findings.

The two model sizes share a family. The test questions were previously studied
with 8B. Each question has only two sampled answers. The intervals resample whole
questions and preserve MMLU subject counts, but exclude head retraining variation.
Post-hoc diagnostic intervals are pointwise, without multiplicity adjustment.
Do not interpret the two size points as a scaling law.

## Next decision

Retain per-question probability prediction and mean aggregation. This experiment
does not show that the task definition is wrong; it shows a limit of the current
features and training recipe. Narrow the current empirical claim to the settings
where the head beats the stated baselines, especially hard mathematics.

Before selecting a repair, reproduce the MMLU calibration error on a separate
development sample. A focused control can keep the question and choices fixed
and change only the requested final-answer form: option letter versus option
content. Collect real outcomes for both forms and compare shifts in forecasts
with shifts in observed success. This would test one policy/format sensitivity;
it would not by itself resolve subject coverage. Use independent questions for
confirmation after any method change. No such new experiment is launched here.

The random-subset baseline and 8,000-question expansion remain deferred. This
replication is not the course-required new nonlinear method. Complete tables,
hyperparameter trials and component timing are in [RESULTS.md](RESULTS.md).
