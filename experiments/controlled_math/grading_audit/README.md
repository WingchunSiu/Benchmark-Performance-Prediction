# Bounded grading audit and research figures

November 6, 2026. The random-subset evaluation baseline is deferred at the user's
request. This audit uses CPU only and existing answers. No solver generation or GPU
allocation is needed. Original grades, features, predictions and fitted heads remain
unchanged. Raw examples and arrays remain on Modal.

## Question and scope

Do the two confirmed answer-format failures affect more training/development
outcomes, and do their corrections change the original regularization choice?

Scan all 2,396 eligible training questions (4,792 answers) and 260 development
questions (1,560 answers). Do not use test outcomes for grading decisions. The two
bounded comparison rules are based on the preceding manual review:

- Compare literal conic-category multisets only when the question supplies the
  circle/ellipse/hyperbola/parabola code mapping without an order requirement.
- Compare scalar angle amounts after removing an explicit degree marker and its
  trailing punctuation, only in angle/degree questions with degree-marked references.
  Mixed units, equations and multi-answer strings are outside this rule.

These rules are candidate comparisons, added alongside the recorded original
outcomes. They do not establish a general-purpose semantic grader. The audit is
exploratory; the known examples helped define the rules.

## Results of the two format checks

| Split | Questions | Answers | Eligible questions | Changed answers |
|---|---:|---:|---:|---:|
| Training | 2,396 | 4,792 | 18 | 0 |
| Familiar development | 200 | 1,200 | 5 | 6 |
| Geometry development | 60 | 360 | 4 | 4 |

Only the two previously reviewed development questions change: six conic answers
and four angle answers. There are 26 eligible degree questions and one eligible
conic question overall. No additional training label changes under these two
rules. This does **not** establish that all training labels are correct.

The CPU replay keeps the training labels, feature rules, models and C grids fixed.
The original selected C remains 0.01 for layer 24 and 0.001 for the final layer
after the candidate development corrections. Original selected-loss replay differs
by at most 0.000001 from the stored values in the successful replay. CPU numerical
variation is recorded in `selection.json`. The loss decrease under corrected labels
is a measurement change, not an improvement to predictor weights.

![Two format checks and development selection](figures/grading_and_selection.png)

The plot concerns the two format checks only. The separately discovered reference
error below is not included in these curves.

## Separate reference error found during control review

Review three randomly selected unchanged-success questions and three unchanged-
failure questions among comparable cases, without using predictor scores
(seed 46711068). The accepted controls have consistent numeric answers. Two failed
controls give incorrect angle values. A third failed control exposes a source
reference error in training record 2155, a precalculus question.

The source solution derives `sin(2 alpha) = 1/2` but reports the smallest angle as
30 degrees. The smallest valid angle is 15 degrees. Independent symbolic substitution
and an explicit unit-vector construction verify a scalar triple product of 1/4
at 15 degrees. At 30 degrees it is sqrt(3)/4, which does not satisfy the condition.
One of the two generated answers gives 15 degrees and was therefore wrongly rejected.

This is a confirmed reference error, separate from answer formatting. The evidence
is in `reference_check.json`. No original source reference or primary label is
overwritten. A future version should record the corrected reference consistently,
regrade all answers to this question, and measure any resulting fitting change.
The six-question outcome-stratified control review cannot estimate reference-error
prevalence.

## Calibration figure: what pattern is visible?

This figure reuses the previously studied fixed 800-question evaluation with its
original labels and unchanged final-layer head. It is not a new independent test.
Questions are divided into four equal groups using predictions alone. Each point
contains 50 questions and 100 sampled answers. Vertical intervals use 2,000 whole-
question bootstrap draws within fixed bins; they condition on bin membership and
do not include predictor-training variation.

![Calibration by group](figures/calibration_by_group.png)

- Points on the diagonal have matching average prediction and observed success.
- Points below it indicate overestimation. Level-5 MATH shows increasing observed
  success across prediction quartiles, while its upper three quartiles overestimate.
- Science occupies a narrower, high-success range and shows less clear separation.
  Its uncertainty remains visible; this plot does not prove an absence of signal.

The four connected points are bin summaries, not a fitted scaling law. Do not infer
precise individual-question probabilities from two answers or compare cross-domain
points as if difficulty were a single controlled variable.

## System diagram

![Where the grading audit enters the system](figures/system_and_grading_audit.png)

Outcome collection supplies labels for training. New-question forecasts use prompt
features and the fitted head. Checker errors can affect the supervision and later
evaluation, which is why this audit precedes a new method comparison.

## Next research action

Record the bounded format rules and the confirmed reference correction as a new
label-policy version. Keep the original run as the historical control. Check any
effect of the training-reference correction separately from a predictor change.
Then proceed with the planned smaller-solver study using fixed questions and its
own outcomes/features/head. The subset baseline remains deferred.

Future figures should address a specific question: success range versus solver
size on fixed groups; prediction versus observed success with uncertainty; matched
training-coverage comparisons; or a controlled representation/readout ablation.
Show counts and uncertainty, and distinguish descriptive plots from held-out
confirmation. Do not connect unrelated benchmark points to imply a scaling law.

## Reproduction

From `/Users/michaelx/school`:

```sh
python3 -m unittest discover -s cs467/project/experiments/controlled_math/grading_audit -p 'test_normalization.py'
modal run cs467/project/experiments/controlled_math/grading_audit/remote.py --stage audit
modal run cs467/project/experiments/controlled_math/grading_audit/remote.py --stage controls
modal run cs467/project/experiments/controlled_math/grading_audit/remote.py --stage reference_check
modal run cs467/project/experiments/controlled_math/grading_audit/remote.py --stage selection
modal run cs467/project/experiments/controlled_math/grading_audit/remote.py --stage calibration
python3 cs467/project/experiments/controlled_math/grading_audit/plot_results.py
```

The plotting script uses NumPy and Matplotlib and exports PNG and editable SVG.
The local interpreter with those packages is
`/Library/Frameworks/Python.framework/Versions/3.11/bin/python3`.

Remote root: `/runs/cs467-grading-audit-20261106-v1` on
`cs467-public-outcomes-20261023`. Local JSON contains aggregates and audit metadata.
Candidate per-question grades and raw eligible examples are saved only remotely.
No files in the original experiment are replaced.
