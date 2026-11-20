# Findings: training coverage under the official MMLU-Pro protocol

November 7, 2026. Completed: 3,384 new official-protocol outcomes, two independently
fitted solvers, all predeclared methods, paired uncertainty, and integrity checks.

## Question and intervention

Archived diagnostics showed large science forecast errors for a predictor trained
on math outcomes. Test one explanation: a broader set of training labels improves
transfer to subjects excluded from predictor training and development.

Fix the budget at 600 labels per solver and recipe. Compare 600 math questions
with 200 math + 200 chemistry + 200 engineering. Share the 180-question development
set, unlabeled training transforms, head families and selection rule. Test on 256
biology + 256 physics questions. Each solver has its own representations and labels.
The official five-shot solver demonstrations remain in the prompts for all subjects.

Use the pinned author local CoT implementation, sampling and scoring unchanged.
These are predeclared category-subset results. The benchmark source has appeared
in earlier project work; all outcomes here were collected anew under this protocol.
The design and primary decision rule were recorded before outcomes. Predictions
were saved and hashed before test generation for each solver.

## Main result

Broader labels improve the point estimates of question ranking, while forecast
calibration changes by solver and subject. The predeclared criterion for a stable
held-out NLL improvement in both solvers was not met.

| Solver | Recipe | Test NLL | AUROC | Mean absolute subject score error (pp) |
|---|---|---:|---:|---:|
| 1.7B | Math only | 0.7232 | 0.594 | 11.22 |
| 1.7B | Mixed | 0.6904 | 0.623 | 9.98 |
| 8B | Math only | 0.5897 | 0.604 | 3.16 |
| 8B | Mixed | 0.5855 | 0.652 | 10.10 |

Mixed-minus-math NLL is -0.0328, paired 95% interval [-0.0798, 0.0123] for 1.7B,
and -0.0042 [-0.0371, 0.0280] for 8B. Both intervals include zero. The between-solver
interaction is -0.0286 [-0.0810, 0.0230]. All intervals condition on the fitted heads
and this training sample, with 2,000 paired question draws within test subject.

## What works

- The math-only 8B head predicts the two held-out subject scores with 3.16 pp
  average absolute error, versus 7.71 pp for its training-rate constant. Its test
  NLL is 0.5897 versus 0.6057 for that constant.
- With mixed labels, both feature heads have lower point NLL than their own
  training-rate constants: 0.6904 versus 0.7062 for 1.7B, and 0.5855 versus 0.6060
  for 8B. Length/count and TF-IDF controls do not reach those feature-head NLLs.
- For 1.7B, the change in head-minus-constant NLL is -0.0415
  [-0.0725, -0.0120]. This relative gain accounts for the changed training base
  rate. The corresponding 8B change is -0.0044 [-0.0337, 0.0249].
- In biology, AUROC rises from 0.597 to 0.670 for 1.7B and 0.531 to 0.586 for 8B.
  In physics, it changes from 0.620 to 0.613 for 1.7B and 0.668 to 0.713 for 8B.
  These AUROC comparisons are descriptive point estimates.

## The remaining error is specific

| Solver | Subject | Official success (%) | Math-only forecast (%) | Mixed forecast (%) |
|---|---|---:|---:|---:|
| 1.7B | Biology | 59.77 | 61.35 | 40.82 |
| 1.7B | Physics | 44.14 | 65.00 | 45.17 |
| 8B | Biology | 75.00 | 71.96 | 66.60 |
| 8B | Physics | 69.92 | 73.20 | 58.13 |

For 1.7B, the mixed recipe brings physics near its actual score but pushes biology
far below its actual score. For 8B, both mixed forecasts are too low. Better
question ranking and better mean probability must be checked separately.

The training rates fall from 57.00% to 43.67% in 1.7B and from 80.17% to 63.67%
in 8B. Forecasts also fall. Coverage changes both the learned score ordering and
its probability scale: the test rank correlations between recipes are 0.631 and
0.394. The constant controls and the relative-NLL comparison above quantify part
of this distinction. The observed effect is the whole fixed-budget training recipe.

Both source recipes improve macro dev NLL: 0.6589 to 0.6235 for 1.7B, and 0.6621
to 0.6313 for 8B. Mixed-recipe dev contains the same subject names as its training
set. Test subjects are entirely absent from both. This is a concrete reason to
test a development split that also withholds whole subjects before selecting a
further refinement.

## Error analysis and alternative explanations

The largest 40 fixed-head log losses were inspected as aggregate error groups.
For 1.7B math-only, 38 are failures, with mean forecast 0.794; 26 are physics.
For 1.7B mixed, 35 are successes, with mean forecast 0.326; 23 are biology. The
dominant error changes from high forecasts for failures to low forecasts for successes.

For 8B, all 40 largest losses are failures under either recipe. Their mean forecasts
are 0.855 and 0.690. The mixed set contains 34 biology questions. These are
descriptive selections; raw examples remain remote for later manual report review.

The new test outcomes span 44.14% to 75.00% success. In the 1.7B training recipes,
258 and 338 of the 600 labels are failures. There are substantial failure counts
in this study. The corresponding 8B counts are 119 and 218.

Official extraction fallbacks are retained: test has 12 for 1.7B and 8 for 8B.
They account for 0/1 of the top-40 1.7B errors and 0/0 of the 8B sets. The official
length limits and all resulting scores remain intact. Source and test termination
counts are in RESULTS.md. No question, reference or outcome was changed after
generation.

## Next research decision

The immediate problem is probability transfer across subjects. Broader labels
produce some useful ranking changes, but this recipe does not give a stable
improvement in held-out subject score forecasts.

The next bounded check should align predictor development with that use case:
withhold an entire source subject from outcome training, validate on that subject,
and rotate the held-out subject. Use the existing official source labels and
representations first. Compare that selection signal with the current within-subject
dev signal before selecting a new feature or head. A later confirmation should
use newly fixed, unused questions. Record any cached-test follow-up as exploratory.

The frozen final-token feature remains a separate candidate for investigation.
The course's new nonlinear-method requirement remains open; no architecture is
selected solely to satisfy it.

## Provenance and checks

- 52/52 primary integrity checks, 31/31 follow-up checks, 40/40 independent aggregate
  consistency checks and 8/8 synthetic adapter checks pass.
- Original author code and prompt bytes match their pinned SHA256 hashes.
- Second-pass per-question labels reproduce the unchanged author scorer's returned
  counts and RNG state. Both of its save_res calls are preserved.
- Question IDs, normalized stems, predictor roles and recipe budgets are checked.
  Earlier reserved stems remain unused and unchanged.
- Model files, predictions and source labels match their pre-test locks.
- At most two A100-80GB GPUs were used, one per solver. All raw data, arrays and
  fitted heads stay on Modal. Local files are aggregates, code and figures.

See [full tables](RESULTS.md), [pre-outcome design](DESIGN.md),
[primary effects](figures/coverage_effect.png), [score forecasts](figures/score_forecasts.png),
[reliability](figures/reliability.png), and [solver success](figures/solver_success.png).
