# More training labels: findings

Increasing the training set improves question-outcome probability prediction.
The original 600-label budget was not the best observed regime for these fixed
readouts. The main NLL gain comes from 600 to 1,200 labels. At 2,100 labels,
pooled linear still outperforms the separately trained domain mixture on the
declared covered-domain comparison. Mean-score accuracy has a different, less
uniform pattern and is reported separately.

## Why this experiment

The user asked whether 600 labels are too few relative to the parameter count.
The backbone is frozen: the binary success head has 2,049 trainable parameters
for 1.7B and 4,097 for 8B. Each domain expert has the same count and initially
only 200 own-domain labels. The selected L2 penalty reduces local fitting
capacity. A weighted logistic-Hessian audit gives about 100/37 local effective
degrees of freedom for pooled heads, and 36–40/11–14 for individual experts.

These are local diagnostics at the fitted model and selected penalty. The
[sizing derivation](SIZING.md) explains the influence-trace calculation. An iid
Bernoulli sample-mean reference at p=0.5 has an approximate 95% margin of 6.9 pp
with 200 labels and 3.7 pp with 700. This is a scale reference for a rate estimator,
not a promised error margin for the feature heads. We used a learning curve to
measure the actual effect of more data.

## Fixed larger-data comparison

Use 200,400,700 labels in each of mathematics, chemistry and engineering:
600,1200,2100 total labels per solver. Prefixes are nested and fixed before new
outcomes. Reuse 400 extra official mathematics training labels, add 100 new
math, 500 chemistry and 500 engineering identities, and collect 2,200 official
training outcomes across the two solvers.

The same backbone, full-vector features, all transforms, domain gate, 180 dev
questions, 600 main-test questions and 512 shifted-subject questions are retained.
All eight methods receive their matched label budget. Experts train on only
their own domain outcomes. The gate stays at its existing 600-input version.
The 600-label anchor reuses and exactly reproduces the old stored predictors.

Candidate regularization is expressed on mean loss. The actual sklearn C is
C_reference*n_reference/n, preserving each grid entry's mean-loss penalty as
sample count changes. Development chooses among the same reference grids at
every size. Both models and every size are retained; no test-based size selection.
The test suite has already been studied, so this is a regression learning curve.

## Main numerical result

Uniform mean across both solvers and the three covered domains; lower is better:

| Training labels per solver | Pooled NLL | Mixture NLL | Pooled score MAE, pp | Mixture score MAE, pp |
|---:|---:|---:|---:|---:|
| 600 | 0.5959 | 0.6037 | 2.77 | 3.29 |
| 1200 | 0.5739 | 0.5845 | 2.67 | 3.28 |
| 2100 | 0.5713 | 0.5813 | 2.25 | 2.80 |

Pooled 2100-minus-600 NLL is **-0.02455**, paired question-bootstrap interval
**[-0.03495,-0.01430]**. Both solvers have lower NLL:

| Solver | Pooled NLL, 600 → 2100 | Change [95% interval] | Score MAE, 600 → 2100, pp |
|---|---|---|---|
| Qwen3-1.7B | 0.6327 → 0.6195 | -0.01324 [-0.02680,-0.00091] | 1.50 → 2.21 |
| Qwen3-8B | 0.5590 → 0.5231 | -0.03586 [-0.05036,-0.02036] | 4.04 → 2.29 |

Pooled 600-to-1200 NLL change is -0.02196, interval [-0.03238,-0.01205]. The
additional 1200-to-2100 change is -0.00259, interval [-0.01003,+0.00445]. Thus
the observed NLL gain is concentrated in the first doubling; the later increment
is small with an interval that includes zero. Three points describe this tested
range, not an extrapolated power law.

Mixture 2100-minus-600 NLL is -0.02240, interval [-0.03306,-0.01229]. At the
matched 2,100-label budget, mixture-minus-pooled NLL is +0.00999, interval
[+0.00335,+0.01655]. Keep pooled linear as the main reference.

## What the capacity calculation adds

For 1.7B, the pooled head selects the same mean-loss penalty throughout. Local
df moves only from 100 to 110 to 115. Its train NLL rises from 0.4977 to 0.5773
as the sample grows; dev NLL falls from 0.6235 to 0.6020 and test NLL from 0.6327
to 0.6195. The observed train/test separation becomes smaller.

For 8B, development selects a weaker mean-loss penalty when the sample grows
from 600 to 1,200. Reference C changes from 0.0001 to 0.001, a tenfold reduction
in mean-loss L2 strength. Local df rises from 37 to 167 and then 182. Test NLL
falls from 0.5590 to 0.5236 and then 0.5231. The small initial local df reflects
the strongly regularized fit at that budget; it is not a fixed intrinsic size of
the readout family. Report the selected penalty and capacity together.

## Mean-score forecasts and simple controls

Pooled macro score-MAE change is -0.519 pp, interval [-1.578,+0.714] pp. The 8B
point estimate improves and the 1.7B point estimate worsens. Within 1.7B, all
three domains have lower NLL at 2,100 labels, while absolute mean-score bias
increases in all three. This is a concrete separation between outcome-probability
quality and score-forecast error on a fixed finite sample.

At 2,100 labels, length/counts has score MAE 2.32 pp versus pooled 2.25 pp;
domain constants give 3.35 pp and TF-IDF 4.12 pp. The probability-loss comparison
is stronger: pooled NLL is 0.5713 versus 0.6396,0.6509,0.6488 respectively.
Both endpoints and all controls remain visible in [the complete table](RESULTS.md).
Do not describe the mean-score change as uniformly reliable across solvers.

## Separate cached subject-shift diagnostic

On the existing biology/physics questions, pooled NLL/score MAE changes from
0.6904/9.98 to 0.6591/8.09 at 1.7B and from 0.5855/10.10 to 0.5641/4.75 at 8B.
The learned mixture ends at 0.6588/5.54 and 0.5676/4.96. These are point estimates
on the separate previously studied shifted-subject sample. They are not merged
into the main three-domain macro result.

## Research decision and checks

Use the 2,100-label setting as the predeclared full-budget comparison and retain
600 as the small-data anchor. The 1,200 point shows that much of the probability
gain is available at an intermediate budget. Preserve the motivated domain-MoE
comparison and its negative matched-budget result. Stop this fixed learning
curve; no larger collection or new architecture is selected automatically.

139/139 artifact, role, source, checkpoint, scoring and regularization checks
pass. All 112 anchor-vector/metric checks reproduce the earlier 600-label study.
There are 3 capacity and 5 probability-mixture synthetic checks, plus 61 local
aggregate checks. No existing official test score, prompt, verifier or label is
changed. All new training identities remain disjoint from tracked prior records.

The head-fit workers take 21.8 and 17.6 seconds including commits and capacity
calculation. The main compute cost is new official training-label generation.
At most two A100-80GB collectors run concurrently. Raw records, answers, arrays
and weights remain on Modal; local exports are aggregates, code and figures.

See [design](DESIGN.md), [math and sizing](SIZING.md), [complete results](RESULTS.md),
[learning curve](figures/learning_curve.png), [per-solver curves](figures/per_solver_curves.png),
[train/dev/test curves](figures/fit_generalization_curves.png),
[regularization and capacity](figures/regularization_capacity.png),
and [paired changes](figures/primary_changes.png).
