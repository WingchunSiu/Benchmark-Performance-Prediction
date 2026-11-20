# Findings: a bounded nonlinear readout comparison

November 7, 2026. The approved low-rank interaction model and its two matched
controls have been implemented, trained and evaluated. This is a completed
negative result on the cached official-protocol regression suite.

## Input clarification

The predictor reads the frozen solver's final-layer vector at the **last prompt
token after the entire official prompt has been processed**. The prompt includes
the question, options, instruction and official demonstrations. The current
question's generated reasoning tokens and intermediate reasoning hidden states
are not input features. Completed official rollouts supply success/failure labels.
The nonlinear branch uses the same cached pre-generation vector as the linear head.

## What changed

Keep the full-vector linear logit frozen, and add jointly learned feature products:

`p = sigmoid(z0(h) + a^T ((U r) * (V r)))`.

`r` is a shared training-only 64-dimensional whitened PCA projection. Eight
interaction channels add 1,032 trainable parameters. Controls add a 65-parameter
linear correction or a 1,057-parameter GELU MLP on the same projected inputs.
All new heads have the same source labels, optimizer budget, correction penalty
and development access. Each starts at exactly the existing linear prediction.

Use both solvers and both 600-label recipes, retain every test subject, select
regularization only with dev, and report three fixed seeds. The primary seed was
fixed before training. No best-test-seed or per-subject method selection is used.
There are 72 small-head fits including the two regularization candidates and
controls. These are not 72 solver evaluations or independent outcome datasets.

## Main result

Uniform mean paired changes across all four solver/recipe cells, relative to the
unchanged original linear head. Positive is worse.

| Added head | NLL change | Paired 95% interval | Subject-score MAE change, pp | Paired 95% interval, pp |
|---|---:|---:|---:|---:|
| Linear correction | +0.00671 | [+0.00260, +0.01103] | +0.685 | [+0.565, +1.420] |
| Size-matched MLP | +0.00478 | [+0.00061, +0.00943] | +0.417 | [-0.206, +1.286] |
| **Bilinear interactions** | **+0.00384** | **[+0.00064, +0.00713]** | **+0.263** | **[-0.258, +0.375]** |

The interaction head has slightly higher probability loss overall. Its aggregate
score-error change is small and its interval includes zero. Its comparison with
the size-matched MLP also has intervals including zero: NLL difference -0.00093
[-0.00650, +0.00446], score MAE difference -0.154 pp [-1.279, +0.462].

## All original-versus-interaction conditions

| Solver | Training recipe | Original NLL | Interaction NLL | Original score MAE, pp | Interaction score MAE, pp |
|---|---|---:|---:|---:|---:|
| 1.7B | Math only | 0.7232 | 0.7384 | 11.22 | 12.36 |
| 1.7B | Mixed | 0.6904 | 0.6902 | 9.98 | 10.00 |
| 8B | Math only | 0.5897 | 0.5901 | 3.16 | 3.03 |
| 8B | Mixed | 0.5855 | 0.5855 | 10.10 | 10.11 |

Small favorable cells do not change the whole-suite conclusion. The complete
constant, length/count, TF-IDF, linear-correction and MLP tables remain in RESULTS.md.

## Training stability and fit behavior

The three seeds' interaction-head macro NLL changes are +0.00384, +0.00257 and
+0.00026. Their score-MAE changes are +0.263, +0.161 and -0.061 pp. No seed gives
a lower overall NLL. Keep all seeds rather than presenting only the most favorable.

In the 1.7B math-only primary run, the interaction branch learns a substantial
correction: source correction RMS is 0.384 logits, and training NLL falls from
about 0.472 to 0.412. Dev NLL falls from 0.6589 to 0.6549, but test NLL rises from
0.7232 to 0.7384. Two of the other primary interaction runs select the first epoch,
leaving predictions near the linear reference. The observed pattern is improved
source fit in some runs without a corresponding held-out improvement.

The added branch only models interactions within its 64-dimensional subspace;
the full-vector linear term remains available. This defines the tested method's
scope. The study records this method's measured result rather than a general
ranking of every nonlinear architecture.

## Research decision

Keep the original linear head as the principal reference for this project. Record
the low-rank interaction network as the substantive new nonlinear method and
report its full negative comparison. The new-method empirical work is complete;
the final-report methods/results still need integration. MoE remains a separate
unrun alternative. This bounded attempt does not trigger architecture retries or
repairs aimed at a weak test group.

The 512 evaluation questions and official labels already existed and informed
the broader research direction. This is a regression/exploratory comparison, not
fresh independent confirmation. Paired question intervals condition on the fitted
primary-seed heads; training variability is shown separately. Recipe cells share
questions and stay paired in all resampling.

## Integrity and resources

- 133/133 source, prediction-lock, model-file and checkpoint-reproduction checks pass.
- All 96 inherited-baseline metric comparisons reproduce the source results.
- 11/11 synthetic implementation checks and 9/9 local aggregate checks pass.
- Fitting loads outcome labels only from math, chemistry and engineering. Both
  solvers' selections and prediction hashes are locked before evaluation reads
  the cached biology and physics labels.
- The solver, official prompt, question membership, generation and verifier are
  unchanged. No new rollout or feature extraction was performed.
- Two CPU workers take about 120 and 127 seconds, including projection and
  per-trial volume commits. The measured per-trial training/prediction/save segments
  total about 14.4 seconds. No GPUs were allocated.
- Raw data, projections, per-question predictions and model weights remain on
  Modal at `/runs/cs467-nonlinear-head-20261107-v1`. Local files are code, aggregates
  and figures.

See [locked protocol](protocol.json), [full numeric tables](RESULTS.md),
[macro figure](figures/macro_comparison.png), [every condition](figures/all_conditions.png)
and [development curves](figures/development_curves.png).
