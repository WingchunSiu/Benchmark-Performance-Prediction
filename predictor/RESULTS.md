# Baseline verification and first comparison

31 October 2026. The fixed 8B baseline is exported and verified.

## Verification

- Training: 2,396 questions and 4,792 sampled answers.
- Data: 796 GSM8K, 800 easy MATH, and 800 harder MATH questions.
- Solver: the pinned Qwen3-8B checkpoint, with thinking disabled.
- Predictor: final-layer vectors and a logistic head with `C=0.001`.
- Saved predictions, the exported model, and a fresh CPU fit match exactly.
- Nine-group NLL: **0.3052666**, reproducing the midterm result.
- All five local checks passed, including the probability blend check.
- No new solver answers or GPU allocations were used.

The exported model is on Modal:
`/runs/cs467-final-layer-baseline-20261031-v1/baseline.npz`.
Local aggregate checks are in `verification.json`.

## One changed factor: weight penalty

The comparison changes only `C`. A smaller C applies a stronger weight penalty.

| C | Development NLL | Nine-group NLL |
|---|---:|---:|
| 0.001, baseline | **0.2960512** | **0.3052666** |
| 0.0001, stronger penalty | 0.3077579 | 0.3183218 |

The development result keeps the baseline. The test result agrees.
The stronger penalty helps ARC, but worsens AIME and several other groups.
On AIME, its mean forecast rises from 40.8% to 48.5%; observed success is 23.3%.
A stronger penalty therefore does not solve the hard-question coverage problem here.

These are previously studied test questions. This is a regression comparison, not fresh generalization evidence.
The development set still contains mathematics only. Science development data have not been added.
The comparison does not change the solver, prompts, features, training questions, or labels.

Full aggregate comparison results are in `comparison.json`.

## One changed factor: blend two existing predictors

The target is lower probability loss across task types at low prediction cost.
The candidate combines the full-data final-layer head and the mixed layer-24 head.
Both heads remain frozen. The development set chooses one probability-blend weight.
The fixed grid contains 101 weights, including both original heads.

| Predictor | Development NLL | Nine-group NLL |
|---|---:|---:|
| Full-data final-layer baseline | 0.2960512 | **0.3052666** |
| Development-selected blend | **0.2879** | 0.3164442 |

The selected mixed-head weight is 1.0. The blend reduces to the existing mixed predictor.
It gives no improvement over the baseline on the nine test groups.
The paired NLL difference is +0.01118, with interval [+0.00125, +0.02064].
The interval resamples whole questions within groups and keeps fitted heads fixed.

This comparison makes the model-selection gap explicit: the math-only development score
prefers a predictor with higher loss on the broader test.
The baseline remains the reference. Neither tested change improves it.
Full results and all development trials are in `blend_comparison.json`.

The next unresolved issue is development coverage across task types.
This implementation has not added those data or claimed a new generalization improvement.

## Follow-up: shrinkage LDA, 1 November 2026

The same 2,396 questions and final-layer vectors were used to fit shared-covariance Gaussian heads.
The original mathematics development score chose shrinkage 0.1 from eight fixed candidates.
Development NLL was 0.81847, versus baseline 0.29605; nine-group NLL was 1.06435, versus 0.30527.
The candidate did not improve the baseline. It produced excessively extreme probabilities.
No solver answers or GPU allocations were added. Details are in
[the experiment report](../exploration/shrinkage_lda_20261101/RESULTS.md).
