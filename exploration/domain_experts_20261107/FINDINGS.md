# Domain-separated experts: findings

The user proposed training each expert on a different domain and comparing the
result with one linear head trained on the same pooled data. This comparison is
complete. The original pooled linear head remains the main method. It performs
well against simple controls on these new questions; separate domain experts do
not add an overall gain at the fixed training budget.

## Data and method

Reuse the existing balanced training recipe: 200 mathematics, 200 chemistry and
200 engineering questions, with 60 development questions per domain. Each expert
receives only its own 200 training outcomes. The pooled head receives their
600-question union. All feature heads use the same original full hidden vector
and training-fitted standardization. The original pooled, length and TF-IDF
heads are unchanged. The new experts are complete probability readouts, rather
than the PCA64 residual corrections used in the earlier MoE experiment.

Test two combinations: known-domain routing and a learned multinomial gate.
The learned gate is trained on domain identities of the same 600 inputs and
averages the experts' success probabilities. At inference it uses only the
prefill vector. Known-domain routing and domain-constant/intercept controls use
the official category metadata. The shared-slope control adds standardized,
L2-regularized domain indicators to the pooled feature readout.

Training/development data were already available. We filled the missing test
data with **600 new question identities**, 200 per domain, and **1,200 official
outcomes** across Qwen3-1.7B and Qwen3-8B. New stems are excluded from all tracked
prior reservations and official records. Both solvers' predictors and complete
forecasts were frozen before either solver generated any new test outcome.
These are new questions in the training domains, from the same known benchmark.

The pinned official questions, prompt, answering settings and grading code are
preserved. Every sampled question is retained, including truncations and the
official random-extraction fallback. Raw data, arrays and weights stay on Modal.

## Main result

Equal weight for both solvers and all three domains; lower is better:

| Predictor | NLL | Subject-score MAE, pp |
|---|---:|---:|
| Global training-rate constant | 0.6623 | 6.69 |
| Separate domain constants | 0.6523 | 3.58 |
| Length/counts | 0.6462 | 3.55 |
| TF-IDF | 0.6463 | 5.49 |
| Original pooled linear | 0.5959 | 2.77 |
| Shared slopes + domain offsets | 0.5959 | 2.77 |
| Domain experts, known-domain route | 0.6042 | 3.41 |
| Domain experts, learned gate | 0.6037 | 3.29 |

The primary learned-expert-minus-pooled difference is **+0.00785 NLL**, with
paired interval **[-0.00012,+0.01555]**, and **+0.524 pp score MAE**, interval
**[-0.498,+1.506] pp**. There is no clear overall improvement from the domain
mixture. The known-domain route gives a similar result, +0.00835 NLL and
+0.644 pp score MAE. [Complete tables](RESULTS.md) retain every method and domain.

| Solver | Pooled NLL | Learned-expert NLL | Pooled score MAE, pp | Learned-expert score MAE, pp |
|---|---:|---:|---:|---:|
| Qwen3-1.7B | 0.6327 | 0.6311 | 1.50 | 2.48 |
| Qwen3-8B | 0.5590 | 0.5763 | 4.04 | 4.11 |

At 1.7B, NLL changes by -0.00164, interval [-0.01541,+0.01067]; mean-score error
increases. At 8B, NLL increases by +0.01734, interval [+0.00995,+0.02479]. Its
NLL point estimate increases in all three domains. Keep both solver results.

## Useful positive evidence for the pooled method

The pooled frozen-feature head has lower NLL than every declared simple control,
for each solver. Additional paired uncertainty analysis of the unchanged saved
predictions gives these macro changes:

| Pooled linear minus control | NLL change [95% interval] | Score-MAE change, pp [95% interval] |
|---|---:|---:|
| Global constant | -0.0665 [-0.0851,-0.0478] | -3.923 [-6.194,-0.576] |
| Domain constants | -0.0565 [-0.0730,-0.0402] | -0.812 [-2.066,+0.559] |
| Length/counts | -0.0504 [-0.0646,-0.0349] | -0.783 [-2.023,+0.552] |
| TF-IDF | -0.0505 [-0.0655,-0.0347] | -2.723 [-4.518,-0.006] |

This supports useful question-outcome information beyond domain base rates on
the new question sample. Score-MAE point estimates also favor the pooled head;
the intervals against domain constants and length/counts include zero. NLL and
mean-score accuracy remain separate outcomes. Intervals use common question
draws across methods and solvers and condition on the fitted heads.

The baseline intervals were calculated after the primary experiment, from the
same locked predictions and official labels, with no refitting or selection.
See [analysis artifact](baseline_intervals.json) and [baseline plot](figures/pooled_vs_simple_controls.png).

## Routing and error patterns

The learned gate identifies 599/600 domains correctly at 1.7B and 600/600 at 8B.
Mean weight on the correct expert is 0.980–0.998 across solver/domain groups.
The known-domain and learned routes have close performance. This establishes
that the implemented mixture routes questions to their designated domain experts.

The score plot shows a remaining shared error: engineering is underestimated.
For 1.7B, the actual score is 41.5%; pooled predicts 38.90%, and the learned
experts predict 37.08%. For 8B, the actual score is 56.5%; pooled predicts 52.66%,
and the learned experts predict 49.96%. Mathematics forecasts are close at 1.7B;
8B experts match its 78.0% score, while the pooled prediction is 75.55%. The full
macro result retains all these cases.

The source-development pattern is mixed too: expert NLL is lower than pooled
at 1.7B and higher at 8B. The selected common expert C is 0.001 and 0.0001,
respectively. Gate C is 0.1 for both solvers. Increasing C in the fixed grid
raises outcome-head development loss sharply. These are measured selection
patterns under the fixed selection rule.

## Separate cached subject-shift diagnostic

The old biology/physics sample is kept separate from the fresh within-domain
question test. There are no biology/physics experts or new training labels.
The learned mixture changes NLL/score MAE from 0.6904/9.98 to 0.6780/8.33 at
1.7B, and from 0.5855/10.10 to 0.6037/11.38 at 8B. These are reused outcomes,
reported together rather than selecting the favorable solver.

## Decision and checks

Retain pooled linear as the main reference. Report domain-separated experts as
a completed, motivated nonlinear comparison. This new question sample strengthens
the empirical support for the basic frozen-feature predictor, while the extra
domain-specific heads do not improve its overall result at this label budget.
Do not add another partition or architecture based on these test scores.

All 73 artifact/overlap/chronology/scoring/checkpoint checks, 5 synthetic
probability-mixture checks and 21 local aggregate checks pass. Official returned
labels replay exactly, every selected head reproduces its forecasts, and original
source artifacts remain unchanged. At most two A100-80GB workers were used. The
supplementary baseline analysis uses CPUs only and changes no model or outcome.

See [fixed design](DESIGN.md), [protocol](protocol.json), [complete results](RESULTS.md),
[macro comparison](figures/macro_comparison.png), [score forecasts](figures/score_forecasts.png),
[development choices](figures/development_selection.png), [domain routing](figures/domain_routing.png)
and [source-versus-simple controls](figures/pooled_vs_simple_controls.png).
