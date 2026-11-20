# Two-expert gated success readout

November 7, 2026. The user explicitly authorized trying the previously proposed
MoE alternative after the completed bilinear comparison. This is a separate,
bounded head-only experiment. The earlier bilinear stopping rule remains its
historical record; the new request authorizes this additional attempt.

## Hypothesis and architecture

Test whether input-dependent combinations of readout rules improve prediction
relative to one global affine rule and to uniform expert mixing. Use the exact
existing pre-generation final-layer last-prompt-token features. No generated
reasoning or later hidden states enter the predictor.

Keep the full-vector logistic base logit frozen. Reuse the exact training-only
64-D whitened projection from the completed nonlinear study, without refitting it.

`g(r) = softmax(G r + c)`

`e_k(r) = w_k^T r + b_k`, for k = 1,2

`delta(r) = g_1(r)e_1(r) + g_2(r)e_2(r)`

`p = sigmoid(z0 + delta)`.

This is logit mixing of two small affine readout corrections, not a mixture of
two full answering models. The learned gate adds input-dependent nonlinearity.
The two experts are both evaluated; there is no sparse routing infrastructure.
The learned model has 260 trainable parameters. Expert values start at zero;
gate weights are independently nonzero so expert gradients can diverge.

The control has the same two expert corrections and a fixed [0.5,0.5] gate, 130
trainable parameters. Its function class is affine. This isolates the use of an
input-dependent gate. The earlier 65-parameter linear residual, matched MLP and
bilinear predictions remain unchanged cached references in the complete tables.

## Fixed data, training and selection

Reuse both solvers, both 600-label recipes, the shared 180-question source dev set,
and all 512 biology/physics questions. The official answering/scoring protocol and
all outcomes remain unchanged. Cached tests have already informed research choices,
so results are exploratory regression comparisons, not fresh confirmation.

Use exactly the prior residual-head optimization budget, correction penalty,
two-value lambda grid, three seeds and dev-only selection rule. The primary seed
is fixed in protocol.json. The gate temperature is 1 and the expert count is 2;
neither is searched. Do not add per-subject routing or target-class rebalancing.

## Full reporting and checks

Report original linear/simple baselines, all prior nonlinear references, fixed
gate and learned gate for every solver/recipe condition. Report macro paired NLL
and score-MAE changes against the original linear head, learned-minus-fixed gate,
and learned-minus-prior-bilinear. Keep the same paired question draws across
methods, recipes and solvers. Report all seeds and their variation.

After selections are frozen, inspect aggregate routing means, variation, entropy,
expert disagreement and the contribution of dynamic mixing on train/dev/test.
These describe the fitted model; expert indices do not have predefined subject
meanings. Do not use routing summaries to tune the model after seeing test scores.

Synthetic checks cover zero-update identity, parameter counts, normalized gates,
independent numerical output, checkpoint reproduction, expert permutation,
affine equivalence of uniform mixing and gate/expert gradient flow.

All fitting is on Modal CPUs, at most two four-CPU workers. No new rollout or
feature extraction is required. Source arrays, labels, projections and old heads
are read-only and checked by hashes. Store raw arrays and fitted weights on Modal;
export only code, configuration, aggregate results and figures locally. Finish
this fixed architecture and control without automatic expert-count or other
architecture retries.
