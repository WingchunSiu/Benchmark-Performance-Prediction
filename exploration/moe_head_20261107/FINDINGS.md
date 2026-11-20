# Two-expert success readout: findings

The two-expert MoE did not improve the overall prediction result in this fixed
comparison. Keep the original regularized linear head as the main reference.
The MoE is a completed nonlinear alternative for the final report.

## What was tested

Keep the original linear logit frozen. Add two affine expert corrections on the
same cached 64-D prompt representation. A small softmax gate assigns weights to
the experts for each question. The full correction head has 260 parameters.
A 130-parameter control averages two experts with fixed weights of 0.5 each.
Both use the last prompt-token prefill vector, before answer generation.

Use both Qwen3-1.7B and Qwen3-8B, both 600-label training recipes, the same
180-question development set, and all 512 biology/physics test questions per solver.
The recipes share questions and outcomes. Select regularization on development
NLL over three fixed seeds. Keep one predeclared primary seed. There are 48 fits
including both architectures, regularization candidates and seeds.

The answering model, official prompt and verifier, labels, question identities
and feature projection stay fixed. This is a comparison on previously studied
cached outcomes. No new solver rollout or GPU is used.

## Overall result

Uniform mean over the four solver/recipe conditions, using the fixed primary seed:

| Readout | NLL, lower is better | Subject-score MAE, pp, lower is better |
|---|---:|---:|
| Original linear | 0.6472 | 8.61 |
| Prior bilinear | 0.6510 | 8.88 |
| Fixed gate | 0.6539 | 9.30 |
| Learned gate / MoE | 0.6538 | 9.79 |

MoE minus original linear is **+0.00658 NLL**, with paired question-bootstrap
interval **[+0.00084, +0.01265]**, and **+1.178 pp score MAE**, interval
**[+0.281, +2.057] pp**. These intervals condition on fitted primary-seed models.

All three selected seeds have higher macro NLL and higher macro score MAE than
the original linear head:

| Seed | NLL change | Score-MAE change, pp |
|---|---:|---:|
| 4671107 | +0.00658 | +1.178 |
| 4671108 | +0.00509 | +0.237 |
| 4671109 | +0.00631 | +1.087 |

MoE minus fixed gate gives NLL -0.00013, interval [-0.00356, +0.00330], and score
MAE +0.492 pp, interval [-0.366, +0.713] pp. Input-dependent routing supplies no
clear overall gain over uniform mixing in this comparison. All conditions and
seeds are retained in [the complete results](RESULTS.md).

## What the fitted models do

Development selection keeps the 1.7B MoE at epoch 1 in both recipes. Its test
correction RMS is about 0.011 logit units, so the primary predictions stay close
to the original linear head.

The 8B models use larger corrections. Their development NLL falls from about
0.6621 to 0.6475 for math-only training, and from 0.6314 to 0.6227 for mixed
training. On held-out biology/physics, NLL rises from 0.5897 to 0.5921 and from
0.5855 to 0.6093, respectively. This is a direct example of better source-dev fit
with poorer held-out-subject prediction under the fixed selection rule.

The 8B gate affects the output: replacing its weights with a uniform average of
its own fitted experts changes test logits by RMS 0.283 and 0.132. Thus, the
fitted correction uses input-dependent mixing. The performance comparison above
still favors retaining the original linear head. The same-experts routing
diagnostic and the separately trained fixed-gate control answer different checks.

## Research decision and artifacts

Record this result alongside the prior bilinear and MLP comparisons. Added head
flexibility has not improved the macro forecast on this official cached suite.
Use these measured outcomes in the report's methods and error-analysis sections.
Complete this attempt without another expert-count or temperature search.

The two CPU workers finish in 40.7 and 51.8 seconds, including per-trial commits.
All raw data, arrays and weights remain on Modal. There are 126/126 integrity and
checkpoint checks, 13/13 synthetic implementation checks and 12/12 local aggregate
checks passing. All 96 original-baseline and 72 prior-neural-head metric checks
reproduce their source results.

See [design](DESIGN.md), [protocol](protocol.json), [full tables](RESULTS.md),
[macro plot](figures/macro_comparison.png), [development curves](figures/development_curves.png)
and [routing diagnostics](figures/routing_diagnostics.png).
