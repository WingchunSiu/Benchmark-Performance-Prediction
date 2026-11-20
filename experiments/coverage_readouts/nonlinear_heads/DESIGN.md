# Low-rank nonlinear readout: locked head-only experiment

November 7, 2026. Authorized by the user after the candidate-design discussion.
The protocol is fixed before new head fitting. No new answering-model outcomes
are required for this attempt. Cached test results informed the research direction,
so this is an exploratory/regression study. A later independent confirmation would
use prospectively fixed new questions after the final method is selected.

## Question

Do learned pairwise feature interactions add useful success information beyond
the established linear probe and a similarly sized ordinary MLP? The macro
review supports useful frozen representations but uneven probability transfer.
This experiment tests a readout mechanism, without assuming it caused those errors.

## Controlled inputs and output

Reuse both solvers, both fixed 600-label training recipes, the shared 180-question
dev set and all 512 held-out biology/physics questions from the pinned official
MMLU-Pro run. Use the original normalized final-layer last-prompt-token features.
The entire prompt is processed before this vector is read. Generated reasoning,
intermediate reasoning states and answers are not predictor inputs. Official
rollouts supply binary outcome labels. The answering policy and verifier stay fixed.

The original full-vector logistic logit is frozen. A shared training-only PCA
with whitening gives `r` in 64 dimensions. Fit that transform on the same 1,000
unlabeled source-training questions as the parent study, excluding dev/test. Add
the learned bilinear correction

`delta(r) = a^T ((U r) * (V r))`, `p = sigmoid(z0 + delta)`.

There are eight interaction channels and 1,032 added trainable parameters. `U,V,a`
are trained jointly. Initialize `U,V` independently and nonzero, and `a` at zero,
so all methods start with exactly the original baseline's probabilities.

## Controls and training

- Frozen original logistic, constant, length/count and TF-IDF predictions.
- A 65-parameter linear residual on the same PCA vector.
- A 64-to-16-to-1 GELU residual MLP, 1,057 parameters.
- The 1,032-parameter bilinear branch.

All new controls use the same base logit, projected inputs, source labels,
optimizer budget, correction penalty and dev access. Use BCE plus a squared-logit-
correction penalty, without changing natural class balance. The only hyperparameter
grid is lambda in {0.01,0.1}. Architecture, learning rate and training settings are
fixed in protocol.json. Retain all epochs' source/dev aggregate training curves.

For each run, choose the best positive epoch by equal-category dev NLL. Select
lambda using mean dev NLL over three fixed seeds. Use the predeclared first seed
for the primary fitted predictor, and report all seeds and their metric spread.
There is no test-seed selection or primary ensemble. Keep the original baseline
as a separate method even when the new branch performs worse.

## Full-suite reporting

Retain every solver/recipe/subject combination. Compute per-cell probability loss
and score error, paired differences from the unchanged linear reference, and
uniform means of those differences over the four cells. Report NLL and score MAE
as separate endpoints. Paired bootstrap draws keep the same question identities
together across recipes and solvers. Report training-seed variation separately.
Do not tune per-subject corrections or select the best recipe on test results.

## Execution and checks

All fitting uses Modal CPU workers. Source records, features, labels and heads are
read-only inputs. Hash them before fitting and verify them afterward. Fit code
loads labels only from math, chemistry and engineering files. Freeze every model,
selection and prediction hash before the evaluation stage loads the cached biology
and physics labels. These outcomes already exist; the lock records fitting/evaluation
separation, not a claim that outcomes were newly collected after prediction.

Synthetic checks cover parameter counts, exact zero-correction initialization,
independent calculation of the bilinear output, optimizer gradient flow, checkpoint
reload and an interaction-only toy task. They validate implementation, not empirical
performance. No source answer is regraded, no question is removed and no official
score is adjusted. Stop after this bounded comparison; MoE remains a separate idea.
