# Training-sample learning curve

November 7, 2026. The user asked whether 600 labels are too few for the predictor
parameter count and requested a larger training regime with a quantitative basis.

## Quantitative motivation

The frozen backbone does not contribute trainable parameters. Each binary linear
readout has 2,049 parameters for 1.7B and 4,097 for 8B. Each domain expert has the
same count but currently only 200 own-domain labels. The strong selected L2
penalty reduces local fitting flexibility: the CPU Hessian audit gives about
100/37 local effective degrees of freedom for the pooled heads and 36–40/11–14
per expert. These are conditional IRLS diagnostics, not sufficient-sample bounds.

For an additional scale reference, an independent Bernoulli sample mean near
p=0.5 has standard error 0.5/sqrt(n). Its normal 95% margin is about 6.9 pp at
n=200 and 3.7 pp at n=700. This describes a simple rate estimator under stated
assumptions, not a guarantee for a feature model or this finite benchmark.

The tracked-reservation audit leaves enough questions for 700 training labels in
each of the three current domains while preserving dev/test roles. Fit a nested
curve at 200,400,700 per domain, totaling 600,1200,2100. This is a fixed 3.5-fold
increase, not a search for a favorable test size.

## Data and fixed protocol

Reuse the original 200 training questions per domain and the original 60-per-domain
development set. Reuse the extra 400 official mathematics training labels, which
were never development/test questions. Collect 100 new math, 500 chemistry and
500 engineering outcomes per solver: 1,100 new identities, 2,200 new outcomes.
Fresh identities and their order are fixed before label generation. The current
600 within-domain and 512 biology/physics question identities and official labels
stay unchanged. No new test answer generation or regrading is needed.

The pinned official MMLU-Pro dataset, author local-CoT code, prompts, model
revisions, decoding and returned grading policy are unchanged. Retain format
failures, truncations and official random fallback. New outcomes are training
labels, not additional independent test examples.

## Model comparison and selection

Use the exact original feature standardization, length transform, TF-IDF vocabulary
and domain-indicator transform throughout. The 600-label anchor loads the exact
stored eight reference heads. The same eight methods are reported at all sizes.
The domain gate is frozen at its already fitted 600-input version; more correctness
labels change success readouts, keeping the routing rule fixed. This isolates
readout-data scaling without adding a new gate-training branch.

Larger sizes refit pooled linear, the three own-domain experts, shared slopes with
domain indicators, length and TF-IDF heads. Domain/global constants use the same
labels. Experts receive only their own domain outcomes. Every learner at a given
size uses the same selected training identities and available information.

Preserve the original five-point C grids as reference grids. sklearn optimizes
mean BCE + ||w||²/(2*n*C). At each size use C_actual=C_reference*n_reference/n,
with reference n=600 for pooled/control heads and 200 for an expert. Thus a grid
entry represents the same average-loss regularization at all sizes. Select C by
the original equal-domain dev NLL; all experts share one selected reference C.
No test labels select regularization, size or model. Report every declared size.

## Endpoints and uncertainty

Primary: 2100-minus-600 paired NLL and subject-score MAE changes for pooled linear
and the learned domain mixture. Report both solvers, all three domains and the
intermediate 1200 point. Also report learned-mixture-minus-pooled at each size
and the complete simple-control table. Keep old biology/physics as a separate
cached subject-shift diagnostic, not part of the main macro score.

Use 2,000 whole-question bootstrap draws, stratified by domain and common across
sizes, methods and solvers. Intervals condition on the fitted heads and fixed
nested training sample. Plot train/dev/test loss, forecast MAE, selected reference
regularization and local effective capacity. The test suite has informed past
project decisions; call this a regression learning curve, not a fresh confirmation.

## Execution and stopping

At most two A100-80GB workers collect only the new training features and official
outcomes. Fit heads on at most two four-CPU workers after generation. All raw
questions, answers, arrays and weights stay on Modal. Export only code, aggregates
and scientific figures. Check source hashes, role overlap, original-anchor replay,
selected checkpoints and official-label replay. Complete these three sizes and
stop; further data or architecture changes need a new research question.

Objective reference: [scikit-learn 1.6 logistic regression](https://scikit-learn.org/1.6/modules/linear_model.html#logistic-regression).
The local capacity formula is derived in the sizing report from the penalized
logistic Hessian; it is a local approximation, not a cited generalization bound.
