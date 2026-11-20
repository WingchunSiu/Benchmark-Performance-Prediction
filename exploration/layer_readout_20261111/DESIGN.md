# Qwen3-1.7B: a bounded representation-layer iteration

November 11, 2026 (America/Los_Angeles). The user requested further 1.7B
iterations with explicit hypotheses, observations and a decision before expanding.
Safety applications remain motivation; they add no task to this experiment.

## Evidence and hypotheses

The fixed 600/1200/2100-label study gives 1.7B pooled NLL
0.6327/0.6242/0.6195 and subject-score MAE 1.50/2.10/2.21 pp. Its domain
mixture has NLL 0.6272 at 2100 labels. The pooled readout already improves on
domain constants (0.6890 NLL) and length/count features (0.6797 NLL).
The earlier nonlinear heads and additional labels do not settle representation
choice. The matched official-protocol study has not compared readout layers.

H1: A middle or late-intermediate prefill representation makes success more
accessible to the same regularized linear readout than the final representation.
Test decoder blocks 14,21,28 out of 28, at the same last prompt token. Apply
the model's frozen final RMSNorm to every candidate. This holds normalization,
dimension, position, input and readout family fixed while changing depth.
The three points test a coarse depth hypothesis, not the optimum over all layers.

H2: Better outcome prediction and more accurate finite-sample mean forecasts
can move separately. Record NLL, Brier, within-subject AUROC and subject-score
MAE together. Plot calibration and all three subject forecasts without choosing
a subgroup to repair. This is a diagnostic, not a separate correction method.

## Fixed experiment

Use only Qwen3-1.7B at revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e.
Reuse all 3392 identities from sample_scale_20261107: 2100 training, 180 dev,
600 covered-domain test and 512 cached biology/physics shift questions.
No new questions, generated answers, grading calls, prompt changes or regrading.
The existing official MMLU-Pro scores and generation settings stay unchanged.
Use the exact stored official prompt tokens, checking text/token equality.

Fit each layer's StandardScaler on the same original 1000 unlabeled training
identities used by the cached final-layer reference. Each head fits the same
2100 binary training labels. Use the existing five-point reference C grid
[1e-5,1e-4,1e-3,1e-2,1e-1], with C_actual=C_reference*600/2100.
Choose C separately for each layer by equal-subject NLL on the same 180 dev
questions. Choose the deployment layer by this same dev criterion, with the
final layer preferred on exact ties. Report every layer and C trial. No test
label enters fitting or layer selection.

The primary comparison is the dev-selected layer versus the exact cached
2100-label pooled final-layer readout, on all 600 covered-domain test questions.
Report paired NLL and subject-score MAE changes with 2000 stratified question
bootstrap draws, conditional on fitted heads. Fixed individual-layer comparisons
are secondary and have pointwise intervals. Biology/physics stays a separate
cached subject-shift diagnostic. Both test suites were studied previously;
this is an exploratory regression experiment, not new confirmation data.

## Numerical controls and provenance

Re-extract the normalized final block as well as the intermediate blocks.
Compare it with the cached final features using cosine similarity and the old
readout's logits. Before fitting, require mean cosine >=0.999, p99 absolute
logit difference <=0.05 and absolute main-test mean probability difference
<=0.002. These controls need no test outcomes. Also refit the re-extracted
final features with the same protocol and report it as a numerical control.
All transforms use training identities only; fixed official labels are read
only when their role is needed. Save a prediction lock before evaluation.
Hash all referenced source records, prompts, features, fitted heads and labels.
The previous studies and their registered source code remain read-only.

## Decision and stopping

If development selects an intermediate layer and its covered-domain NLL improves
with a paired interval below zero, prioritize representation depth in the next
research step; inspect its mean-score and separate shift results as well.
If the depth comparison is flat or worse, retain the final-layer reference and
lower the priority of a larger depth sweep. If NLL improves while score MAE does
not, keep these two outcomes separate when interpreting the method.
Complete this one three-layer comparison and stop. No automatic layer
combination, normalization sweep, new architecture, extra training collection
or new safety/RL task follows its test results.

Use one A100-80GB for prefill extraction, below the two-project-GPU cap. Heads
and uncertainty estimates run on CPUs. Raw prompts, vectors, labels and weights
remain on Modal. Export only code, config, aggregate reports and scientific
PNG/PDF figures.
