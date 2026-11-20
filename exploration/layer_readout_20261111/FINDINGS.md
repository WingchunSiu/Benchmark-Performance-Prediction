# 1.7B iteration: prefill representation depth

November 11, 2026. The three-layer comparison is complete. Keep the original
final-layer pooled readout. The representation already predicts outcomes better
than simple controls; the tested intermediate layers do not add an overall gain.

## Question and fixed comparison

The prospective hypothesis was that a middle or late-intermediate prefill
representation makes success easier to read than the final representation.
Compare decoder blocks 14,21,28 of Qwen3-1.7B, always at the last exact official
prompt token, with the same frozen final RMSNorm and 2048-dimensional features.
Each logistic head receives the same 2100 training outcomes. Each scaler uses
the same original 1000 unlabeled training identities. Choose regularization and
one layer using the same 180 source-dev questions. The official questions,
prompts, generated answers, verifier and score labels stay fixed.

## Result

All 600 covered-domain test questions, equally allocated across chemistry,
engineering and mathematics; lower loss and score error are better:

| Readout | Dev NLL | Test NLL | Within-subject AUROC | Subject-score MAE, pp |
|---|---:|---:|---:|---:|
| Original final layer | 0.6020 | 0.6195 | 0.6973 | 2.21 |
| Block 14 | 0.5878 | 0.6203 | 0.6905 | 2.80 |
| Block 21 | 0.5955 | 0.6209 | 0.6912 | 2.28 |
| Re-extracted final layer | 0.6013 | 0.6195 | 0.6975 | 2.22 |

Development chooses block 14. Its main-test NLL change versus the cached
reference is +0.00085, paired interval [-0.01387,+0.01558]; score-MAE change is
+0.584 pp, interval [-0.850,+1.207]. The selected intermediate representation
has a lower dev loss and a similar main-test loss. All three layers select the
same reference C=0.001, with actual C=0.001*600/2100. The observed ordering is
not a difference in the chosen penalty value. The train/dev/test plot retains
all depths, not only the selected one.

The layer-14 subject pattern is mixed: mathematics NLL decreases
0.6028→0.5887, chemistry increases 0.6168→0.6350, and engineering changes
0.6387→0.6372. All three absolute mean-score errors increase. Mathematics
shows the distinction directly: better NLL coexists with an overestimate of
2.39 rather than 1.04 pp. Retain the whole-subject mean, with NLL and score
accuracy as separate outcomes.

## Useful signal remains in the original readout

At this exact 1.7B label budget, the original readout gives NLL 0.6195 versus
0.6890 for domain constants, 0.6797 for length/counts and 0.6993 for TF-IDF.
Its paired NLL changes are -0.06951 [-0.08983,-0.04886],
-0.06019 [-0.07952,-0.04017] and -0.07983 [-0.10432,-0.05245], respectively.
Within-subject AUROC is 0.6973, versus 0.5000,0.5736,0.5768. This supports
question-level information beyond simple subject rates and text controls.
The score-MAE point estimates favor the representation, with intervals including
zero against these controls; report both endpoints.

## Separate cached subject shift

| Readout | Biology/physics NLL | Subject-score MAE, pp |
|---|---:|---:|
| Original final layer | 0.6591 | 8.09 |
| Block 14, dev-selected | 0.6713 | 8.49 |
| Block 21 | 0.6521 | 8.02 |
| Re-extracted final layer | 0.6588 | 8.12 |

There are 256 questions per shifted subject. The selected layer's NLL change
is +0.01223 [-0.00557,+0.02946]. Block 21's point change is
-0.00699 [-0.02081,+0.00544]; it was not selected on development.
Biology is underestimated by 10.8–15.0 pp across the tested depths, while
physics is overestimated by 1.9–5.3 pp. Keep these two subjects separate from
the covered-domain comparison. These previously studied questions describe
the existing shift limit; no subgroup is selected for a new repair.

## Decision and next hypothesis

Keep the original final-layer pooled head. Lower the priority of a larger
depth sweep and additional independent domain experts. The current iteration
supports retaining the useful simple readout and evaluating its aggregate
probability scale and transfer with the same care as outcome ranking.

A candidate next hypothesis is that limited training/dev samples make model
selection and mean forecasts sensitive to the sampled questions. A bounded
follow-up could hold the representation and head family fixed and quantify
training-sample and development-selection variability using stratified
resampling. The observed dev/test ordering motivates that check; the cause has
not been measured in this study. No such follow-up is launched automatically.

## Checks and cost

All 80 remote integrity/numerical checks and 46 local aggregate/export checks
pass. This includes 42 exact replay checks for existing reference metrics.
The final-feature numerical control passes; its re-extracted/refitted main-test
NLL differs from the cached reference by 0.00000049. The stored final vectors
have mean cosine 0.999949 with newly extracted vectors; feature equality is not
assumed. All official prompt tokens are checked against the pinned tokenizer.
All referenced parent artifacts retain their hashes. Fitting masks test labels;
a complete prediction lock precedes this experiment's evaluation.

One A100-80GB extracts all three layers in 163.9 seconds, with peak allocated
memory 6.74 GiB. No new solver answer is generated. Raw rows, vectors and
weights remain on Modal. There are four local PNG/PDF scientific figure pairs.
The fixed test suites and dev set have been studied before, so this is an
exploratory regression experiment. Bootstrap intervals condition on fitted heads.

See [design](DESIGN.md), [complete results](RESULTS.md),
[depth comparison](figures/depth_comparison.png),
[subject forecasts](figures/subject_forecasts.png),
[calibration](figures/calibration.png) and
[development selection](figures/development_selection.png).
