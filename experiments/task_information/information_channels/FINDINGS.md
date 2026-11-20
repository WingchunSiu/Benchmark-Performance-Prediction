# Information channels: completed experiment

November 13, 2026, America/Los_Angeles. Target: Qwen3-1.7B under the pinned
official MMLU-Pro policy. The main run and read-only diagnostics are complete.

The retained last-token linear head has the lowest overall loss and subject-score
error among the tested methods on 660 new questions. Its fresh equal-subject NLL
is 0.6773, versus 0.6993 for domain constants. Richer token readers remain close
to this reference. The separate semantic encoder has large errors on subjects
without outcome-training labels, including when its features are combined with
the solver's vector. Keep the existing main method and record these alternatives.

## Design and evidence

The [prospective design](DESIGN.md) and [configuration](protocol.json) were fixed
before fitting. Every candidate receives the same 2,100 training outcomes
(700 mathematics, chemistry and engineering) and 180 development questions.
All methods make predictions before generating any answer tokens. The models,
source versions, official prompts, decoding and returned grading outcomes are
fixed. Official few-shot examples remain in the input; the target reference
answer and the target generated answer never enter the predictor.

We compared the original final-vector logistic head, a frozen
Qwen3-Embedding-0.6B semantic encoder with a logistic head, concatenated semantic
and solver features, and three residual neural readers. The readers share a
32-unit projection and use the last vector, uniform target-token pooling, or
learned-query target-token attention. All token states retain the original full
prompt context. Last/mean readers have 65,761 parameters; attention adds 32.
Three fixed training seeds are averaged in probability space. The same
development procedure selects epochs and weight decay for each architecture.

Fresh identities were reserved before fitting, excluding normalized question
stems in tracked historical records and reservations. The fixed counts are
100 each in biology, business, economics, physics and psychology; 60 each in
chemistry and computer science; and 40 mathematics. Engineering had only two
unused stems after the conservative availability audit. These are eight official
category subsets, rather than a full MMLU-Pro score. Subjects receive equal
weight in the main metrics. The 100 covered-subject and 560 held-out-subject
questions are also reported separately. Previously studied tests remain separate
regression suites.

All predictions were locked before generating the 660 fresh official outcomes.
Development selected the last-token MLP: NLL 0.5956 versus 0.6020 for the original
linear head. We report that selection and every candidate, including its fresh
test result, without choosing a seed or a method for individual test subjects.

## Main results

NLL measures per-question probability forecasts. Score MAE averages the absolute
error in each subject's predicted success rate, in percentage points. Lower is
better for both. AUROC is averaged within subjects, then across subjects.

| Method | Fresh NLL | Subject-score MAE (pp) | Within-subject AUROC |
|---|---:|---:|---:|
| Global training success rate | 0.6996 | 11.30 | 0.500 |
| Domain training success rate | 0.6993 | 11.07 | 0.500 |
| Length/count features | 0.7783 | 16.56 | 0.503 |
| TF-IDF | 0.7311 | 10.30 | 0.508 |
| **Retained last-token linear** | **0.6773** | **9.59** | 0.617 |
| Re-extracted/refitted linear control | 0.6784 | 9.68 | 0.616 |
| Semantic encoder + linear | 1.1030 | 26.44 | 0.532 |
| Combined encoders + linear | 0.7130 | 13.75 | 0.617 |
| Last-token MLP, development selected | 0.6809 | 9.82 | 0.617 |
| Mean token reader | 0.6798 | 10.32 | 0.622 |
| Attention token reader | 0.6798 | 10.34 | 0.623 |

The retained linear head improves NLL over domain constants by 0.02199;
the paired 95% interval is [-0.04241, -0.00183]. Its score-MAE change is
-1.48 pp, with interval [-3.12, +1.98]. Thus the new data support better
probability forecasts, while the aggregate-score advantage is less certain.

The primary attention-minus-last-MLP NLL change is -0.00112
[-0.00384, +0.00168]. The development-selected method's change versus the
retained linear head is +0.00359 [-0.00083, +0.00811]. The semantic encoder's
change is +0.42569 [+0.36065, +0.48523]; the combined encoder's is
+0.03564 [+0.02439, +0.04613]. These intervals resample questions within the
eight named subjects, conditional on the fitted heads. Training-seed variation
is shown separately in the [reader figure](figures/reader_comparison.png).

## What the comparison teaches us

**1. Cross-subject probability errors are the largest observed weakness.**
For the retained linear head, score MAE is 2.77 pp on fresh covered subjects
and 11.86 pp on fresh subjects without training labels. Biology has actual
success 64% but predicted success 46.0%; economics has 63% versus 43.6%;
physics has 33% versus 47.3%. Business and computer science have much smaller
errors. The [subject heatmaps](figures/subject_errors.png) show every subject
and method, including these different directions of error.

**2. The tested generic semantic representation transfers poorly.**
Its covered-subject MAE is 1.80 pp, but its held-out-subject MAE is 34.65 pp.
Predicted biology success is 3.3% against 64% observed; physics is 81.0%
against 33%. On held-out subjects, mean within-subject AUROC is 0.498.
Both probability scale and question ranking are affected. Adding these
features to the solver vector also raises whole-suite error.

A possible mechanism is sensitivity to subject/context features, including the
official few-shot examples in the complete prompt. The small semantic encoder
also has a different pretraining objective and size from the solver. These are
hypotheses for the observed result; this experiment did not isolate their
individual contributions. The measured conclusion concerns this frozen encoder,
linear readout, label coverage and prompt recipe.

**3. Learned attention stayed almost uniform in this run.**
Post-fit attention diagnostics use the 180 development questions, without
refitting. Mean entropy divided by log(token count) is 0.99991, 0.999999 and
0.99987 across seeds. The mean effective token fraction, exp(entropy)/token
count, is 99.95%, 99.999% and 99.93%. The largest token weight is only about
1.01–1.11 times a uniform weight on average. This matches the nearly identical
mean-reader and attention-reader test predictions: their NLL difference is
0.0000025. The selected attention checkpoints are at epochs 2, 1 and 2.

The [development curves](figures/development_selection.png) show rising loss
after the first few epochs. Seed variation is larger than the mean-versus-
attention difference: attention's fresh NLL ranges from 0.6688 to 0.6917;
the fixed probability ensemble is 0.6798. Its prediction ranks remain very
close to the original linear head (Spearman correlation 0.9912). The tested
reader chiefly makes small corrections to the original forecast.

**4. Prediction quality and cost should be evaluated together.**
On the same 64 training prompts, warmed A100 execution at batch size eight
takes 49.07 ms/question for the solver encoder and 31.86 ms for the semantic
encoder. The latter reduces the measured encoder component by about 35%, but
has much higher fresh prediction error. The combination requires both encoders.
These timings exclude model loading, tokenization, network and transfers.
Three-head GPU inference adds about 0.060 ms/question for last-token MLP,
0.124 ms for mean pooling and 0.146 ms for attention, with features already
resident on the GPU and batch construction excluded.

## Research decision

Retain the original linear head as the main zero-generation method. Preserve
the semantic, hybrid and token-reader comparisons as measured alternatives.
Do not extend this run with test-driven subject repairs or seed selection.

The next distinct question is whether a small amount of actual execution adds
useful predictive information. A prospective 0/32/128-token study would measure
prediction loss and cost along the same original answering trajectories, with
the complete official outcome as its fixed target. Nonzero budgets would be
reported as early-execution prediction, separate from the zero-generation
system. This is a proposed next study; it has not been launched. The broader
research map also retains model-conditioned prediction and task-directed
representation learning as separate, untested extensions.

## Verification, storage and artifacts

All 37 remote integrity checks passed, including locked prediction hashes,
chronology, split counts, source hashes, history disjointness, original baseline
anchors and exact official outcome replay. The official scorer's returned
second-pass random-fallback labels are retained. A fresh-vector numerical
control passes the registered tolerances; refitting on those vectors changes
fresh NLL by +0.00107. The post-fit diagnostic preserves the prediction hash.
The report builder passes six consistency/export checks and emits five figure
sets as PNG, PDF and editable-text SVG.

One A100 ran the sequential extraction/fitting/generation stages. Raw questions,
responses, labels, features and weights remain on Modal under
`cs467-public-outcomes-20261023:/runs/cs467-information-channels-20261113-v1`.
The token-state array alone is 3,703,709,696 bytes. Local outputs contain code,
hashes, logs, aggregates and figures. Main-run app:
`ap-RsVmJ4SOa1mPDGqK0poXCu`; successful diagnostic app:
`ap-pmpafQTSL91NSTEUjAyIZ2`. Both completed. An earlier diagnostic import failure
was fixed before the successful read-only run; its idle app was stopped.

See [all results](RESULTS.md), [diagnostics](diagnostics.json),
[remote verification](verify.json), [local verification](local_verification.json),
[overview figure](figures/information_channels.png), and
[information-flow diagram](figures/method_diagram.png).
