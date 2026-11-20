# Information channels for zero-generation success prediction

Registered November 13, 2026, before new fitting or outcome generation.

Question: does prediction improve by changing what the assessor observes,
rather than only changing a head on the last prefill vector?

All methods predict the frozen Qwen3-1.7B official-policy binary outcome. Reuse
2100 training labels (700 per mathematics, chemistry, engineering), the 180-question
development split, and the original 1000 unlabeled training identities for fitting
feature transforms. Use natural outcome frequencies. Do not update the solver.

## Inputs and methods

- `cached_linear`: exact retained final-vector scaler/head, with original cached
  vectors for old questions and a checked re-extraction for new questions.
- `fresh_linear`: numerical control, same regularization grid and new last vectors.
- `semantic_linear`: frozen Qwen3-Embedding-0.6B, full exact official prompt,
  last-token pooling and L2 normalization, then standardized logistic regression.
  This representation was trained for embedding; it is not an outcome-fine-tuned
  encoder. No text truncation or additional prompt instruction.
- `hybrid_linear`: concatenate standardized semantic and original solver vectors,
  with a fitted linear readout. Tests complementary predictive information.
- `last_reader`, `mean_reader`, `attention_reader`: fixed cached linear logit plus
  a learned residual. A shared 32-unit GELU projection reads standardized final
  vectors/token states. The output receives the last-position projection and a
  summary. The summary is respectively the last projection, a uniform mean of
  projected target-question tokens, or learned-query attention over them. Mean
  and attention see every token in the final question/options/answer-cue block,
  in its original official context. Relative position and question/options/cue
  role indicators accompany token vectors. No reference answer enters this block.
  All three models have almost identical parameter counts; attention adds one
  32-dimensional query. Residual output starts at zero, permitting epoch 0.
- Retain the exact domain/global constant, length, and TF-IDF controls where
  supported by the source heads. Unseen domains use the training global rate.

Each linear method selects C on equal-subject dev NLL using the same five-point
reference grid and 600/2100 sample scaling. Neural models use AdamW, fixed width,
learning rate and dropout; two weight-decay values, three fixed seeds, maximum
80 epochs, patience 12, gradient-norm clipping at 1.0. Select each seed's epoch by dev NLL, then choose one decay
per architecture by the three-seed mean dev loss. Average probabilities of the
three selected seeds. Report each seed as well as the ensemble. Select the overall
method among cached, semantic, hybrid, and the three readers by ensemble dev NLL,
with cached first for exact ties. Test outcomes never select a method.

## Fresh holdout and old diagnostics

An availability audit inspected local historical record hashes, both project data
volumes, and raw-question fields in older MMLU studies. Engineering has only two
unreserved stems. Before fitting, fix the eight fresh subject counts in protocol:
100 biology/business/economics/physics/psychology; 60 chemistry/computer science;
40 mathematics. These counts follow remaining availability and a bounded budget,
not outcomes. Exclude exact normalized stems from all tracked records/reservations,
including allocated but unused historical records. Reserve all 660 identities
before extracting features. Report this as tracked exact-stem disjointness, not
an exhaustive semantic duplicate or pretraining-contamination audit.

The primary suite is all eight fresh subjects, each weighted equally. Report
equal-subject NLL and subject-score MAE together. Report the 100 fresh covered-
subject questions and 560 fresh held-out-subject questions separately. The existing
600 covered and 512 biology/physics tests are exploratory regression suites.

Primary contrasts: semantic minus cached; attention minus last-reader; dev-selected
minus cached. Secondary contrasts: hybrid minus cached and mean, attention minus
mean. Report every candidate and every subject. Paired stratified question bootstrap
(2000 draws) conditions on fitted heads and the listed subjects. Training-seed
variation is separate. No subgroup-specific winner or test-driven rerun.

## Execution, cost, and integrity

Prepare inputs; extract both channels; fit and save every prediction; lock hashes;
only then generate new official answers. Reuse the pinned author implementation
and its exact prompt-backoff loop, temperature, stopping rule, maximum length,
answer extractor, and returned second-pass random-fallback labels. Capture and
replay the official RNG state. Keep every sampled question and all fallback labels.

At most two A100-80GB GPUs. Raw prompts, token arrays, responses and weights stay
on Modal. Local outputs contain source, hashes, aggregates and report figures.
Measure encoders on the same 64 training prompts, with warmed batch size 8 on the
same GPU type, excluding loading/tokenization. Report head component timings and
extraction costs separately. These are component costs, not end-to-end speedups.

Synthetic checks cover probability loss/ensembling, attention padding, single-token
equivalence, zero-residual preservation, and split masks. Extraction checks exact
official tokenization and numerical agreement with the old features. Verify fresh
predictions predate outcome generation, source/protocol hashes stay fixed, official
labels replay exactly, and old baseline aggregates match previous results.

Stop after this fixed comparison, publish figures and positive/negative findings.
Short-prefix prediction is a separate future experiment, not bundled into this run.
