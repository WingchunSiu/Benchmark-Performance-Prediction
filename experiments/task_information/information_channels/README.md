# Information channels for success prediction

This study follows the user's November 13 request for broader modeling and method
exploration. It compares a frozen solver summary, a separate semantic encoder,
their combination, and small readers of token-level solver states.

The target is the original Qwen3-1.7B official-policy outcome. Prediction uses zero
generated answer tokens. All candidates use the same 2,100 training labels and
180 development questions. Official questions, prompts, generation and scoring
are unchanged.

See [prospective design](DESIGN.md), [pinned configuration](protocol.json), and
[availability audit](availability.json). The fresh test has 660 questions in eight
subjects. Historical reservations and question stems constrain this sampling;
engineering has insufficient unused questions. Fresh and cached suites are reported
separately. Fresh subject subsets are not the full MMLU-Pro benchmark.

**Completed:** see [findings](FINDINGS.md) and [all results](RESULTS.md).
The original last-token linear head remains strongest overall: fresh NLL 0.6773,
subject-score MAE 9.59 pp. The token readers have similar loss; the semantic
encoder has much larger errors on held-out subjects. All 37 remote checks pass.
Post-fit attention diagnostics show nearly uniform weights across tokens.

## Data and execution

Raw records, prompts, token states, responses, labels and heads are on Modal volume
`cs467-public-outcomes-20261023`, under
`/runs/cs467-information-channels-20261113-v1`. The model cache is shared with
`cs467-self-success-cache`; the historical scaled-data volume is read only for
overlap checks. Local files contain code, hashes, aggregates, reports and figures.

The pipeline prepares identities, extracts features, fits heads, locks all
predictions, generates official outcomes, evaluates, and verifies. Each finished
stage is reusable. Use the pinned Python environment described in `remote.py`.

```sh
modal run --detach experiments/task_information/information_channels/remote.py
python3 experiments/task_information/information_channels/build_report.py
```

`--stage` can run one stage. Do not alter registered source files after prepare.
The report builder is separate from the registered training/evaluation source.

## Research questions

1. Does a semantic embedding predict the target better than its own last vector?
2. Do semantic and solver features provide complementary predictive value?
3. Does learned attention over target-question tokens improve on matched
   single-vector and uniform-pooling residual networks?
4. Does the development-selected method improve on fresh questions, including
   subjects without outcome-training labels?

The matched neural readers share width, optimizer, search budget and seeds.
The attention model adds only a 32-dimensional query. Differences in information
access are kept distinct from prediction compute. Component latency is measured
on the same 64 training prompts, warmed A100 execution, batch size eight.

The first extraction invocation was canceled by the remote service without a
specific cause in the available log; preparation was saved and the unchanged
pipeline was resumed. No outcomes or fitted head existed at that point. The logs
retain this operational event.

## Figures

The aggregate-only report builder exports PNG at 300 dpi, PDF and editable-text SVG.
It follows the locally installed `scientific-figure-making` skill.

- `information_channels`: paired contrasts, probability/score tradeoff, fresh versus
  cached suites, and warmed encoder component cost.
- `reader_comparison`: enlarged reader contrasts and all three seeds, with the
  fixed probability ensembles shown separately.
- `subject_errors`: every fresh subject's signed score bias and probability-loss
  difference relative to the retained linear predictor.
- `development_selection`: training-seed development curves and selected epochs.
- `method_diagram`: the distinct input channels and shared prediction target.

Question-bootstrap intervals condition on fitted heads and the listed subjects.
Training-seed results are reported separately. All candidates remain visible.
