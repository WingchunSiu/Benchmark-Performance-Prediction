# Domain-partitioned expert readouts

User-requested follow-up, November 7, 2026. See the fixed [design](DESIGN.md)
and [protocol](protocol.json). Execution is complete: retain the original pooled
linear head. See [findings](FINDINGS.md) and [complete results](RESULTS.md).

Each expert is a full-vector logistic success predictor trained only on its own
domain's 200 questions. The three domains are mathematics, chemistry and
engineering. The pooled baseline uses their identical 600-question union.
All use the exact original standardization fitted on the unlabeled 1,000-question
training union. There is no new backbone training or feature projection.

The learned gate is a domain classifier on the same prefill vector. It combines
the experts' success probabilities. A hard route uses official category metadata.
Controls include a shared linear direction with domain offsets and per-domain
training-rate constants, plus the unchanged pooled/length/TF-IDF baselines.

The training/development cache is complete. Missing test data are filled with
200 new official-protocol questions per domain, answered by both solvers: 600 new
question identities, 1,200 outcomes. Both solvers' predictors and forecasts are
frozen before any of these new outcomes are generated. The old biology/physics
test is a separately labeled cached subject-shift diagnostic.

## Reproduction

```sh
modal run cs467/project/experiments/coverage_readouts/domain_experts/remote.py --stage audit
modal run cs467/project/experiments/coverage_readouts/domain_experts/remote.py --stage pipeline
modal run cs467/project/experiments/coverage_readouts/domain_experts/baseline_intervals.py
python cs467/project/experiments/coverage_readouts/domain_experts/build_report.py
```

Requires access to the existing source/cache Modal volumes. The audit is CPU only.
The full pipeline uses no more than two A100-80GB GPUs. All raw records, prompts,
features, answers, prediction vectors and heads remain on Modal. Local exports
are only aggregates, configuration, code and figures.

- Output: `/runs/cs467-domain-experts-20261107-v1`
- Source: `/runs/cs467-official-coverage-20261107-v1`
- Data volume: `cs467-public-outcomes-20261023`
- Model cache volume: `cs467-self-success-cache`
- [Modal application](https://modal.com/apps/michaelxiao1219/main/ap-Z72eiA4zHoT9sHPUAERCYB)

`official_io.py` is an exact, hash-checked copy of the source-run implementation.
The official author code is pinned and retained unchanged in `official/`.
`prepare.json` records sampled-set and code hashes, `freeze.json` records the
global prediction barrier, and `solvers.json` records development choices and
official generation aggregates. `evaluation.json`/`verification.json` and the
generated tables/figures are written only after the full comparison completes.

The primary experiment passes 73 verification checks and five synthetic checks.
The report script passes 21 aggregate checks and creates five PNG/PDF figure pairs.
`baseline_intervals.py` is an additional CPU-only analysis of the same saved
predictions against all four simple controls, performed after primary evaluation;
it changes no model, prediction, sample or label. The registered experiment code
remains byte-for-byte unchanged.
