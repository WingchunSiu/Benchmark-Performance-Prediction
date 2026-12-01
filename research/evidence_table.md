# Historical baseline comparison

**Historical snapshot:** these rows cover the early public/custom protocols and official-coverage batch. Later source-transfer, readout-alignment, MoE and code studies are listed in the [evidence inventory](inventory.md); current findings and decisions are in [RESEARCH_NOTES.md](../RESEARCH_NOTES.md). This table is not the current project overview.

Best observed simple baseline per row and metric, a retrospective comparison envelope, not a deployed selector.
Within each row the predictor and baselines use the same labels and test membership. Point comparisons only. Distinct protocols and reused data are not pooled. Recipes share test outcomes.

| Setting | Head NLL | Best simple NLL | Head score MAE (pp) | Best simple score MAE (pp) |
|---|---:|---:|---:|---:|
| Historical public MMLU + TriviaQA | 0.4837 | 0.5564 | — | — |
| Historical fixed 8B: four-group suite | 0.3533 | 0.4154 | 2.82 | 6.73 |
| Historical SWE: new-task CV (50 tasks) | 0.7680 | 0.7030 | — | — |
| Official MMLU-Pro: 1.7B / math-only | 0.7232 | 0.6975 | 11.22 | 7.81 |
| Official MMLU-Pro: 1.7B / mixed | 0.6904 | 0.7062 | 9.98 | 8.29 |
| Official MMLU-Pro: 8B / math-only | 0.5897 | 0.6057 | 3.16 | 7.69 |
| Official MMLU-Pro: 8B / mixed | 0.5855 | 0.6060 | 10.10 | 8.79 |

The historical public and SWE rows do not report the same macro subject-score MAE metric. SWE per-task frequency MAE is a different target and is not substituted for it.

## Sources

- Historical public MMLU + TriviaQA: [experiments/history/public_outcomes/latest_metrics.json](../experiments/history/public_outcomes/latest_metrics.json); NLL comparator: tfidf.
- Historical fixed 8B: four-group suite: [experiments/controlled_math/four_group_eval/evaluate.json](../experiments/controlled_math/four_group_eval/evaluate.json); NLL comparator: length.
- Historical SWE: new-task CV (50 tasks): [experiments/history/swe_prediction/RESULTS.md](../experiments/history/swe_prediction/RESULTS.md); NLL comparator: Question-text TF-IDF.
- Official MMLU-Pro: 1.7B / math-only: [experiments/coverage_readouts/official_coverage/evaluation.json](../experiments/coverage_readouts/official_coverage/evaluation.json); NLL comparator: math_only__training_constant.
- Official MMLU-Pro: 1.7B / mixed: [experiments/coverage_readouts/official_coverage/evaluation.json](../experiments/coverage_readouts/official_coverage/evaluation.json); NLL comparator: mixed__training_constant.
- Official MMLU-Pro: 8B / math-only: [experiments/coverage_readouts/official_coverage/evaluation.json](../experiments/coverage_readouts/official_coverage/evaluation.json); NLL comparator: math_only__tfidf.
- Official MMLU-Pro: 8B / mixed: [experiments/coverage_readouts/official_coverage/evaluation.json](../experiments/coverage_readouts/official_coverage/evaluation.json); NLL comparator: mixed__training_constant.
