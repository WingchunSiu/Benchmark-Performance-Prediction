# Active benchmark evaluation with a fixed predictor

**Question:** at a fixed number of observed target-model outcomes, can prediction-assisted sampling estimate a complete finite benchmark score more accurately than ordinary random sampling? The new comparison is two-stage adaptive allocation; residual correction itself was already tested in the [October pilot](../../history/evaluation_efficiency/REPORT.md).

## Fixed design

- Reused locked Qwen3-1.7B predictions and saved official outcomes. No predictor fitting, new answer generation or GPU work. All suites are previously inspected regression evidence.
- Five official suites contain 172–660 questions; the 800-question legacy custom-protocol suite is secondary. Budgets are 16/32/64/128 observed outcomes, with 32/64 primary and 5,000 shared sampling repetitions per cell.
- Three predictor settings: source-only solver linear, mixed-support solver linear and mixed-support full-task TF-IDF. Mixed settings report three existing fits separately before averaging summaries.
- Five estimators: random raw, random corrected, prediction-stratified raw, stratified corrected and two-stage adaptive corrected. The adaptive estimator uses half the budget for pilot allocation and half for residual-variance Neyman allocation, with fixed 0.5/0.5 stage weights.
- Primary contrast: adaptive versus fixed stratified corrected RMSE. Replay Monte Carlo intervals quantify simulation error only. This pilot does not validate confidence intervals or net token/GPU savings.

## Macro official-suite RMSE

Values are percentage points; lower is better. Each official suite has equal weight in the macro mean.

| Predictor | Labels | Random raw | Random corrected | Stratified raw | Stratified corrected | Adaptive corrected |
|---|---:|---:|---:|---:|---:|---:|
| solver_mmlu | 16 | 11.420 | 11.204 | 11.239 | 11.167 | 12.295 |
| solver_mmlu | 32 | 7.945 | 7.779 | 7.741 | 7.690 | 7.827 |
| solver_mmlu | 64 | 5.333 | 5.217 | 5.196 | 5.164 | 5.252 |
| solver_mmlu | 128 | 3.390 | 3.309 | 3.269 | 3.249 | 3.253 |
| solver_mixed | 16 | 11.473 | 11.583 | 11.394 | 11.386 | 12.373 |
| solver_mixed | 32 | 7.935 | 8.021 | 7.823 | 7.820 | 7.962 |
| solver_mixed | 64 | 5.343 | 5.383 | 5.251 | 5.248 | 5.300 |
| solver_mixed | 128 | 3.353 | 3.372 | 3.281 | 3.279 | 3.308 |
| tfidf_mixed | 16 | 11.432 | 11.429 | 11.409 | 11.392 | 12.354 |
| tfidf_mixed | 32 | 7.918 | 7.916 | 7.816 | 7.801 | 7.973 |
| tfidf_mixed | 64 | 5.314 | 5.326 | 5.287 | 5.281 | 5.291 |
| tfidf_mixed | 128 | 3.382 | 3.398 | 3.305 | 3.305 | 3.319 |

## Main findings

- **The registered adaptive gate fails for every predictor.** At 32/64 labels, adaptive allocation changes macro RMSE by −2.2% to −0.2% relative to fixed stratified correction; every change is a regression.
- **Small pilots are actively harmful here.** At 16 labels, adaptive RMSE is 8.4%–10.1% worse than fixed stratified correction. Differences become small at 128 labels, but there is no adaptive benefit to justify the extra stage.
- **The nonadaptive predictor benefit is modest.** Fixed stratified correction improves over random raw by at most 3.2% relative RMSE at the primary budgets. Some mixed-predictor random-correction cells are worse than random raw. At 32/64 labels, macro RMSE remains roughly 8/5 percentage points.
- The result does not support expanding this allocation rule. It also does not establish that every possible prediction-assisted estimator is useless; it shows that the registered predictor-assisted gains are too small and the adaptive stage unhelpful on these retained suites.

## Primary-budget results by suite

Values average RMSE over the registered predictor fits. “Adaptive gain” is the RMSE reduction from fixed stratified corrected to adaptive corrected; negative values are regressions.

| Predictor | Labels | Suite | N | Sampled | Random raw | Stratified corrected | Adaptive corrected | Adaptive gain |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| solver_mmlu | 32 | mmlu_covered | 600 | 5.3% | 8.498 | 7.885 | 8.078 | -2.4% |
| solver_mmlu | 32 | mmlu_subject_shift | 512 | 6.2% | 8.466 | 8.264 | 8.338 | -0.9% |
| solver_mmlu | 32 | mmlu_eight_subjects | 660 | 4.8% | 8.756 | 8.414 | 8.492 | -0.9% |
| solver_mmlu | 32 | ifeval_queries | 413 | 7.7% | 7.953 | 7.941 | 8.122 | -2.3% |
| solver_mmlu | 32 | ifbench_queries | 172 | 18.6% | 6.050 | 5.947 | 6.106 | -2.7% |
| solver_mmlu | 64 | mmlu_covered | 600 | 10.7% | 5.959 | 5.459 | 5.446 | +0.2% |
| solver_mmlu | 64 | mmlu_subject_shift | 512 | 12.5% | 5.873 | 5.653 | 5.665 | -0.2% |
| solver_mmlu | 64 | mmlu_eight_subjects | 660 | 9.7% | 5.901 | 5.797 | 5.849 | -0.9% |
| solver_mmlu | 64 | ifeval_queries | 413 | 15.5% | 5.227 | 5.286 | 5.485 | -3.8% |
| solver_mmlu | 64 | ifbench_queries | 172 | 37.2% | 3.703 | 3.626 | 3.814 | -5.2% |
| solver_mixed | 32 | mmlu_covered | 600 | 5.3% | 8.538 | 8.078 | 8.224 | -1.8% |
| solver_mixed | 32 | mmlu_subject_shift | 512 | 6.2% | 8.574 | 8.419 | 8.553 | -1.6% |
| solver_mixed | 32 | mmlu_eight_subjects | 660 | 4.8% | 8.681 | 8.403 | 8.475 | -0.9% |
| solver_mixed | 32 | ifeval_queries | 413 | 7.7% | 7.808 | 8.124 | 8.398 | -3.4% |
| solver_mixed | 32 | ifbench_queries | 172 | 18.6% | 6.072 | 6.080 | 6.161 | -1.3% |
| solver_mixed | 64 | mmlu_covered | 600 | 10.7% | 5.844 | 5.566 | 5.547 | +0.3% |
| solver_mixed | 64 | mmlu_subject_shift | 512 | 12.5% | 5.854 | 5.714 | 5.780 | -1.2% |
| solver_mixed | 64 | mmlu_eight_subjects | 660 | 9.7% | 5.919 | 5.794 | 5.763 | +0.5% |
| solver_mixed | 64 | ifeval_queries | 413 | 15.5% | 5.326 | 5.394 | 5.514 | -2.2% |
| solver_mixed | 64 | ifbench_queries | 172 | 37.2% | 3.774 | 3.771 | 3.893 | -3.2% |
| tfidf_mixed | 32 | mmlu_covered | 600 | 5.3% | 8.584 | 8.498 | 8.726 | -2.7% |
| tfidf_mixed | 32 | mmlu_subject_shift | 512 | 6.2% | 8.492 | 8.392 | 8.661 | -3.2% |
| tfidf_mixed | 32 | mmlu_eight_subjects | 660 | 4.8% | 8.646 | 8.657 | 8.801 | -1.7% |
| tfidf_mixed | 32 | ifeval_queries | 413 | 7.7% | 7.821 | 8.058 | 8.206 | -1.8% |
| tfidf_mixed | 32 | ifbench_queries | 172 | 18.6% | 6.049 | 5.400 | 5.469 | -1.3% |
| tfidf_mixed | 64 | mmlu_covered | 600 | 10.7% | 5.851 | 5.883 | 5.823 | +1.0% |
| tfidf_mixed | 64 | mmlu_subject_shift | 512 | 12.5% | 5.836 | 5.861 | 5.866 | -0.1% |
| tfidf_mixed | 64 | mmlu_eight_subjects | 660 | 9.7% | 5.908 | 6.010 | 6.041 | -0.5% |
| tfidf_mixed | 64 | ifeval_queries | 413 | 15.5% | 5.249 | 5.274 | 5.361 | -1.6% |
| tfidf_mixed | 64 | ifbench_queries | 172 | 37.2% | 3.727 | 3.377 | 3.365 | +0.3% |

## Registered gate

| Predictor | RMSE reduction at 32 | RMSE reduction at 64 | Adaptive no worse than random | Gate |
|---|---:|---:|---|---|
| solver_mmlu | -1.8% | -1.7% | [True, True] | fail |
| solver_mixed | -1.8% | -1.0% | [False, True] | fail |
| tfidf_mixed | -2.2% | -0.2% | [False, True] | fail |

**Overall registered gate: FAIL** (requires at least two predictor settings to pass).

The registered improvement threshold was not met. Do not sweep strata, shrinkage, stage weights, heads or allocation variants on these same query outcomes. Preserve the complete replay and treat adaptive allocation as unvalidated.

## Related methods and novelty boundary

- [Stratified Prediction-Powered Inference](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c9fcd02e6445c7dfbad6986abee53d0d-Abstract.html) already combines predictions, stratification, sampled labels and valid inference.
- [TS–Neyman](https://arxiv.org/html/2606.08418v1) already studies adaptive residual-variance allocation for model evaluation and reports that two-stage plug-in rules can be brittle under sparse pilots. Our fixed-stage estimator is a conservative registered comparison, not a claim to invent adaptive stratified estimation.
- The research value here is therefore limited to whether solver-specific prefill predictions provide useful strata/residuals for capability evaluation on these task sources and budgets.

## Interpretation boundaries

- Random and stratified correction can tolerate systematic probability bias, but useful variance reduction still depends on residual variation. A weak predictor is not guaranteed to beat ordinary sampling.
- Each replay estimates the mean of a fixed saved outcome vector. It does not measure new-rollout randomness, pass@K, benchmark-population generalization or fresh confirmation.
- Label-count efficiency is not token efficiency. Full-prompt prefill is still required for every question, and adaptive sampling can select responses with different lengths.
- The legacy suite and budgets 16/128 are retained in `results.json` as secondary size and protocol checks; no pooled score is formed across official and custom protocols.

## Reproduction

```sh
bash experiments/task_information/active_evaluation/run.sh
```

[Protocol](protocol.json) · [Aggregate results](results.json) · [Verification](verification.json)
