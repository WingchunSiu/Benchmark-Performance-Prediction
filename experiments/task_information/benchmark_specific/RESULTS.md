# Benchmark-specific nonlinear success prediction

**Question:** does R-Drop improve a matched midterm-style MLP within each benchmark, and can LightGBM provide a useful nonlinear tabular alternative? Ordinary MLP and logistic regression are matched controls, not new research claims.

## Historical-overlap audit and scope

- V1 reached data registration only; no fitting, predictions or query scoring. Its global and legacy components were removed before V2 because global/mixed histories, IF target-only/cross/adaptation, ordinary MLPs, bilinear, MoE and token readers were already covered.
- V2 locked all 36 predictions before a post-lock scoring-container initialization error. V3 repeated the identical scientific protocol after that one scoring fix; no model, split, label, hyperparameter or metric condition changed.
- R-Drop appeared only in an old design note and had never been implemented or launched. LightGBM has not been run in this project; related XGBoost results in the literature use external embeddings rather than solver states.
- MMLU uses 2,015 train and 168 development outcomes. IFEval and IFBench each use 96/32, with three registered support orders. No target-model forward pass, answer generation or query-driven fitting.
- Methods: L2 logistic regression; LightGBM on train-fitted 64-component PCA features; 256-unit ReLU MLP; the same MLP with two dropout forwards and symmetric Bernoulli-KL consistency (R-Drop).
- Hyperparameters are selected only on seed-467 development outcomes per method and scope. Three final fits use the registered support orders/seeds. Query predictions are locked before outcomes are read.
- All query suites were previously inspected. This is regression/development evidence, not fresh confirmation.

## Development selection

| Scope | Method | Selected configuration | Development NLL |
|---|---|---|---:|
| mmlu | logistic | `{"C_reference": 0.0001}` | 0.6127 |
| mmlu | lightgbm | `{"min_child_samples": 20, "num_leaves": 7}` | 0.6000 |
| mmlu | mlp | `{"weight_decay": 0.01}` | 0.6297 |
| mmlu | rdrop_mlp | `{"alpha": 4.0, "weight_decay": 0.1}` | 0.6354 |
| ifeval | logistic | `{"C_reference": 1e-05}` | 0.6879 |
| ifeval | lightgbm | `{"min_child_samples": 50, "num_leaves": 7}` | 0.6873 |
| ifeval | mlp | `{"weight_decay": 0.1}` | 0.6793 |
| ifeval | rdrop_mlp | `{"alpha": 4.0, "weight_decay": 0.1}` | 0.6720 |
| ifbench | logistic | `{"C_reference": 1e-05}` | 0.5157 |
| ifbench | lightgbm | `{"min_child_samples": 50, "num_leaves": 7}` | 0.5310 |
| ifbench | mlp | `{"weight_decay": 0.1}` | 0.5772 |
| ifbench | rdrop_mlp | `{"alpha": 4.0, "weight_decay": 0.1}` | 0.5745 |

## Macro official-suite results

Each entry first averages group-macro NLL or score MAE over the five official suites per seed, then averages the three seeds. Lower is better.

| Method | Macro NLL | Macro score MAE (pp) |
|---|---:|---:|
| logistic | 0.6099 | 4.64 |
| lightgbm | 0.6201 | 5.16 |
| mlp | 0.6509 | 7.72 |
| rdrop_mlp | 0.6539 | 8.13 |

## Main findings

- **Logistic remains strongest overall:** 0.6099 macro NLL and 4.64 pp score MAE. LightGBM is the best nonlinear method by these registered aggregate metrics, but still trails logistic.
- **R-Drop does not improve the matched MLP overall:** macro NLL changes from 0.6509 to 0.6539 (+0.0030), and score MAE rises from 7.72 to 8.13 pp. Seed- and suite-specific wins and losses are mixed.

## MMLU-focused secondary aggregation

Added after the user selected MMLU-like suites as the final-report priority. This is a post-hoc reporting slice, not the registered five-suite candidate-selection rule.

| Method | MMLU macro NLL | MMLU macro score MAE (pp) | MMLU macro AUROC |
|---|---:|---:|---:|
| logistic | 0.6561 | 6.17 | 0.663 |
| lightgbm | 0.6726 | 6.97 | 0.630 |
| mlp | 0.6629 | 6.16 | 0.649 |
| rdrop_mlp | 0.6684 | 6.68 | 0.649 |

Under this MMLU-focused reporting slice, ordinary MLP is the best nonlinear method by NLL and essentially ties logistic on score MAE. R-Drop remains an unsuccessful consistency refinement on aggregate.

## Per-suite results

Cells are **NLL / group-macro AUROC / group score MAE (pp)**, averaged over three seeds. Lower NLL and MAE are better; higher AUROC is better.

| Method | Suite | Benchmark-specific result |
|---|---|---:|
| logistic | mmlu_covered | 0.629 / 0.698 / 1.82 |
| logistic | mmlu_subject_shift | 0.665 / 0.671 / 7.06 |
| logistic | mmlu_eight_subjects | 0.674 / 0.619 / 9.64 |
| logistic | ifeval_queries | 0.619 / 0.509 / 2.12 |
| logistic | ifbench_queries | 0.462 / 0.572 / 2.57 |
| lightgbm | mmlu_covered | 0.646 / 0.655 / 1.91 |
| lightgbm | mmlu_subject_shift | 0.687 / 0.610 / 7.56 |
| lightgbm | mmlu_eight_subjects | 0.685 / 0.625 / 11.43 |
| lightgbm | ifeval_queries | 0.617 / 0.500 / 2.18 |
| lightgbm | ifbench_queries | 0.466 / 0.500 / 2.70 |
| mlp | mmlu_covered | 0.638 / 0.690 / 4.32 |
| mlp | mmlu_subject_shift | 0.663 / 0.647 / 5.34 |
| mlp | mmlu_eight_subjects | 0.687 / 0.609 / 8.81 |
| mlp | ifeval_queries | 0.697 / 0.520 / 11.02 |
| mlp | ifbench_queries | 0.569 / 0.644 / 9.08 |
| rdrop_mlp | mmlu_covered | 0.635 / 0.690 / 3.70 |
| rdrop_mlp | mmlu_subject_shift | 0.669 / 0.645 / 6.16 |
| rdrop_mlp | mmlu_eight_subjects | 0.701 / 0.613 / 10.19 |
| rdrop_mlp | ifeval_queries | 0.698 / 0.519 / 10.93 |
| rdrop_mlp | ifbench_queries | 0.567 / 0.642 / 9.66 |

## Prediction diagnostics

| Method | Suite | Prediction std by seed | Exact unique predictions by seed |
|---|---|---|---|
| lightgbm | ifeval_queries | 0.0000, 0.0000, 0.0000 | 1, 1, 1 |
| lightgbm | ifbench_queries | 0.0000, 0.0000, 0.0000 | 1, 1, 1 |
| mlp | ifeval_queries | 0.1286, 0.2015, 0.1139 | 413, 413, 413 |
| mlp | ifbench_queries | 0.1913, 0.2757, 0.2360 | 172, 172, 172 |
| rdrop_mlp | ifeval_queries | 0.1341, 0.2030, 0.1148 | 413, 413, 413 |
| rdrop_mlp | ifbench_queries | 0.1937, 0.2635, 0.2439 | 172, 172, 172 |

LightGBM collapses to a constant on both instruction suites for every seed. Its instruction-suite NLL and score estimates therefore come from an average-rate forecast, not per-question discrimination. It does not collapse on the three MMLU suites.


## R-Drop refinement

R-Drop changes macro NLL from **0.6509** to **0.6539** (difference +0.0030). Per-suite and per-seed bootstrap intervals are retained in `results.json`.

## Development candidate and interpretation

The nonlinear candidate with the lowest macro official-suite NLL is **lightgbm** (NLL 0.6201, score MAE 5.16 pp). The logistic reference is 0.6099. This selection uses previously inspected regression suites and is not prospective confirmation. The NLL-based LightGBM candidate must be presented with its constant-instruction-prediction limitation, not as a validated universal per-question ranker.

- R-Drop changes training consistency, not the available information. LightGBM tests nonlinear interactions in compressed features. Neither can create missing model-specific signal.
- Every seed, group metric, refinement interval and development trial is preserved in the aggregate artifacts. The nonlinear candidate need not beat logistic regression.

## Reproduction

```sh
bash experiments/task_information/benchmark_specific/run.sh
```

[Protocol](protocol.json) · [Development fits](fit.json) · [Aggregate results](results.json) · [Prediction diagnostics](diagnostics.json) · [Verification](verification.json)
