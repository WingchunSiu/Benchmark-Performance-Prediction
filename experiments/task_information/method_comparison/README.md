# Behavior forecasting: method breadth and adaptation

Completed November 19, 2026. This exploratory study reuses the unchanged Qwen3-1.7B official IFEval and IFBench outcomes. It compares statistical learners, instance memory, a trainable prompt-only encoder and a pretrained in-context tabular learner. No API-based LLM judge or new solver rollout.

The established mathematics and knowledge evaluations remain core project evidence. The new candidates in this study have only been compared on IFEval/IFBench, and have not yet been evaluated on the retained MMLU-Pro and historical mathematics suites. These behavior-specific results inform candidate selection; an overall method comparison must also include the established evaluations.

## Fixed comparison

An identity-only shuffle reserves 128 support questions in each benchmark. All remaining questions are fixed queries: 413 IFEval and 172 IFBench. Three support orders give nested budgets of 8, 32 and 128 labels. Query labels are excluded from fitting and checkpoint selection. The source benchmark populations were previously scored and inspected; this is retrospective method exploration, not fresh confirmation. Scores below describe the fixed query subsets, not new full-benchmark scores.

- **Target only:** fit on N target-benchmark support outcomes.
- **Cross benchmark:** fit on all 128 other-benchmark support outcomes, with zero target labels.
- **Adapt:** statistical methods use the 128 other-benchmark + N target records. The text reader initializes from the other-benchmark adapter and then fine-tunes on N target records. These are different adaptation algorithms.
- **Historical reference:** old head has the previous 2,100 MMLU-Pro labels. Its offset uses N target support labels. This training history differs from the new 128-source-label methods.

## Results

Numbers average three separate support orders/training seeds. The displayed spread in figures is the minimum–maximum across those runs, not a confidence interval. Paired question-bootstrap intervals for each individual run are retained in [evaluate.json](evaluate.json); they condition on that support set/model. At 128 labels all support orders contain the same identities: deterministic methods are identical up to numerical tolerance, not three independent support samples. Smaller budgets use different subsets; neural initialization and training randomness vary at every budget.

### Transfer with no target labels

| Method | IFEval NLL | IFBench NLL | IFEval AUROC | IFBench AUROC | IFEval score error (pp) | IFBench score error (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Support rate | 1.2186 | 1.0601 | 0.500 | 0.500 | 50.50 | 52.71 |
| Old MMLU-Pro head | 0.7011 | 1.4890 | 0.515 | 0.445 | 14.17 | 63.05 |
| Solver linear | 1.3621 | 1.6184 | 0.614 | 0.485 | 49.77 | 61.25 |
| Solver kNN | 1.3477 | 1.1803 | 0.585 | 0.494 | 51.75 | 52.11 |
| Solver RBF kernel | 1.1545 | 1.1441 | 0.617 | 0.485 | 47.79 | 53.55 |
| Frozen text linear | 1.5295 | 1.3915 | 0.544 | 0.539 | 54.80 | 56.07 |
| Frozen text kNN | 1.6666 | 0.9308 | 0.558 | 0.435 | 57.63 | 40.95 |
| Frozen text RBF | 1.3353 | 1.1401 | 0.568 | 0.500 | 52.94 | 53.62 |
| Trained text reader | 2.0198 | 1.9349 | 0.542 | 0.472 | 61.48 | 68.81 |
| Projected solver linear | 1.1662 | 1.1782 | 0.542 | 0.540 | 48.14 | 56.57 |
| TabICL (projected solver) | 1.1004 | 1.1437 | 0.538 | 0.539 | 44.28 | 55.31 |
| Type prior (individual labels) (extra information) | 1.6807 | 0.9828 | 0.660 | 0.588 | 57.78 | 49.67 |

### Within-benchmark, 128 target labels

| Method | IFEval NLL | IFBench NLL | IFEval AUROC | IFBench AUROC | IFEval score error (pp) | IFBench score error (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Support rate | 0.6152 | 0.4636 | 0.500 | 0.500 | 0.66 | 1.55 |
| Old MMLU-Pro head | 0.7011 | 1.4890 | 0.515 | 0.445 | 14.17 | 63.05 |
| Old head + offset | 0.6368 | 0.4982 | 0.515 | 0.445 | 0.46 | 1.08 |
| Solver linear | 0.7240 | 0.4860 | 0.553 | 0.647 | 5.22 | 2.17 |
| Solver kNN | 0.6450 | 0.4949 | 0.527 | 0.546 | 1.37 | 2.89 |
| Solver RBF kernel | 0.6343 | 0.4498 | 0.537 | 0.624 | 1.24 | 0.70 |
| Frozen text linear | 0.6944 | 0.4199 | 0.566 | 0.697 | 1.88 | 1.36 |
| Frozen text kNN | 0.6661 | 0.4709 | 0.523 | 0.606 | 4.83 | 3.24 |
| Frozen text RBF | 0.6497 | 0.4275 | 0.537 | 0.673 | 2.20 | 0.34 |
| Trained text reader | 0.8552 | 0.5313 | 0.508 | 0.602 | 11.69 | 8.21 |
| Projected solver linear | 0.6171 | 0.4555 | 0.541 | 0.558 | 1.47 | 1.20 |
| TabICL (projected solver) | 0.6207 | 0.4450 | 0.568 | 0.632 | 2.59 | 3.09 |
| Type prior (individual labels) (extra information) | 0.5571 | 0.3804 | 0.706 | 0.774 | 1.47 | 1.79 |

### Other-benchmark history + 128 target labels

| Method | IFEval NLL | IFBench NLL | IFEval AUROC | IFBench AUROC | IFEval score error (pp) | IFBench score error (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Support rate | 0.7418 | 0.6279 | 0.500 | 0.500 | 24.94 | 27.11 |
| Old MMLU-Pro head | 0.7011 | 1.4890 | 0.515 | 0.445 | 14.17 | 63.05 |
| Old head + offset | 0.6368 | 0.4982 | 0.515 | 0.445 | 0.46 | 1.08 |
| Solver linear | 0.7397 | 0.5416 | 0.532 | 0.641 | 9.38 | 10.50 |
| Solver kNN | 0.7344 | 0.4949 | 0.485 | 0.638 | 15.45 | 11.64 |
| Solver RBF kernel | 0.6806 | 0.5051 | 0.524 | 0.640 | 12.70 | 13.94 |
| Frozen text linear | 0.6917 | 0.4924 | 0.555 | 0.645 | 13.11 | 11.98 |
| Frozen text kNN | 0.7153 | 0.5572 | 0.498 | 0.484 | 14.82 | 13.27 |
| Frozen text RBF | 0.6776 | 0.4974 | 0.549 | 0.635 | 13.54 | 13.74 |
| Trained text reader | 0.6858 | 0.5128 | 0.544 | 0.653 | 7.34 | 5.79 |
| Projected solver linear | 0.6920 | 0.5584 | 0.522 | 0.624 | 18.57 | 21.37 |
| TabICL (projected solver) | 0.6770 | 0.5088 | 0.541 | 0.666 | 9.63 | 14.72 |
| Type prior (individual labels) (extra information) | 0.5783 | 0.4464 | 0.700 | 0.755 | 8.51 | 13.57 |

## Post-result follow-up diagnostics

The first-stage results motivated these fixed follow-ups. Their source/configuration were recorded before their predictions were fit; they reuse the same already-inspected query suite and are exploratory. All first-stage outputs remain unchanged. Full results are in [followup_evaluate.json](followup_evaluate.json).

- Word and character TF-IDF test whether cheap lexical requirements explain gains from a text representation.
- The noisy-AND constraint model uses only the original whole-prompt 0/1 supervision. It still receives public instruction IDs as extra input. Its output is the product of learned per-constraint probabilities, fitted with Bernoulli likelihood and a Gaussian prior.
- Centered kernels subtract each benchmark's own support-rate estimate from its training outcomes, learn residuals on the mixed history, and restore the target benchmark's support rate at prediction.

| Follow-up, 128 target labels | IFEval NLL | IFBench NLL | IFEval AUROC | IFBench AUROC |
|---|---:|---:|---:|---:|
| Word TF-IDF (follow-up) | 0.6464 | 0.3870 | 0.545 | 0.756 |
| Character TF-IDF (follow-up) | 0.6395 | 0.3967 | 0.548 | 0.734 |
| Type prior (binary labels) | 0.5755 | 0.4118 | 0.690 | 0.762 |

| 128 source + 32 target, kernel variant | IFEval NLL | IFBench NLL | IFEval AUROC | IFBench AUROC |
|---|---:|---:|---:|---:|
| solver, uncentered mixed history | 0.8299 | 0.6627 | 0.524 | 0.590 |
| solver, per-benchmark centered | 0.6241 | 0.5155 | 0.556 | 0.527 |
| text, uncentered mixed history | 0.8224 | 0.6572 | 0.543 | 0.581 |
| text, per-benchmark centered | 0.6291 | 0.4972 | 0.545 | 0.568 |

### Conditional uncertainty for selected diagnostics

The read-only audit reproduces all 714 original/follow-up prediction vectors and adds 2,000 paired question-bootstrap intervals, conditional on the frozen support set and model. Values below use seed 467; at 128 labels these statistical models are invariant to support order. No additional fitting or model selection.

| Benchmark / method | NLL change from target support rate | 95% interval | AUROC | AUROC 95% interval |
|---|---:|---|---:|---|
| ifeval / Word TF-IDF (follow-up) | +0.0312 | [-0.0007, +0.0632] | 0.545 | [0.483, 0.607] |
| ifeval / Type prior (binary labels) | -0.0397 | [-0.0807, +0.0013] | 0.690 | [0.635, 0.746] |
| ifeval / Type prior (individual labels) | -0.0581 | [-0.0895, -0.0267] | 0.706 | [0.652, 0.760] |
| ifbench / Word TF-IDF (follow-up) | -0.0767 | [-0.1290, -0.0214] | 0.756 | [0.650, 0.854] |
| ifbench / Type prior (binary labels) | -0.0519 | [-0.1239, +0.0201] | 0.762 | [0.656, 0.857] |
| ifbench / Type prior (individual labels) | -0.0832 | [-0.1409, -0.0235] | 0.774 | [0.664, 0.873] |

### Measured findings

1. A label-free transfer of these fitted mappings across IFEval/IFBench retains large probability errors. Some directions retain relative ranking, but a common probability scale does not transfer reliably.
2. A small target support set changes score estimation substantially. At 32 labels, the simple target-rate baseline already has mean score errors 3.33/5.80 pp; ranking remains method-dependent.
3. On IFBench with 128 labels, prompt-only word TF-IDF reaches AUROC 0.756 and NLL 0.3870, versus frozen ModernBERT linear 0.697/0.4199 and the task-trained LoRA reader 0.602/0.5313. IFEval does not show the same lexical gain. This advantage is specific to the tested behavior/data split.
4. Constraint-ID-only models achieve AUROC 0.690/0.762 with whole-prompt binary supervision, but omit the task text, its content and concrete constraint parameters. They are category-prior baselines for these suites, not candidates for general task prediction. The earlier interpretation promoting this result into the main modeling direction is withdrawn. General-task candidates must use the actual task content/requirements and target-model evidence.
5. Conditioning the historical baseline on its benchmark sharply reduces mixed-history probability bias; ranking improves less uniformly. Extra records need their source context preserved.
6. Full task-driven text adaptation, nearest-neighbor retrieval and TabICL are measured alternatives, with no consistent whole-suite winner over the simple controls in this fixed study.

## What differs from earlier experiments

The earlier nonlinear studies changed the readout of frozen solver states on MMLU-Pro. Here the behavior and label-coverage settings change. kNN and RBF kernels use local historical outcomes; TabICL applies its synthetic-pretraining prior to the support-to-query mapping. Its matched linear control receives the same 64-dimensional label-independent solver projection. Frozen text controls and the trainable reader use the same ModernBERT backbone and full original user text. The reader updates LoRA and a scalar head with binary outcome BCE, giving task-driven feature learning rather than only a fixed semantic embedding.

The constraint diagnostic additionally sees public instruction IDs and individual official checker outcomes on support records. It estimates smoothed per-constraint pass rates and multiplies them to predict the official all-constraints pass event. This uses extra metadata and supervision and assumes independence; it is reported separately from the prompt-only/solver-state comparison.

## Reproduction and cost

The frozen encoder has 149,014,272 parameters. LoRA + scalar head trains 1,149,697 parameters. Warm frozen-text component time is 1.221 ms/question on the fixed 64 support prompts, A100, batch 16. This excludes loading/tokenization/network and is not an end-to-end cost comparison with other solvers.

The fixed recipe uses rank-8 LoRA on attention Wqkv/Wo, eight epochs, AdamW lr=2e-4, weight decay=0.01, batch 16 and norm clipping=1. There is no test-guided epoch/seed/hyperparameter selection. All configurations and checkpoint revisions are in [protocol.json](protocol.json).

All 12 final checks pass; 540 prediction vectors have reproduced metrics. The follow-up adds 4 integrity checks and the read-only audit passes 6 checks. Maximum metric replay difference across CPU hosts is 9e-09, within the 1e-7 tolerance for FP32 probability arrays. Original probabilities and results are preserved. Raw records, arrays, original labels and all model weights stay on Modal volume `cs467-public-outcomes-20261023`, run `/runs/cs467-behavior-methods-20261119-v1`. Only aggregates, code and figures are local.

```sh
modal run --detach experiments/task_information/method_comparison/remote.py
modal run --detach experiments/task_information/method_comparison/followup.py
modal run --detach experiments/task_information/method_comparison/audit.py
python3 experiments/task_information/method_comparison/build_report.py
```

One initial follow-up container could not import the sibling remote module; its import path was fixed before that follow-up registered data or fit predictions.

## Research connections

- [RouteLLM](https://arxiv.org/abs/2406.18665): small trained text classifiers and model–query interactions; its preference/routing labels differ from our official binary correctness labels.
- [ADeLe](https://pmc.ncbi.nlm.nih.gov/articles/PMC13043289/): models task demands and system abilities, and evaluates held-out task/benchmark prediction. It motivates testing requirements-aware features; we do not reproduce its 18-rubric annotation pipeline.
- [Contextual multidimensional IRT](https://arxiv.org/abs/2608.22295): question context plus model capability profiles; reports cross-scenario prediction as an unresolved limitation. Its multi-model setting differs from this fixed-solver study.
- [TabICLv2](https://github.com/soda-inria/tabicl): pretrained classification from labeled support context; we test the released checkpoint on projected solver features, with no language generation.

## Figures

![Learning curves](figures/sample_efficiency.png)

![Transfer comparison](figures/transfer_methods.png)

![Extra-information diagnostic](figures/constraint_diagnostic.png)

![Representations compared](figures/representation_comparison.png)
