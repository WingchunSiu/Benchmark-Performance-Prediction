# Results: low-rank nonlinear success readout

Head-only follow-up on cached official MMLU-Pro subset outcomes. Previously studied test questions are an exploratory regression comparison, not fresh confirmation.

The answering model, prompt, feature position, outcomes and scoring remain those of the pinned official source run. Only small residual heads are fitted. All raw arrays, labels and fitted weights stay on Modal. No new solver outcomes or GPUs.

## Macro comparison against the unchanged original linear head

Uniform mean paired changes over the four fixed solver/recipe conditions; negative is better. Primary seed 4671107. Shared question draws keep recipes and solvers paired. Intervals condition on fitted models.

| Added head | NLL change [95% interval] | Subject-score MAE change, pp [95% interval] |
|---|---:|---:|
| Linear correction | +0.0067 [+0.0026, +0.0110] | +0.6852 [+0.5655, +1.4204] |
| Matched MLP | +0.0048 [+0.0006, +0.0094] | +0.4172 [-0.2057, +1.2857] |
| Bilinear interactions | +0.0038 [+0.0006, +0.0071] | +0.2629 [-0.2583, +0.3751] |

Bilinear minus size-matched MLP: NLL -0.0009 [-0.0065, +0.0045]; score MAE -0.1543 pp [-1.2793, +0.4623].

## Full method table

| Solver | Recipe | Method | NLL | Brier | AUROC | Subject-score MAE, pp |
|---|---|---|---:|---:|---:|---:|
| qwen17 | math_only | Original linear | 0.7232 | 0.2589 | 0.594 | 11.22 |
| qwen17 | math_only | Train-rate constant | 0.6975 | 0.2522 | 0.500 | 7.81 |
| qwen17 | math_only | Length/counts | 0.7298 | 0.2676 | 0.489 | 14.10 |
| qwen17 | math_only | TF-IDF | 0.6977 | 0.2523 | 0.438 | 7.88 |
| qwen17 | math_only | Linear correction | 0.7235 | 0.2590 | 0.594 | 11.23 |
| qwen17 | math_only | Matched MLP | 0.7233 | 0.2590 | 0.593 | 11.23 |
| qwen17 | math_only | Bilinear interactions | 0.7384 | 0.2639 | 0.594 | 12.36 |
| qwen17 | mixed | Original linear | 0.6904 | 0.2485 | 0.623 | 9.98 |
| qwen17 | mixed | Train-rate constant | 0.7062 | 0.2565 | 0.500 | 8.29 |
| qwen17 | mixed | Length/counts | 0.8435 | 0.3110 | 0.477 | 22.64 |
| qwen17 | mixed | TF-IDF | 0.7164 | 0.2613 | 0.516 | 10.48 |
| qwen17 | mixed | Linear correction | 0.6911 | 0.2488 | 0.622 | 10.08 |
| qwen17 | mixed | Matched MLP | 0.6902 | 0.2484 | 0.623 | 10.02 |
| qwen17 | mixed | Bilinear interactions | 0.6902 | 0.2484 | 0.623 | 10.00 |
| qwen8 | math_only | Original linear | 0.5897 | 0.1992 | 0.604 | 3.16 |
| qwen8 | math_only | Train-rate constant | 0.6057 | 0.2055 | 0.500 | 7.71 |
| qwen8 | math_only | Length/counts | 0.6070 | 0.2056 | 0.547 | 8.28 |
| qwen8 | math_only | TF-IDF | 0.6057 | 0.2055 | 0.476 | 7.69 |
| qwen8 | math_only | Linear correction | 0.5970 | 0.2024 | 0.614 | 1.90 |
| qwen8 | math_only | Matched MLP | 0.6039 | 0.2050 | 0.610 | 3.16 |
| qwen8 | math_only | Bilinear interactions | 0.5901 | 0.1994 | 0.603 | 3.03 |
| qwen8 | mixed | Original linear | 0.5855 | 0.1981 | 0.652 | 10.10 |
| qwen8 | mixed | Train-rate constant | 0.6060 | 0.2073 | 0.500 | 8.79 |
| qwen8 | mixed | Length/counts | 0.6341 | 0.2209 | 0.567 | 15.20 |
| qwen8 | mixed | TF-IDF | 0.6083 | 0.2086 | 0.527 | 8.98 |
| qwen8 | mixed | Linear correction | 0.6041 | 0.2070 | 0.655 | 13.99 |
| qwen8 | mixed | Matched MLP | 0.5904 | 0.2006 | 0.657 | 11.72 |
| qwen8 | mixed | Bilinear interactions | 0.5855 | 0.1981 | 0.652 | 10.11 |

## Per-subject original and new forecasts

| Solver | Recipe | Subject | Actual (%) | Original linear (%) | Linear correction (%) | Matched MLP (%) | Bilinear (%) |
|---|---|---|---:|---:|---:|---:|---:|
| qwen17 | math_only | biology | 59.77 | 61.35 | 61.29 | 61.32 | 63.19 |
| qwen17 | math_only | physics | 44.14 | 65.00 | 65.08 | 65.05 | 65.45 |
| qwen17 | mixed | biology | 59.77 | 40.82 | 40.73 | 40.84 | 40.84 |
| qwen17 | mixed | physics | 44.14 | 45.17 | 45.27 | 45.25 | 45.22 |
| qwen8 | math_only | biology | 75.00 | 71.96 | 71.70 | 69.47 | 72.06 |
| qwen8 | math_only | physics | 69.92 | 73.20 | 70.43 | 69.13 | 73.05 |
| qwen8 | mixed | biology | 75.00 | 66.60 | 62.62 | 64.64 | 66.58 |
| qwen8 | mixed | physics | 69.92 | 58.13 | 54.33 | 56.85 | 58.12 |

## Development choices

Lambda minimizes mean best-positive-checkpoint dev NLL over the three fixed seeds. The primary prediction uses the predeclared first seed. All trial summaries are in fits.json.

| Solver | Recipe | Head | Parameters | Lambda | Primary best epoch | Primary dev NLL | Primary train NLL |
|---|---|---|---:|---:|---:|---:|---:|
| qwen17 | math_only | Linear correction | 65 | 0.01 | 1 | 0.6586 | 0.4711 |
| qwen17 | math_only | Matched MLP | 1057 | 0.01 | 1 | 0.6587 | 0.4716 |
| qwen17 | math_only | Bilinear interactions | 1032 | 0.1 | 27 | 0.6549 | 0.4115 |
| qwen17 | mixed | Linear correction | 65 | 0.1 | 2 | 0.6241 | 0.4966 |
| qwen17 | mixed | Matched MLP | 1057 | 0.1 | 1 | 0.6238 | 0.4976 |
| qwen17 | mixed | Bilinear interactions | 1032 | 0.1 | 1 | 0.6231 | 0.4975 |
| qwen8 | math_only | Linear correction | 65 | 0.1 | 129 | 0.6494 | 0.2654 |
| qwen8 | math_only | Matched MLP | 1057 | 0.1 | 50 | 0.6484 | 0.2409 |
| qwen8 | math_only | Bilinear interactions | 1032 | 0.1 | 6 | 0.6619 | 0.2709 |
| qwen8 | mixed | Linear correction | 65 | 0.01 | 19 | 0.6242 | 0.5058 |
| qwen8 | mixed | Matched MLP | 1057 | 0.1 | 21 | 0.6312 | 0.5009 |
| qwen8 | mixed | Bilinear interactions | 1032 | 0.01 | 1 | 0.6316 | 0.5294 |

## Training-seed stability

Mean and sample standard deviation over all three selected-lambda seeds; no best-seed selection.

| Solver | Recipe | Head | NLL mean ± SD | Score MAE mean ± SD, pp |
|---|---|---|---:|---:|
| qwen17 | math_only | Linear correction | 0.7238 ± 0.0005 | 11.22 ± 0.09 |
| qwen17 | math_only | Matched MLP | 0.7231 ± 0.0002 | 11.20 ± 0.03 |
| qwen17 | math_only | Bilinear interactions | 0.7282 ± 0.0089 | 11.61 ± 0.66 |
| qwen17 | mixed | Linear correction | 0.6908 ± 0.0003 | 10.06 ± 0.03 |
| qwen17 | mixed | Matched MLP | 0.6904 ± 0.0004 | 9.96 ± 0.09 |
| qwen17 | mixed | Bilinear interactions | 0.6903 ± 0.0002 | 10.00 ± 0.01 |
| qwen8 | math_only | Linear correction | 0.5973 ± 0.0003 | 1.85 ± 0.05 |
| qwen8 | math_only | Matched MLP | 0.5945 ± 0.0082 | 3.16 ± 0.02 |
| qwen8 | math_only | Bilinear interactions | 0.5898 ± 0.0002 | 3.12 ± 0.08 |
| qwen8 | mixed | Linear correction | 0.6046 ± 0.0019 | 14.07 ± 0.31 |
| qwen8 | mixed | Matched MLP | 0.5993 ± 0.0158 | 12.54 ± 2.25 |
| qwen8 | mixed | Bilinear interactions | 0.5894 ± 0.0057 | 10.22 ± 0.44 |

## Macro effects for every training seed

| Head | Seed | Macro NLL change vs original | Macro score MAE change, pp |
|---|---:|---:|---:|
| Linear correction | 4671107 | +0.0067 | +0.6852 |
| Linear correction | 4671108 | +0.0074 | +0.7255 |
| Linear correction | 4671109 | +0.0066 | +0.6386 |
| Matched MLP | 4671107 | +0.0048 | +0.4172 |
| Matched MLP | 4671108 | +0.0079 | +1.2120 |
| Matched MLP | 4671109 | +0.0012 | +0.1704 |
| Bilinear interactions | 4671107 | +0.0038 | +0.2629 |
| Bilinear interactions | 4671108 | +0.0026 | +0.1614 |
| Bilinear interactions | 4671109 | +0.0003 | -0.0608 |

## Runtime and integrity

Fitting pipeline elapsed per CPU worker: 1.7B 119.6s, 8B 127.3s, including projection and per-trial commits. These are CPU pipeline times, not solver runtimes or a complete billing estimate.

Verification: 133/133 checks pass. All original source baseline metrics are reproduced; source artifacts remain unchanged. Selected saved head checkpoints reproduce their predictions. Fitting reads only source-category labels, and all selection/prediction locks precede evaluation access to cached test labels.

The test outcomes already existed and informed the project direction. This is a complete bounded nonlinear comparison on the regression suite. Independent confirmation has not been run.
