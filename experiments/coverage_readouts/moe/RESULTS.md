# Two-expert readout: complete results

User-authorized two-expert gated-readout follow-up on cached official MMLU-Pro outcomes. Reused, previously studied test questions; exploratory regression comparison, not fresh confirmation.

The frozen answering model, prompt features and official outcomes are unchanged. Both heads reuse the exact prior 64-D projection. Fitting uses Modal CPUs; no new outcomes or GPUs.

## Macro changes

Uniform average over two solvers and two training recipes. Negative is better. Primary seed is fixed in advance. Paired intervals condition on the fitted heads.

| Comparison | NLL change [95% interval] | Subject-score MAE change, pp [95% interval] |
|---|---:|---:|
| Fixed gate − original linear | +0.0067 [+0.0026, +0.0110] | +0.6852 [+0.5655, +1.4204] |
| MoE − original linear | +0.0066 [+0.0008, +0.0126] | +1.1775 [+0.2807, +2.0565] |
| MoE − fixed gate | -0.0001 [-0.0036, +0.0033] | +0.4923 [-0.3658, +0.7131] |
| MoE − prior bilinear | +0.0027 [-0.0037, +0.0096] | +0.9147 [+0.0412, +2.0401] |

## All methods and conditions

| Solver / recipe | Method | NLL | Brier | AUROC | Subject-score MAE, pp |
|---|---|---:|---:|---:|---:|
| 1.7B / math-only | Original linear | 0.7232 | 0.2589 | 0.594 | 11.22 |
| 1.7B / math-only | Train-rate constant | 0.6975 | 0.2522 | 0.500 | 7.81 |
| 1.7B / math-only | Length/counts | 0.7298 | 0.2676 | 0.489 | 14.10 |
| 1.7B / math-only | TF-IDF | 0.6977 | 0.2523 | 0.438 | 7.88 |
| 1.7B / math-only | Prior linear correction | 0.7235 | 0.2590 | 0.594 | 11.23 |
| 1.7B / math-only | Prior MLP | 0.7233 | 0.2590 | 0.593 | 11.23 |
| 1.7B / math-only | Prior bilinear | 0.7384 | 0.2639 | 0.594 | 12.36 |
| 1.7B / math-only | Fixed gate | 0.7235 | 0.2590 | 0.594 | 11.23 |
| 1.7B / math-only | Learned gate (MoE) | 0.7231 | 0.2589 | 0.594 | 11.17 |
| 1.7B / mixed | Original linear | 0.6904 | 0.2485 | 0.623 | 9.98 |
| 1.7B / mixed | Train-rate constant | 0.7062 | 0.2565 | 0.500 | 8.29 |
| 1.7B / mixed | Length/counts | 0.8435 | 0.3110 | 0.477 | 22.64 |
| 1.7B / mixed | TF-IDF | 0.7164 | 0.2613 | 0.516 | 10.48 |
| 1.7B / mixed | Prior linear correction | 0.6911 | 0.2488 | 0.622 | 10.08 |
| 1.7B / mixed | Prior MLP | 0.6902 | 0.2484 | 0.623 | 10.02 |
| 1.7B / mixed | Prior bilinear | 0.6902 | 0.2484 | 0.623 | 10.00 |
| 1.7B / mixed | Fixed gate | 0.6911 | 0.2488 | 0.622 | 10.08 |
| 1.7B / mixed | Learned gate (MoE) | 0.6905 | 0.2486 | 0.623 | 10.02 |
| 8B / math-only | Original linear | 0.5897 | 0.1992 | 0.604 | 3.16 |
| 8B / math-only | Train-rate constant | 0.6057 | 0.2055 | 0.500 | 7.71 |
| 8B / math-only | Length/counts | 0.6070 | 0.2056 | 0.547 | 8.28 |
| 8B / math-only | TF-IDF | 0.6057 | 0.2055 | 0.476 | 7.69 |
| 8B / math-only | Prior linear correction | 0.5970 | 0.2024 | 0.614 | 1.90 |
| 8B / math-only | Prior MLP | 0.6039 | 0.2050 | 0.610 | 3.16 |
| 8B / math-only | Prior bilinear | 0.5901 | 0.1994 | 0.603 | 3.03 |
| 8B / math-only | Fixed gate | 0.5970 | 0.2024 | 0.614 | 1.90 |
| 8B / math-only | Learned gate (MoE) | 0.5921 | 0.2016 | 0.621 | 3.83 |
| 8B / mixed | Original linear | 0.5855 | 0.1981 | 0.652 | 10.10 |
| 8B / mixed | Train-rate constant | 0.6060 | 0.2073 | 0.500 | 8.79 |
| 8B / mixed | Length/counts | 0.6341 | 0.2209 | 0.567 | 15.20 |
| 8B / mixed | TF-IDF | 0.6083 | 0.2086 | 0.527 | 8.98 |
| 8B / mixed | Prior linear correction | 0.6041 | 0.2070 | 0.655 | 13.99 |
| 8B / mixed | Prior MLP | 0.5904 | 0.2006 | 0.657 | 11.72 |
| 8B / mixed | Prior bilinear | 0.5855 | 0.1981 | 0.652 | 10.11 |
| 8B / mixed | Fixed gate | 0.6041 | 0.2070 | 0.655 | 13.99 |
| 8B / mixed | Learned gate (MoE) | 0.6093 | 0.2096 | 0.641 | 14.14 |

## Subject forecasts

| Solver / recipe | Subject | Actual, % | Original linear, % | Fixed gate, % | MoE, % |
|---|---|---:|---:|---:|---:|
| 1.7B / math-only | biology | 59.77 | 61.35 | 61.29 | 61.25 |
| 1.7B / math-only | physics | 44.14 | 65.00 | 65.08 | 65.01 |
| 1.7B / mixed | biology | 59.77 | 40.82 | 40.73 | 40.81 |
| 1.7B / mixed | physics | 44.14 | 45.17 | 45.27 | 45.24 |
| 8B / math-only | biology | 75.00 | 71.96 | 71.70 | 70.38 |
| 8B / math-only | physics | 69.92 | 73.20 | 70.43 | 66.87 |
| 8B / mixed | biology | 75.00 | 66.60 | 62.62 | 63.31 |
| 8B / mixed | physics | 69.92 | 58.13 | 54.33 | 53.34 |

## Development choices and seed variation

Lambda minimizes mean best-positive-epoch development NLL over the three seeds. Every trial is in fits.json; all selected seeds are in evaluation.json.

| Solver / recipe | Head | Parameters | Lambda | Best epoch (primary) | Dev NLL (primary) | Test NLL mean ± SD | Test score MAE mean ± SD, pp |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.7B / math-only | Fixed gate | 130 | 0.01 | 1 | 0.6586 | 0.7238 ± 0.0005 | 11.22 ± 0.09 |
| 1.7B / math-only | Learned gate (MoE) | 260 | 0.01 | 1 | 0.6586 | 0.7233 ± 0.0002 | 11.21 ± 0.04 |
| 1.7B / mixed | Fixed gate | 130 | 0.1 | 2 | 0.6241 | 0.6908 ± 0.0003 | 10.06 ± 0.03 |
| 1.7B / mixed | Learned gate (MoE) | 260 | 0.1 | 1 | 0.6237 | 0.6908 ± 0.0006 | 10.11 ± 0.08 |
| 8B / math-only | Fixed gate | 130 | 0.1 | 129 | 0.6494 | 0.5973 ± 0.0003 | 1.85 ± 0.05 |
| 8B / math-only | Learned gate (MoE) | 260 | 0.1 | 129 | 0.6475 | 0.5965 ± 0.0052 | 3.36 ± 0.63 |
| 8B / mixed | Fixed gate | 130 | 0.01 | 19 | 0.6242 | 0.6046 ± 0.0019 | 14.07 ± 0.31 |
| 8B / mixed | Learned gate (MoE) | 260 | 0.01 | 25 | 0.6227 | 0.6021 ± 0.0092 | 13.11 ± 1.52 |

## Macro effects for every seed

| Head | Seed | NLL change vs original | Score MAE change, pp |
|---|---:|---:|---:|
| Fixed gate | 4671107 | +0.0067 | +0.6852 |
| Fixed gate | 4671108 | +0.0074 | +0.7255 |
| Fixed gate | 4671109 | +0.0066 | +0.6386 |
| Learned gate (MoE) | 4671107 | +0.0066 | +1.1775 |
| Learned gate (MoE) | 4671108 | +0.0051 | +0.2368 |
| Learned gate (MoE) | 4671109 | +0.0063 | +1.0867 |

## Routing diagnostics

Expert indices are arbitrary. These aggregates describe the primary fitted models. Dynamic-mixing RMS compares the fitted gate with uniform weights on its own fitted experts; the separately trained fixed-gate control remains the performance comparison.

| Solver / recipe | Role | Questions | Mean gate 1 | Gate 1 SD | Entropy, nats | Max gate >0.9 | Expert gap RMS | Correction RMS | Dynamic-mixing RMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.7B / math-only | train | 600 | 0.486 | 0.257 | 0.545 | 0.122 | 0.0218 | 0.0180 | 0.0058 |
| 1.7B / math-only | dev | 180 | 0.506 | 0.230 | 0.577 | 0.050 | 0.0160 | 0.0110 | 0.0040 |
| 1.7B / math-only | test | 512 | 0.516 | 0.178 | 0.625 | 0.018 | 0.0142 | 0.0107 | 0.0027 |
| 1.7B / mixed | train | 600 | 0.520 | 0.233 | 0.572 | 0.068 | 0.0221 | 0.0153 | 0.0055 |
| 1.7B / mixed | dev | 180 | 0.507 | 0.230 | 0.577 | 0.050 | 0.0215 | 0.0133 | 0.0050 |
| 1.7B / mixed | test | 512 | 0.517 | 0.178 | 0.625 | 0.016 | 0.0199 | 0.0113 | 0.0041 |
| 8B / math-only | train | 600 | 0.527 | 0.350 | 0.394 | 0.417 | 1.1435 | 0.3530 | 0.3694 |
| 8B / math-only | dev | 180 | 0.504 | 0.325 | 0.440 | 0.317 | 0.8461 | 0.4076 | 0.2810 |
| 8B / math-only | test | 512 | 0.364 | 0.299 | 0.435 | 0.330 | 0.7778 | 0.3905 | 0.2829 |
| 8B / mixed | train | 600 | 0.516 | 0.308 | 0.472 | 0.260 | 0.4553 | 0.3233 | 0.1443 |
| 8B / mixed | dev | 180 | 0.519 | 0.301 | 0.483 | 0.228 | 0.4146 | 0.2998 | 0.1290 |
| 8B / mixed | test | 512 | 0.422 | 0.298 | 0.470 | 0.268 | 0.3702 | 0.2911 | 0.1318 |

## Runtime and integrity

Worker elapsed times, including per-trial commits: 1.7B 40.7s; 8B 51.8s. Four CPUs per worker, two workers maximum. These are pipeline times, not solver-generation times.

126/126 verification checks pass. 96 original-baseline metric checks and 72 prior-head metric checks pass. Source artifacts remain unchanged. Every selected checkpoint reproduces its predictions. The exact parent projection and arrays are reused. Source labels alone are used in fitting.

All four conditions and all selected seeds are reported. This completes the fixed two-expert attempt; no expert-count or temperature search follows automatically.
