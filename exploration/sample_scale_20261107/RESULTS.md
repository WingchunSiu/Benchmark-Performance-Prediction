# Fixed training-sample learning curve: results

User-authorized training-sample scaling on a fixed, already-studied official-protocol question suite. Nested balanced 600/1200/2100 label budgets, fixed heads/transforms/gate and common dev selection. Existing main and shift test labels are deferred to evaluation, but the researcher has studied them previously; this is a regression learning-curve study.

The answering models, feature transforms, gate and evaluation questions are unchanged. Only correctness-label training size and development-selected readout coefficients change. The 600-label anchor reuses exact saved predictors; larger sizes use nested 400/700-per-domain prefixes.

## Macro method table

| Training labels | Method | NLL | Subject-score MAE, pp |
|---:|---|---:|---:|
| 600 | Global constant | 0.6623 | 6.69 |
| 600 | Domain constants | 0.6523 | 3.58 |
| 600 | Length/counts | 0.6462 | 3.55 |
| 600 | TF-IDF | 0.6463 | 5.49 |
| 600 | Pooled linear | 0.5959 | 2.77 |
| 600 | Shared slopes + domain offsets | 0.5959 | 2.77 |
| 600 | Known-domain experts | 0.6042 | 3.41 |
| 600 | Domain experts + frozen gate | 0.6037 | 3.29 |
| 1200 | Global constant | 0.6602 | 6.11 |
| 1200 | Domain constants | 0.6512 | 3.67 |
| 1200 | Length/counts | 0.6410 | 2.30 |
| 1200 | TF-IDF | 0.6399 | 3.86 |
| 1200 | Pooled linear | 0.5739 | 2.67 |
| 1200 | Shared slopes + domain offsets | 0.5739 | 2.68 |
| 1200 | Known-domain experts | 0.5855 | 3.37 |
| 1200 | Domain experts + frozen gate | 0.5845 | 3.28 |
| 2100 | Global constant | 0.6604 | 6.19 |
| 2100 | Domain constants | 0.6509 | 3.35 |
| 2100 | Length/counts | 0.6396 | 2.32 |
| 2100 | TF-IDF | 0.6488 | 4.12 |
| 2100 | Pooled linear | 0.5713 | 2.25 |
| 2100 | Shared slopes + domain offsets | 0.5713 | 2.26 |
| 2100 | Known-domain experts | 0.5816 | 2.89 |
| 2100 | Domain experts + frozen gate | 0.5813 | 2.80 |

## Primary paired changes

| Comparison | NLL change [95% interval] | Score-MAE change, pp [95% interval] |
|---|---:|---:|
| Pooled: 2100 − 600 | -0.0245 [-0.0350, -0.0143] | -0.5191 [-1.5775, +0.7140] |
| Domain experts: 2100 − 600 | -0.0224 [-0.0331, -0.0123] | -0.4901 [-1.6977, +0.3450] |
| MoE − pooled at 600 | +0.0078 [-0.0001, +0.0155] | +0.5236 [-0.4742, +1.4949] |
| MoE − pooled at 2100 | +0.0100 [+0.0034, +0.0165] | +0.5526 [-0.2049, +0.8040] |

## Every solver and method

| Solver | Labels | Method | Train NLL | Dev NLL | Test NLL | Brier | AUROC | Score MAE, pp |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 600 | Global constant | 0.6851 | 0.6786 | 0.6927 | 0.2498 | 0.500 | 4.44 |
| Qwen3-1.7B | 600 | Domain constants | 0.6746 | 0.6577 | 0.6888 | 0.2478 | 0.554 | 3.00 |
| Qwen3-1.7B | 600 | Length/counts | 0.6487 | 0.6385 | 0.6868 | 0.2464 | 0.580 | 2.97 |
| Qwen3-1.7B | 600 | TF-IDF | 0.5115 | 0.6586 | 0.6844 | 0.2456 | 0.581 | 3.71 |
| Qwen3-1.7B | 600 | Pooled linear | 0.4977 | 0.6235 | 0.6327 | 0.2218 | 0.678 | 1.50 |
| Qwen3-1.7B | 600 | Shared slopes + domain offsets | 0.4977 | 0.6236 | 0.6327 | 0.2218 | 0.678 | 1.50 |
| Qwen3-1.7B | 600 | Known-domain experts | 0.4803 | 0.6171 | 0.6316 | 0.2214 | 0.689 | 2.64 |
| Qwen3-1.7B | 600 | Domain experts + frozen gate | 0.4805 | 0.6180 | 0.6311 | 0.2211 | 0.689 | 2.48 |
| Qwen3-1.7B | 1200 | Global constant | 0.6878 | 0.6801 | 0.6916 | 0.2492 | 0.500 | 4.06 |
| Qwen3-1.7B | 1200 | Domain constants | 0.6742 | 0.6596 | 0.6886 | 0.2477 | 0.554 | 3.50 |
| Qwen3-1.7B | 1200 | Length/counts | 0.6582 | 0.6354 | 0.6796 | 0.2431 | 0.592 | 2.19 |
| Qwen3-1.7B | 1200 | TF-IDF | 0.5802 | 0.6581 | 0.6799 | 0.2434 | 0.588 | 2.07 |
| Qwen3-1.7B | 1200 | Pooled linear | 0.5469 | 0.6120 | 0.6242 | 0.2182 | 0.694 | 2.10 |
| Qwen3-1.7B | 1200 | Shared slopes + domain offsets | 0.5468 | 0.6121 | 0.6242 | 0.2182 | 0.694 | 2.11 |
| Qwen3-1.7B | 1200 | Known-domain experts | 0.5389 | 0.6114 | 0.6301 | 0.2206 | 0.688 | 2.98 |
| Qwen3-1.7B | 1200 | Domain experts + frozen gate | 0.5393 | 0.6121 | 0.6290 | 0.2201 | 0.690 | 2.88 |
| Qwen3-1.7B | 2100 | Global constant | 0.6873 | 0.6798 | 0.6918 | 0.2493 | 0.500 | 4.13 |
| Qwen3-1.7B | 2100 | Domain constants | 0.6733 | 0.6583 | 0.6890 | 0.2478 | 0.554 | 3.52 |
| Qwen3-1.7B | 2100 | Length/counts | 0.6583 | 0.6353 | 0.6797 | 0.2431 | 0.592 | 2.48 |
| Qwen3-1.7B | 2100 | TF-IDF | 0.4080 | 0.6526 | 0.6993 | 0.2511 | 0.587 | 2.82 |
| Qwen3-1.7B | 2100 | Pooled linear | 0.5773 | 0.6020 | 0.6195 | 0.2152 | 0.708 | 2.21 |
| Qwen3-1.7B | 2100 | Shared slopes + domain offsets | 0.5773 | 0.6020 | 0.6195 | 0.2152 | 0.708 | 2.22 |
| Qwen3-1.7B | 2100 | Known-domain experts | 0.5728 | 0.6022 | 0.6269 | 0.2187 | 0.698 | 2.86 |
| Qwen3-1.7B | 2100 | Domain experts + frozen gate | 0.5729 | 0.6026 | 0.6272 | 0.2189 | 0.697 | 2.75 |
| Qwen3-8B | 600 | Global constant | 0.6553 | 0.6977 | 0.6319 | 0.2199 | 0.500 | 8.94 |
| Qwen3-8B | 600 | Domain constants | 0.6244 | 0.6678 | 0.6158 | 0.2131 | 0.609 | 4.17 |
| Qwen3-8B | 600 | Length/counts | 0.6169 | 0.6677 | 0.6057 | 0.2083 | 0.650 | 4.14 |
| Qwen3-8B | 600 | TF-IDF | 0.4860 | 0.6722 | 0.6082 | 0.2092 | 0.660 | 7.28 |
| Qwen3-8B | 600 | Pooled linear | 0.5298 | 0.6313 | 0.5590 | 0.1886 | 0.744 | 4.04 |
| Qwen3-8B | 600 | Shared slopes + domain offsets | 0.5298 | 0.6313 | 0.5590 | 0.1886 | 0.743 | 4.04 |
| Qwen3-8B | 600 | Known-domain experts | 0.5424 | 0.6385 | 0.5768 | 0.1965 | 0.704 | 4.19 |
| Qwen3-8B | 600 | Domain experts + frozen gate | 0.5425 | 0.6385 | 0.5763 | 0.1963 | 0.705 | 4.11 |
| Qwen3-8B | 1200 | Global constant | 0.6410 | 0.7066 | 0.6289 | 0.2185 | 0.500 | 8.17 |
| Qwen3-8B | 1200 | Domain constants | 0.6067 | 0.6783 | 0.6139 | 0.2120 | 0.609 | 3.83 |
| Qwen3-8B | 1200 | Length/counts | 0.6035 | 0.6768 | 0.6025 | 0.2070 | 0.650 | 2.42 |
| Qwen3-8B | 1200 | TF-IDF | 0.5346 | 0.6682 | 0.5998 | 0.2056 | 0.673 | 5.64 |
| Qwen3-8B | 1200 | Pooled linear | 0.4315 | 0.6161 | 0.5236 | 0.1760 | 0.774 | 3.24 |
| Qwen3-8B | 1200 | Shared slopes + domain offsets | 0.4315 | 0.6161 | 0.5236 | 0.1760 | 0.774 | 3.24 |
| Qwen3-8B | 1200 | Known-domain experts | 0.4245 | 0.6204 | 0.5409 | 0.1838 | 0.750 | 3.76 |
| Qwen3-8B | 1200 | Domain experts + frozen gate | 0.4249 | 0.6199 | 0.5400 | 0.1834 | 0.751 | 3.68 |
| Qwen3-8B | 2100 | Global constant | 0.6429 | 0.7054 | 0.6291 | 0.2186 | 0.500 | 8.26 |
| Qwen3-8B | 2100 | Domain constants | 0.6133 | 0.6761 | 0.6128 | 0.2116 | 0.609 | 3.17 |
| Qwen3-8B | 2100 | Length/counts | 0.6041 | 0.6710 | 0.5996 | 0.2060 | 0.649 | 2.17 |
| Qwen3-8B | 2100 | TF-IDF | 0.5689 | 0.6784 | 0.5983 | 0.2048 | 0.689 | 5.43 |
| Qwen3-8B | 2100 | Pooled linear | 0.4745 | 0.6144 | 0.5231 | 0.1757 | 0.776 | 2.29 |
| Qwen3-8B | 2100 | Shared slopes + domain offsets | 0.4745 | 0.6144 | 0.5231 | 0.1757 | 0.776 | 2.29 |
| Qwen3-8B | 2100 | Known-domain experts | 0.4705 | 0.6171 | 0.5363 | 0.1810 | 0.760 | 2.92 |
| Qwen3-8B | 2100 | Domain experts + frozen gate | 0.4707 | 0.6170 | 0.5354 | 0.1805 | 0.761 | 2.85 |

## Per-domain forecasts for the two main methods

| Solver | Labels | Domain | Actual, % | Pooled forecast, % | Mixture forecast, % | Pooled NLL | Mixture NLL |
|---|---:|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 600 | chemistry | 45.00 | 43.18 | 42.67 | 0.6385 | 0.6351 |
| Qwen3-1.7B | 600 | engineering | 41.50 | 38.90 | 37.08 | 0.6430 | 0.6398 |
| Qwen3-1.7B | 600 | math | 53.50 | 53.42 | 54.17 | 0.6166 | 0.6183 |
| Qwen3-1.7B | 1200 | chemistry | 45.00 | 42.20 | 41.56 | 0.6316 | 0.6362 |
| Qwen3-1.7B | 1200 | engineering | 41.50 | 39.58 | 38.46 | 0.6351 | 0.6443 |
| Qwen3-1.7B | 1200 | math | 53.50 | 55.07 | 55.67 | 0.6058 | 0.6066 |
| Qwen3-1.7B | 2100 | chemistry | 45.00 | 42.96 | 42.85 | 0.6168 | 0.6256 |
| Qwen3-1.7B | 2100 | engineering | 41.50 | 37.95 | 37.07 | 0.6387 | 0.6511 |
| Qwen3-1.7B | 2100 | math | 53.50 | 54.54 | 55.19 | 0.6028 | 0.6048 |
| Qwen3-8B | 600 | chemistry | 69.00 | 63.16 | 63.20 | 0.5778 | 0.5898 |
| Qwen3-8B | 600 | engineering | 56.50 | 52.66 | 49.96 | 0.6214 | 0.6542 |
| Qwen3-8B | 600 | math | 78.00 | 75.55 | 78.00 | 0.4778 | 0.4850 |
| Qwen3-8B | 1200 | chemistry | 69.00 | 64.63 | 64.87 | 0.5341 | 0.5511 |
| Qwen3-8B | 1200 | engineering | 56.50 | 53.39 | 52.77 | 0.5902 | 0.6271 |
| Qwen3-8B | 1200 | math | 78.00 | 80.25 | 81.19 | 0.4466 | 0.4419 |
| Qwen3-8B | 2100 | chemistry | 69.00 | 65.83 | 65.55 | 0.5296 | 0.5448 |
| Qwen3-8B | 2100 | engineering | 56.50 | 53.87 | 53.34 | 0.5898 | 0.6150 |
| Qwen3-8B | 2100 | math | 78.00 | 79.07 | 79.95 | 0.4500 | 0.4464 |

## Selected regularization and local capacity

Reference C represents the same average-loss penalty at every size. Actual C=C_reference*n_reference/n. The pooled/control reference is 600 labels; an expert reference is 200. The gate and all transforms are frozen. Local df is a conditional IRLS diagnostic.

| Solver | Labels | Head | Reference C | Actual C | Local df | Training failures |
|---|---:|---|---:|---:|---:|---:|
| Qwen3-1.7B | 600 | pooled_linear | 0.001 | 0.001 | 100.21 | 338 |
| Qwen3-1.7B | 600 | chemistry | 0.001 | 0.001 | 37.16 | 115 |
| Qwen3-1.7B | 600 | engineering | 0.001 | 0.001 | 36.26 | 129 |
| Qwen3-1.7B | 600 | math | 0.001 | 0.001 | 39.71 | 94 |
| Qwen3-1.7B | 1200 | pooled_linear | 0.001 | 0.0005 | 109.74 | 662 |
| Qwen3-1.7B | 1200 | chemistry | 0.001 | 0.0005 | 40.36 | 232 |
| Qwen3-1.7B | 1200 | engineering | 0.001 | 0.0005 | 40.41 | 254 |
| Qwen3-1.7B | 1200 | math | 0.001 | 0.0005 | 45.42 | 176 |
| Qwen3-1.7B | 2100 | pooled_linear | 0.001 | 0.00028571429 | 114.94 | 1163 |
| Qwen3-1.7B | 2100 | chemistry | 0.001 | 0.00028571429 | 42.31 | 403 |
| Qwen3-1.7B | 2100 | engineering | 0.001 | 0.00028571429 | 42.74 | 450 |
| Qwen3-1.7B | 2100 | math | 0.001 | 0.00028571429 | 48.28 | 310 |
| Qwen3-8B | 600 | pooled_linear | 0.0001 | 0.0001 | 36.58 | 218 |
| Qwen3-8B | 600 | chemistry | 0.0001 | 0.0001 | 14.49 | 72 |
| Qwen3-8B | 600 | engineering | 0.0001 | 0.0001 | 13.94 | 102 |
| Qwen3-8B | 600 | math | 0.0001 | 0.0001 | 11.41 | 44 |
| Qwen3-8B | 1200 | pooled_linear | 0.001 | 0.0005 | 166.71 | 408 |
| Qwen3-8B | 1200 | chemistry | 0.001 | 0.0005 | 66.91 | 136 |
| Qwen3-8B | 1200 | engineering | 0.001 | 0.0005 | 71.15 | 196 |
| Qwen3-8B | 1200 | math | 0.001 | 0.0005 | 53.41 | 76 |
| Qwen3-8B | 2100 | pooled_linear | 0.001 | 0.00028571429 | 181.59 | 720 |
| Qwen3-8B | 2100 | chemistry | 0.001 | 0.00028571429 | 73.62 | 238 |
| Qwen3-8B | 2100 | engineering | 0.001 | 0.00028571429 | 77.89 | 339 |
| Qwen3-8B | 2100 | math | 0.001 | 0.00028571429 | 59.61 | 143 |

## Separate cached subject-shift diagnostic

The original biology/physics outcomes stay separate from the covered-domain learning curve.

| Solver | Labels | Method | NLL | Score MAE, pp |
|---|---:|---|---:|---:|
| Qwen3-1.7B | 600 | Pooled linear | 0.6904 | 9.98 |
| Qwen3-1.7B | 600 | Domain experts + frozen gate | 0.6780 | 8.33 |
| Qwen3-1.7B | 1200 | Pooled linear | 0.6650 | 9.00 |
| Qwen3-1.7B | 1200 | Domain experts + frozen gate | 0.6567 | 4.88 |
| Qwen3-1.7B | 2100 | Pooled linear | 0.6591 | 8.09 |
| Qwen3-1.7B | 2100 | Domain experts + frozen gate | 0.6588 | 5.54 |
| Qwen3-8B | 600 | Pooled linear | 0.5855 | 10.10 |
| Qwen3-8B | 600 | Domain experts + frozen gate | 0.6037 | 11.38 |
| Qwen3-8B | 1200 | Pooled linear | 0.5787 | 8.65 |
| Qwen3-8B | 1200 | Domain experts + frozen gate | 0.5738 | 7.33 |
| Qwen3-8B | 2100 | Pooled linear | 0.5641 | 4.75 |
| Qwen3-8B | 2100 | Domain experts + frozen gate | 0.5676 | 4.96 |

## New official training-label collection

| Solver | Domain | New questions | Successes | Unparsed fallback | Length-limit endings | Warm seconds |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | chemistry | 500 | 212 | 27 | 56 | 96.6 |
| Qwen3-1.7B | engineering | 500 | 179 | 15 | 36 | 70.9 |
| Qwen3-1.7B | math | 100 | 48 | 9 | 14 | 28.9 |
| Qwen3-8B | chemistry | 500 | 334 | 10 | 286 | 423.4 |
| Qwen3-8B | engineering | 500 | 263 | 9 | 210 | 316.0 |
| Qwen3-8B | math | 100 | 76 | 2 | 14 | 58.2 |

## Integrity and interpretation

139/139 verification checks pass; 112 anchor-vector/metric checks reproduce the original results. Official labels are retained. Every size is reported, with no test-based size selection. The same question draws are used across methods, sizes and solvers. Intervals condition on the fitted heads and fixed nested training sample; they do not resample training pools. All raw data and weights remain on Modal.
