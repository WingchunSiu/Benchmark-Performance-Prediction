# Domain-partitioned experts: complete results

Prospective new official-protocol MMLU-Pro question subsets from three source domains; each solver has its own outcomes and heads. Compare domain-specialized readouts with pooling the identical 600 training questions. Existing development set is reused; prior biology/physics outcomes remain a separate cached shift diagnostic.

Each expert sees only its own 200 training outcomes. The pooled baseline sees exactly their 600-question union. All methods share the original full-vector feature transform. New test: 200 questions per domain per solver.

## Overall method table

| Solver | Method | NLL | Brier | AUROC | Mean within-domain AUROC | Subject-score MAE, pp |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | Global constant | 0.6927 | 0.2498 | 0.500 | 0.500 | 4.44 |
| Qwen3-1.7B | Domain constants | 0.6888 | 0.2478 | 0.554 | 0.500 | 3.00 |
| Qwen3-1.7B | Length/counts | 0.6868 | 0.2464 | 0.580 | 0.560 | 2.97 |
| Qwen3-1.7B | TF-IDF | 0.6844 | 0.2456 | 0.581 | 0.566 | 3.71 |
| Qwen3-1.7B | Pooled linear | 0.6327 | 0.2218 | 0.678 | 0.667 | 1.50 |
| Qwen3-1.7B | Shared slopes + domain offsets | 0.6327 | 0.2218 | 0.678 | 0.667 | 1.50 |
| Qwen3-1.7B | Domain experts: known domain | 0.6316 | 0.2214 | 0.689 | 0.687 | 2.64 |
| Qwen3-1.7B | Domain experts: learned gate | 0.6311 | 0.2211 | 0.689 | 0.686 | 2.48 |
| Qwen3-8B | Global constant | 0.6319 | 0.2199 | 0.500 | 0.500 | 8.94 |
| Qwen3-8B | Domain constants | 0.6158 | 0.2131 | 0.609 | 0.500 | 4.17 |
| Qwen3-8B | Length/counts | 0.6057 | 0.2083 | 0.650 | 0.595 | 4.14 |
| Qwen3-8B | TF-IDF | 0.6082 | 0.2092 | 0.660 | 0.619 | 7.28 |
| Qwen3-8B | Pooled linear | 0.5590 | 0.1886 | 0.744 | 0.735 | 4.04 |
| Qwen3-8B | Shared slopes + domain offsets | 0.5590 | 0.1886 | 0.743 | 0.735 | 4.04 |
| Qwen3-8B | Domain experts: known domain | 0.5768 | 0.1965 | 0.704 | 0.726 | 4.19 |
| Qwen3-8B | Domain experts: learned gate | 0.5763 | 0.1963 | 0.705 | 0.726 | 4.11 |

## Macro paired changes

Equal weight for the two solvers and three domains. Negative is better. The learned-gate versus pooled-linear comparison is primary.

| Comparison | NLL change [95% interval] | Score-MAE change, pp [95% interval] |
|---|---:|---:|
| Domain experts: learned gate − Pooled linear | +0.0078 [-0.0001, +0.0155] | +0.5236 [-0.4984, +1.5057] |
| Domain experts: known domain − Pooled linear | +0.0083 [+0.0001, +0.0163] | +0.6436 [-0.4994, +1.6272] |
| Domain experts: known domain − Shared slopes + domain offsets | +0.0083 [+0.0001, +0.0162] | +0.6458 [-0.4984, +1.6239] |
| Domain experts: learned gate − Domain constants | -0.0486 [-0.0624, -0.0352] | -0.2884 [-1.0974, +0.4450] |
| Domain experts: learned gate − Domain experts: known domain | -0.0005 [-0.0015, +0.0004] | -0.1200 [-0.1691, +0.0386] |

## Additional pooled-versus-simple baseline intervals

Additional paired baseline uncertainty analysis after the primary experiment. Same frozen predictions, official labels and bootstrap convention; no new fit, selection or outcome.

| Pooled linear minus control | NLL change [95% interval] | Score-MAE change, pp [95% interval] |
|---|---:|---:|
| Global constant | -0.0665 [-0.0851, -0.0478] | -3.9231 [-6.1936, -0.5755] |
| Domain constants | -0.0565 [-0.0730, -0.0402] | -0.8120 [-2.0660, +0.5595] |
| Length/counts | -0.0504 [-0.0646, -0.0349] | -0.7826 [-2.0232, +0.5523] |
| TF-IDF | -0.0505 [-0.0655, -0.0347] | -2.7231 [-4.5184, -0.0063] |

## Every solver, domain and method

| Solver | Domain | Method | Official score, % | Predicted, % | Bias, pp | NLL | AUROC |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | chemistry | Global constant | 45.00 | 43.67 | -1.33 | 0.6885 | 0.500 |
| Qwen3-1.7B | chemistry | Domain constants | 45.00 | 42.50 | -2.50 | 0.6894 | 0.500 |
| Qwen3-1.7B | chemistry | Length/counts | 45.00 | 44.19 | -0.81 | 0.6860 | 0.557 |
| Qwen3-1.7B | chemistry | TF-IDF | 45.00 | 42.12 | -2.88 | 0.6946 | 0.506 |
| Qwen3-1.7B | chemistry | Pooled linear | 45.00 | 43.18 | -1.82 | 0.6385 | 0.664 |
| Qwen3-1.7B | chemistry | Shared slopes + domain offsets | 45.00 | 43.16 | -1.84 | 0.6385 | 0.665 |
| Qwen3-1.7B | chemistry | Domain experts: known domain | 45.00 | 42.62 | -2.38 | 0.6350 | 0.682 |
| Qwen3-1.7B | chemistry | Domain experts: learned gate | 45.00 | 42.67 | -2.33 | 0.6351 | 0.682 |
| Qwen3-1.7B | engineering | Global constant | 41.50 | 43.67 | +2.17 | 0.6796 | 0.500 |
| Qwen3-1.7B | engineering | Domain constants | 41.50 | 35.50 | -6.00 | 0.6863 | 0.500 |
| Qwen3-1.7B | engineering | Length/counts | 41.50 | 33.66 | -7.84 | 0.6967 | 0.542 |
| Qwen3-1.7B | engineering | TF-IDF | 41.50 | 40.45 | -1.05 | 0.6706 | 0.596 |
| Qwen3-1.7B | engineering | Pooled linear | 41.50 | 38.90 | -2.60 | 0.6430 | 0.626 |
| Qwen3-1.7B | engineering | Shared slopes + domain offsets | 41.50 | 38.92 | -2.58 | 0.6430 | 0.626 |
| Qwen3-1.7B | engineering | Domain experts: known domain | 41.50 | 36.71 | -4.79 | 0.6419 | 0.673 |
| Qwen3-1.7B | engineering | Domain experts: learned gate | 41.50 | 37.08 | -4.42 | 0.6398 | 0.671 |
| Qwen3-1.7B | math | Global constant | 53.50 | 43.67 | -9.83 | 0.7101 | 0.500 |
| Qwen3-1.7B | math | Domain constants | 53.50 | 53.00 | -0.50 | 0.6907 | 0.500 |
| Qwen3-1.7B | math | Length/counts | 53.50 | 53.25 | -0.25 | 0.6776 | 0.583 |
| Qwen3-1.7B | math | TF-IDF | 53.50 | 46.30 | -7.20 | 0.6881 | 0.597 |
| Qwen3-1.7B | math | Pooled linear | 53.50 | 53.42 | -0.08 | 0.6166 | 0.709 |
| Qwen3-1.7B | math | Shared slopes + domain offsets | 53.50 | 53.43 | -0.07 | 0.6166 | 0.709 |
| Qwen3-1.7B | math | Domain experts: known domain | 53.50 | 54.26 | +0.76 | 0.6179 | 0.706 |
| Qwen3-1.7B | math | Domain experts: learned gate | 53.50 | 54.17 | +0.67 | 0.6183 | 0.705 |
| Qwen3-8B | chemistry | Global constant | 69.00 | 63.67 | -5.33 | 0.6254 | 0.500 |
| Qwen3-8B | chemistry | Domain constants | 69.00 | 64.00 | -5.00 | 0.6246 | 0.500 |
| Qwen3-8B | chemistry | Length/counts | 69.00 | 64.85 | -4.15 | 0.6133 | 0.596 |
| Qwen3-8B | chemistry | TF-IDF | 69.00 | 61.91 | -7.09 | 0.6171 | 0.621 |
| Qwen3-8B | chemistry | Pooled linear | 69.00 | 63.16 | -5.84 | 0.5778 | 0.727 |
| Qwen3-8B | chemistry | Shared slopes + domain offsets | 69.00 | 63.16 | -5.84 | 0.5778 | 0.727 |
| Qwen3-8B | chemistry | Domain experts: known domain | 69.00 | 63.20 | -5.80 | 0.5899 | 0.712 |
| Qwen3-8B | chemistry | Domain experts: learned gate | 69.00 | 63.20 | -5.80 | 0.5898 | 0.712 |
| Qwen3-8B | engineering | Global constant | 56.50 | 63.67 | +7.17 | 0.6955 | 0.500 |
| Qwen3-8B | engineering | Domain constants | 56.50 | 49.00 | -7.50 | 0.6959 | 0.500 |
| Qwen3-8B | engineering | Length/counts | 56.50 | 54.89 | -1.61 | 0.6713 | 0.609 |
| Qwen3-8B | engineering | TF-IDF | 56.50 | 60.05 | +3.55 | 0.6569 | 0.662 |
| Qwen3-8B | engineering | Pooled linear | 56.50 | 52.66 | -3.84 | 0.6214 | 0.715 |
| Qwen3-8B | engineering | Shared slopes + domain offsets | 56.50 | 52.65 | -3.85 | 0.6214 | 0.715 |
| Qwen3-8B | engineering | Domain experts: known domain | 56.50 | 49.80 | -6.70 | 0.6560 | 0.704 |
| Qwen3-8B | engineering | Domain experts: learned gate | 56.50 | 49.96 | -6.54 | 0.6542 | 0.707 |
| Qwen3-8B | math | Global constant | 78.00 | 63.67 | -14.33 | 0.5749 | 0.500 |
| Qwen3-8B | math | Domain constants | 78.00 | 78.00 | +0.00 | 0.5269 | 0.500 |
| Qwen3-8B | math | Length/counts | 78.00 | 71.34 | -6.66 | 0.5325 | 0.581 |
| Qwen3-8B | math | TF-IDF | 78.00 | 66.81 | -11.19 | 0.5505 | 0.573 |
| Qwen3-8B | math | Pooled linear | 78.00 | 75.55 | -2.45 | 0.4778 | 0.762 |
| Qwen3-8B | math | Shared slopes + domain offsets | 78.00 | 75.56 | -2.44 | 0.4778 | 0.762 |
| Qwen3-8B | math | Domain experts: known domain | 78.00 | 78.06 | +0.06 | 0.4845 | 0.761 |
| Qwen3-8B | math | Domain experts: learned gate | 78.00 | 78.00 | +0.00 | 0.4850 | 0.758 |

## Development selection and training budget

| Solver | Expert C (shared) | Gate C | Metadata-control C | Gate parameters | Total expert parameters | Pooled parameters |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 0.001 | 0.1 | 0.001 | 6147 | 6147 | 2049 |
| Qwen3-8B | 0.0001 | 0.1 | 0.0001 | 12291 | 12291 | 4097 |

The original pooled/length/TF-IDF heads are reused unchanged. Each new head C uses a five-value grid. Expert C is selected from own-domain NLL, averaged over domains. Gate C uses domain classification cross entropy, without correctness-label fitting. All development candidates are in solvers.json. The known-domain route and the metadata controls receive official domain identity at inference; the learned route receives only the prefill vector.

## Official generation and grading

| Solver | Domain | Questions | Official correct | Score, % | Unparsed official fallback | Length-limit endings | Generated tokens | Warm seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | chemistry | 200 | 90 | 45.00 | 10 | 18 | 81462 | 41.1 |
| Qwen3-1.7B | engineering | 200 | 83 | 41.50 | 7 | 16 | 63960 | 33.6 |
| Qwen3-1.7B | math | 200 | 107 | 53.50 | 9 | 15 | 69090 | 39.1 |
| Qwen3-8B | chemistry | 200 | 138 | 69.00 | 7 | 111 | 255487 | 175.7 |
| Qwen3-8B | engineering | 200 | 113 | 56.50 | 4 | 92 | 210059 | 147.9 |
| Qwen3-8B | math | 200 | 156 | 78.00 | 3 | 18 | 76354 | 88.9 |

All official scores are retained. The pinned author code and exact prompt-token checks are reused. Both solvers have all predictions frozen before any new answer is generated. The verification replays the official returned second-pass labels, including its random-extraction fallback.

## Separate cached subject-shift diagnostic

Previously studied biology/physics outcomes. This table is separate from the new question test. Only the learned route and methods that do not require domain metadata are applied.

| Solver | Method | NLL | Subject-score MAE, pp |
|---|---|---:|---:|
| Qwen3-1.7B | Pooled linear | 0.6904 | 9.98 |
| Qwen3-1.7B | Global constant | 0.7062 | 8.29 |
| Qwen3-1.7B | Domain experts: learned gate | 0.6780 | 8.33 |
| Qwen3-1.7B | Length/counts | 0.8435 | 22.64 |
| Qwen3-1.7B | TF-IDF | 0.7164 | 10.48 |
| Qwen3-8B | Pooled linear | 0.5855 | 10.10 |
| Qwen3-8B | Global constant | 0.6060 | 8.79 |
| Qwen3-8B | Domain experts: learned gate | 0.6037 | 11.38 |
| Qwen3-8B | Length/counts | 0.6341 | 15.20 |
| Qwen3-8B | TF-IDF | 0.6083 | 8.98 |

## Integrity and storage

73/73 artifact, overlap, chronology, scoring and checkpoint checks pass. The exact original pooled/simple predictions reproduce on source records. All new test stems differ from tracked reservations and prior official records. Raw records, prompts, arrays, answers and weights stay on Modal; only aggregates, code and figures are exported.
