# Results: official-protocol label coverage

MMLU-Pro predeclared category subset, not the full benchmark score. Prospectively sampled MMLU-Pro category subset; known benchmark source, fresh official-protocol outcomes; no claim of full-benchmark score or new-source discovery

Both recipes have 600 binary outcome labels per solver. Predictor dev has 180 questions. Test has 256 biology + 256 physics questions. All test forecasts were frozen before official test generation.

## Primary paired comparison

Negative mixed-minus-math NLL means improvement. Intervals resample test questions within category and condition on the fitted heads.

| Solver | Mixed − math NLL | Paired 95% interval | Replication criterion for this solver |
|---|---:|---:|---|
| qwen17 | -0.0328 | [-0.0798, +0.0123] | Not met |
| qwen8 | -0.0042 | [-0.0371, +0.0280] | Not met |

## All methods

| Solver | Recipe | Method | Test NLL | Brier | AUROC | Two-subject score MAE (pp) |
|---|---|---|---:|---:|---:|---:|
| qwen17 | math_only | training_constant | 0.6975 | 0.2522 | 0.500 | 7.81 |
| qwen17 | math_only | final_logistic | 0.7232 | 0.2589 | 0.594 | 11.22 |
| qwen17 | math_only | length | 0.7298 | 0.2676 | 0.489 | 14.10 |
| qwen17 | math_only | tfidf | 0.6977 | 0.2523 | 0.438 | 7.88 |
| qwen17 | mixed | training_constant | 0.7062 | 0.2565 | 0.500 | 8.29 |
| qwen17 | mixed | final_logistic | 0.6904 | 0.2485 | 0.623 | 9.98 |
| qwen17 | mixed | length | 0.8435 | 0.3110 | 0.477 | 22.64 |
| qwen17 | mixed | tfidf | 0.7164 | 0.2613 | 0.516 | 10.48 |
| qwen8 | math_only | training_constant | 0.6057 | 0.2055 | 0.500 | 7.71 |
| qwen8 | math_only | final_logistic | 0.5897 | 0.1992 | 0.604 | 3.16 |
| qwen8 | math_only | length | 0.6070 | 0.2056 | 0.547 | 8.28 |
| qwen8 | math_only | tfidf | 0.6057 | 0.2055 | 0.476 | 7.69 |
| qwen8 | mixed | training_constant | 0.6060 | 0.2073 | 0.500 | 8.79 |
| qwen8 | mixed | final_logistic | 0.5855 | 0.1981 | 0.652 | 10.10 |
| qwen8 | mixed | length | 0.6341 | 0.2209 | 0.567 | 15.20 |
| qwen8 | mixed | tfidf | 0.6083 | 0.2086 | 0.527 | 8.98 |

## Per-category feature-head forecasts

| Solver | Recipe | Category | Official score (%) | Forecast (%) | Error (pp) | NLL | AUROC |
|---|---|---|---:|---:|---:|---:|---:|
| qwen17 | math_only | biology | 59.77 | 61.35 | +1.58 | 0.6698 | 0.597 |
| qwen17 | math_only | physics | 44.14 | 65.00 | +20.86 | 0.7766 | 0.620 |
| qwen17 | mixed | biology | 59.77 | 40.82 | -18.94 | 0.7084 | 0.670 |
| qwen17 | mixed | physics | 44.14 | 45.17 | +1.03 | 0.6724 | 0.613 |
| qwen8 | math_only | biology | 75.00 | 71.96 | -3.04 | 0.5978 | 0.531 |
| qwen8 | math_only | physics | 69.92 | 73.20 | +3.28 | 0.5816 | 0.668 |
| qwen8 | mixed | biology | 75.00 | 66.60 | -8.40 | 0.5724 | 0.586 |
| qwen8 | mixed | physics | 69.92 | 58.13 | -11.79 | 0.5987 | 0.713 |

## Gains beyond the corresponding training-rate constant

Head-minus-constant NLL is better when negative. The final column asks whether broader labels improve that gain, beyond their change to the base rate.

| Solver | Method | Math head − constant | Mixed head − constant | Change [95% interval] |
|---|---|---:|---:|---:|
| qwen17 | final_logistic | +0.0256 | -0.0158 | -0.0415 [-0.0725, -0.0120] |
| qwen17 | length | +0.0323 | +0.1372 | +0.1050 [+0.0743, +0.1364] |
| qwen17 | tfidf | +0.0002 | +0.0102 | +0.0100 [+0.0002, +0.0197] |
| qwen8 | final_logistic | -0.0160 | -0.0205 | -0.0044 [-0.0337, +0.0249] |
| qwen8 | length | +0.0013 | +0.0281 | +0.0268 [+0.0116, +0.0416] |
| qwen8 | tfidf | -0.0000 | +0.0023 | +0.0024 [-0.0059, +0.0102] |

## Development selection

Same fixed C grids, unweighted binary logistic likelihood and shared category-macro dev NLL selection. Complete candidate rows are in evaluation.json.

| Solver | Recipe | Method | Selected C | Macro dev NLL |
|---|---|---|---:|---:|
| qwen17 | math_only | final_logistic | 0.001 | 0.6589 |
| qwen17 | math_only | length | 0.1 | 0.6933 |
| qwen17 | math_only | tfidf | 0.01 | 0.7281 |
| qwen17 | mixed | final_logistic | 0.001 | 0.6235 |
| qwen17 | mixed | length | 1 | 0.6385 |
| qwen17 | mixed | tfidf | 1 | 0.6586 |
| qwen8 | math_only | final_logistic | 0.001 | 0.6621 |
| qwen8 | math_only | length | 0.01 | 0.8170 |
| qwen8 | math_only | tfidf | 0.01 | 0.8341 |
| qwen8 | mixed | final_logistic | 0.0001 | 0.6313 |
| qwen8 | mixed | length | 0.01 | 0.6677 |
| qwen8 | mixed | tfidf | 1 | 0.6722 |

## Official generation diagnostics

The source-category counts combine training and dev. Official extraction fallbacks and length-limit endings are retained in all scores.

| Solver | Category | Questions | Correct | Official score (%) | Random extraction fallback | Length-limit endings | Generated tokens | Warm seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| qwen17 | chemistry | 260 | 111 | 42.69 | 16 | 33 | 117,786 | 55.5 |
| qwen17 | engineering | 260 | 87 | 33.46 | 13 | 25 | 90,335 | 42.6 |
| qwen17 | math | 660 | 374 | 56.67 | 24 | 48 | 224,322 | 111.6 |
| qwen17 | biology | 256 | 153 | 59.77 | 6 | 8 | 38,234 | 29.9 |
| qwen17 | physics | 256 | 113 | 44.14 | 6 | 16 | 80,809 | 38.4 |
| qwen8 | chemistry | 260 | 163 | 62.69 | 3 | 144 | 330,946 | 231.5 |
| qwen8 | engineering | 260 | 122 | 46.92 | 3 | 120 | 272,630 | 183.7 |
| qwen8 | math | 660 | 523 | 79.24 | 12 | 58 | 255,940 | 256.4 |
| qwen8 | biology | 256 | 192 | 75.00 | 3 | 15 | 57,740 | 80.5 |
| qwen8 | physics | 256 | 179 | 69.92 | 5 | 59 | 173,564 | 130.8 |

## Integrity and artifacts

Primary integrity checks: 52/52. The unchanged author scorer is used, including both save_res calls. Second-pass binary labels reproduce the author-returned counts and RNG state exactly.

Raw data and fitted artifacts stay in the Modal run recorded in protocol.json. See DESIGN.md for pre-outcome decisions, diagnostics.json for descriptive follow-up, and figures/ for the design, paired effects, score forecasts and reliability plots.
