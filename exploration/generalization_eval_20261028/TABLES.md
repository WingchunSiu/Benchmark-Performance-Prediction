# Broader generalization evaluation

28 October 2026. Fixed Qwen3-8B; predict its probability of answering correctly before it answers.

## Evaluation policy

We generated 4,240 answers for 1,060 questions. Reference and outcome audits selected 1,051 questions for scoring, with four answers per question. Every predictor was fixed before grading the new answers. The two additional predictors used only the existing training and development data.

Each panel has equal weight in the main average. New-source results average SVAMP, ASDiv, AIME, DeepMath, and ARC. Familiar-source results average the four GSM8K/MATH panels. Geometry is a new test split from a family previously used for development selection. Counting/probability is a new replication of the family excluded from predictor training.

## How to read the scores

- **Probability loss (NLL):** a score for how well predicted probabilities match correct and incorrect answers. Lower is better. It is not an accuracy percentage.
- **Brier score:** squared probability error against the observed correct/incorrect outcomes; lower is better.
- **Ranking score (AUROC):** how often a correct answer receives a higher predicted probability than an incorrect answer; 0.5 is random ordering and 1 is perfect ordering.
- **Pass@4:** the chance that at least one of four sampled answers is correct.
- **95% interval:** uncertainty estimated by resampling whole questions, keeping their four answers together.

## Main matched-data comparison

Both predictors below use 796 training questions with two answers per question. Mixed training uses word problems, easy math, and harder math.

| Evaluation panel | Questions | Actual success | Word-only loss | Mixed loss | Loss reduction |
|---|---:|---:|---:|---:|---:|
| GSM8K: fresh questions | 100 | 96.2% | 0.143 | 0.127 | 11.0% |
| MATH: familiar topics | 100 | 86.8% | 0.367 | 0.313 | 14.5% |
| MATH: counting/probability | 100 | 87.5% | 0.343 | 0.304 | 11.4% |
| MATH: geometry | 100 | 77.0% | 0.553 | 0.368 | 33.5% |
| SVAMP | 149 | 93.1% | 0.249 | 0.232 | 7.0% |
| ASDiv | 150 | 97.5% | 0.107 | 0.101 | 5.5% |
| AIME 2024/25 | 60 | 23.3% | 1.487 | 0.533 | 64.2% |
| DeepMath | 143 | 71.5% | 0.649 | 0.572 | 11.8% |
| ARC science | 149 | 96.0% | 0.166 | 0.298 | -79.0% |

A negative reduction means the mixed predictor has higher loss on that panel.

## All methods

| Method | Familiar-source loss | New-source loss | All-panel loss | All-panel Brier |
|---|---:|---:|---:|---:|
| Constant training success rate | 0.403 | 0.658 | 0.545 | 0.166 |
| Qwen verbal confidence | 0.525 | 0.457 | 0.488 | 0.160 |
| Length/count features | 0.337 | 0.581 | 0.473 | 0.148 |
| Word features (TF-IDF) | 0.354 | 0.563 | 0.470 | 0.141 |
| Earlier MMLU predictor | 0.363 | 0.421 | 0.395 | 0.122 |
| Word problems only (796) | 0.352 | 0.532 | 0.452 | 0.148 |
| Easy math only (796) | 0.312 | 0.506 | 0.420 | 0.132 |
| Harder math only (796) | 0.283 | 0.497 | 0.402 | 0.134 |
| Easy + harder math (796) | 0.286 | 0.349 | 0.321 | 0.098 |
| Mixed training (796) | 0.278 | 0.347 | 0.316 | 0.096 |
| All math (1,600) | 0.316 | 0.400 | 0.363 | 0.104 |
| Full data, layer 24 (2,396) | 0.304 | 1.013 | 0.698 | 0.186 |
| Full data, final layer (2,396) | 0.281 | 0.325 | 0.305 | 0.092 |
| More questions once (2,388) | 0.278 | 0.362 | 0.325 | 0.097 |
| Fewer questions twice (1,194) | 0.285 | 0.345 | 0.319 | 0.098 |
| Class-mean direction | 0.306 | 0.363 | 0.338 | 0.096 |
| Small neural-network predictor | 0.315 | 0.420 | 0.374 | 0.109 |

Full-data heads, class-mean direction and the neural-network predictor use the same 2,396 cleaned training questions. The direction compares the average hidden vectors associated with success and failure, then maps its score to a probability using old development data. The neural network has one 256-unit hidden layer.

## Forecasting benchmark performance

Mixed-training predictor; percentages are averages over the questions in each panel.

| Panel | Actual success | Predicted success | Error (percentage points) | Actual pass@4 | Predicted pass@4 |
|---|---:|---:|---:|---:|---:|
| GSM8K: fresh questions | 96.2% | 94.3% | -2.0 | 98.0% | 100.0% |
| MATH: familiar topics | 86.8% | 89.0% | +2.2 | 93.0% | 99.6% |
| MATH: counting/probability | 87.5% | 85.7% | -1.8 | 96.0% | 99.0% |
| MATH: geometry | 77.0% | 78.0% | +1.0 | 85.0% | 98.0% |
| SVAMP | 93.1% | 97.5% | +4.4 | 97.3% | 100.0% |
| ASDiv | 97.5% | 98.0% | +0.5 | 98.7% | 100.0% |
| AIME 2024/25 | 23.3% | 45.9% | +22.6 | 35.0% | 87.1% |
| DeepMath | 71.5% | 69.2% | -2.3 | 85.3% | 96.8% |
| ARC science | 96.0% | 77.5% | -18.5 | 96.6% | 99.6% |

## Uncertainty in the main comparisons

Loss difference is first method minus second method. Negative favors the first method.

| Comparison | Panels | Difference | 95% interval |
|---|---|---:|---|
| mixed versus word_problems | same sources | -0.0733 | [-0.1070, -0.0414] |
| mixed versus word_problems | external sources | -0.1846 | [-0.2221, -0.1468] |
| mixed versus word_problems | equal panel | -0.1352 | [-0.1608, -0.1097] |
| breadth_budget versus repeats_budget | same sources | -0.0073 | [-0.0229, +0.0084] |
| breadth_budget versus repeats_budget | external sources | +0.0165 | [+0.0001, +0.0317] |
| breadth_budget versus repeats_budget | equal panel | +0.0059 | [-0.0058, +0.0170] |
| all_data versus all_data_final | same sources | +0.0227 | [+0.0023, +0.0444] |
| all_data versus all_data_final | external sources | +0.6879 | [+0.6330, +0.7417] |
| all_data versus all_data_final | equal panel | +0.3922 | [+0.3602, +0.4239] |
| all_data versus centroid | same sources | -0.0026 | [-0.0390, +0.0330] |
| all_data versus centroid | external sources | +0.6500 | [+0.5810, +0.7152] |
| all_data versus centroid | equal panel | +0.3600 | [+0.3195, +0.3972] |
| all_data versus mlp | same sources | -0.0115 | [-0.0360, +0.0103] |
| all_data versus mlp | external sources | +0.5921 | [+0.5464, +0.6356] |
| all_data versus mlp | equal panel | +0.3238 | [+0.2967, +0.3505] |

## Method selection

The extra methods used the old development set. Neural-network weight decay values 0.0001, 0.01, and 0.1 gave development losses of 0.28457, 0.28453, and 0.28345. We selected 0.1 and epoch 4. The class-mean direction gave 0.31322 after fitting its probability mapping. Existing predictors and their development choices were reused unchanged.

## Reproduction and artifacts

- [Evaluation protocol](PROTOCOL.md)
- [All aggregate metrics, ranking scores and reliability bins](evaluate.json)
- [Prediction lock and model checksums](predict.json)
- [Reference eligibility decisions](eligibility.json)
- [Extra predictor training results](fit_extra.json)
- Cloud run: `/runs/cs467-generalization-eval-20261028-v1` on Modal volume `cs467-public-outcomes-20261023`. Raw questions, answers, features and fitted weights remain there.
