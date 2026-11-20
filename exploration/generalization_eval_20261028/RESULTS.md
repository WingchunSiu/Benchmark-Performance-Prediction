# Broader evaluation: what generalizes

28 October 2026

**Mixed training produces a substantial, repeatable improvement in predicting Qwen3-8B's success on new math questions. The final-layer predictor has the lowest average loss across this broader suite.**

We evaluated 17 predictors on **1,051 scored questions across nine test groups**, using four independently sampled Qwen answers per question. The questions cover easy word problems, familiar and unfamiliar math topics, competition math, advanced math, and science. All predictions were saved before the new answers were graded. All GPU work ran on Modal.

## The main data result

At the same training budget—796 questions, two answers per question—mixing word problems, easy math and harder math reduces probability loss by **29.9% overall** relative to word-problem training alone. The reduction is **34.7% across the five new-source groups** and **20.9% across fresh GSM8K/MATH groups**. Each test group receives equal weight.

Probability loss measures the quality of the predicted probabilities. Lower is better; these percentages describe a reduction in prediction loss.

| Test group | Word-only loss | Mixed-training loss | Reduction |
|---|---:|---:|---:|
| Fresh GSM8K | 0.143 | 0.127 | 11.0% |
| MATH: familiar topics | 0.367 | 0.313 | 14.5% |
| MATH: counting/probability | 0.343 | 0.304 | 11.4% |
| MATH: geometry | 0.553 | 0.368 | 33.5% |
| SVAMP | 0.249 | 0.232 | 7.0% |
| ASDiv | 0.107 | 0.101 | 5.5% |
| AIME 2024/25 | 1.487 | 0.533 | 64.2% |
| DeepMath | 0.649 | 0.572 | 11.8% |
| ARC science | 0.166 | 0.298 | −79.0% |

The overall loss difference is −0.135, with a 95% interval of [−0.161, −0.110], obtained by resampling whole questions. The strongest math gains are on geometry and AIME. The smaller ASDiv and counting gains have wider uncertainty relative to their size; all panel intervals are in [the tables](TABLES.md).

A direct benchmark forecast is easier to interpret: on **DeepMath, the mixed predictor forecasts 69.2% success and Qwen achieves 71.5%**. On the 113 DeepMath questions with mathematical-expression answers, the forecast is **70.2% versus 69.5% actual**. The remaining 30 questions have Yes/No answers; those are also reported separately in the metrics.

## Which predictor works best?

| Predictor | Average probability loss |
|---|---:|
| Full-data final-layer predictor | **0.305** |
| Mixed-training layer-24 predictor | **0.316** |
| Easy + harder math, layer 24 | 0.321 |
| Difference between success/failure mean vectors | 0.338 |
| Small neural-network predictor | 0.374 |
| Earlier MMLU-trained predictor | 0.395 |
| Word-only layer-24 predictor | 0.452 |
| Word-feature baseline | 0.470 |
| Length/count baseline | 0.473 |
| Qwen's spoken confidence | 0.488 |
| Constant training success rate | 0.545 |

The final-layer predictor uses 2,396 training questions; the mixed and easy-plus-harder predictors use 796. The full-data final-layer head, the class-mean method and the neural network use the same training records. Final-layer vectors include the model's final normalization; layer-24 vectors are taken before a final normalization.

The **simple predictors remain strong**. Data coverage and the choice of representation are currently more useful interventions than adding a hidden neural-network layer.

Science exposes an important difference. The full-data final-layer predictor forecasts **90.5%** success on ARC, against **96.0% actual**, and has loss **0.193**. The mixed layer-24 predictor forecasts **77.5%**. The full-data layer-24 head makes an especially large downward shift, forecasting about **6%**. This is a concrete reason to select training settings across several task types. A good result on held-out math alone can favor a predictor that behaves poorly on a different answer format.

At the same answer budget, more questions answered once and fewer questions answered twice have similar overall losses: **0.325 and 0.319**. Their strengths differ by source. Repeated labels therefore remain useful, especially for the repeated-attempt use case below.

## What the results suggest about training data

Our working explanation is that mixed training teaches the predictor a wider range of Qwen outcomes. Easy word problems mostly show success. Adding harder math supplies failures and intermediate success rates, so the predictor learns to lower its estimates for difficult questions. The AIME result is the clearest example.

AIME also identifies the next training target: the mixed predictor forecasts **45.9% success**, while Qwen achieves **23.3%**. The predictor orders AIME questions usefully—its ranking score is **0.857**, where 0.5 is random ordering—but its probability scale remains too high. We should add clean, genuinely difficult training questions and retain both successful and failed attempts.

## Repeated attempts give a second useful target

**Pass@4** means the chance of getting at least one correct answer in four attempts. On AIME, the mixed predictor's probability-based forecast is **87.1%**, while the observed pass@4 is **35.0%**. Qwen fails all four attempts on **39 of the 60 questions**.

The predictor assigns moderate probabilities to many questions that repeatedly fail. Turning those estimates into four-attempt chances amplifies the error. The useful distinction for training is between questions that consistently fail and questions whose answers vary between success and failure.

The next focused experiment should collect eight answers for a modest, diverse set of hard training questions. Compare the current single-attempt predictor with a predictor trained directly on whether a four-answer block contains a correct answer. Use disjoint question splits, the same model vectors and the same total answer budget. Evaluate both single-attempt forecasts and pass@4 on fresh questions.

## Evaluation policy going forward

1. **Keep three kinds of tests:** new questions from familiar task types; new sources of the same task; different task or answer formats. Report each separately and give test groups equal weight.
2. **Keep fixed comparisons:** constant probability, length/word features, spoken confidence, mixed layer-24 and full-data final-layer predictors. Include the class-mean and small neural-network methods as additional comparisons.
3. **Spend new training effort on the observed gaps:** hard competition-style math, advanced mathematical expressions, and a separate science/Yes-No training pool. Use several task types for development-set model selection. A development set is the data used to choose training settings.
4. **Use repeated answers deliberately:** preserve a broad question pool, with extra repeats on a fixed subset to learn persistent versus variable failures and train pass@4 directly.
5. **Keep independent final evaluation:** retain this run as a regression suite; reserve fresh questions or whole sources for the next final test. Freeze predictions before grading, audit references and answer formats, and report probability loss, actual versus predicted success, and pass@4.

## Data quality and reproducibility

We generated 4,240 answers for 1,060 questions. A reference-only check excluded seven DeepMath items that need different grading. The 23-outcome manual audit found two questionable source references, leaving 1,051 questions and 4,204 answers in the audited results. A systematic Yes/No normalization repaired 46 answer labels. The original predictions remained unchanged.

Using the original 1,053-question membership with the repaired checker gives average losses of **0.456 for word-only, 0.319 for mixed, and 0.309 for the final-layer predictor**. The audited values are **0.452, 0.316 and 0.305**. The findings are consistent across both views.

Raw questions, generated answers, vectors, fitted weights and audit records are stored on Modal at `/runs/cs467-generalization-eval-20261028-v1`, volume `cs467-public-outcomes-20261023`. Local files contain code and aggregate results.

- [Full result tables](TABLES.md)
- [Evaluation protocol](PROTOCOL.md)
- [Aggregate results](evaluate.json)
- [Original-membership sensitivity results](evaluate_official.json)
- [Audit decisions](finalize_audit.json)
- [Verification](verification.json)
