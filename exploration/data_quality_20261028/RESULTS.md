# Better training data improves pre-generation success prediction

28 October 2026. Fixed Qwen3-8B; all generation and feature extraction ran on Modal H100s.

## Main findings

1. **Useful difficulty coverage improves transfer.** With 796 training questions and 1,592 answers per method, the mixed dataset reduces test probability loss by 17.0% versus word problems alone and 14.7% versus easy math alone. On the excluded counting/probability family, the reduction versus word problems is 22.1%.
2. **The predicted probabilities become more accurate.** On counting/probability, the mixed-data predictor forecasts 87.5% success and observes 86.7%. The historical MMLU predictor forecasts 75.9% on those same questions.
3. **Question coverage is a productive use of the answer budget.** At 2,388 training answers, using 2,388 distinct questions once gives test loss 0.2672, versus 0.2804 for 1,194 questions answered twice: 4.7% lower loss.
4. **Auditing found actionable data fixes.** Corrected percentage-unit grading and removed four ambiguous training word problems before fitting. The checker correction changed 18 training and six development answer labels.

## Dataset and collection

- 3,160 questions and 9,360 generated answers: 2,400 training questions with two answers each; 260 development and 500 test questions with six answers each. The cleaned training pool has 2,396 questions.
- Training sources: GSM8K and five MATH topics—algebra, intermediate algebra, number theory, prealgebra, precalculus. The MATH pool contains 800 level-1/2 questions and 800 level-3/4/5 questions.
- Development includes 60 excluded geometry questions. Test includes 250 new questions from trained math families, 100 GSM8K questions, and 150 excluded counting/probability questions. Official test questions stay outside training and development.
- Fixed checkpoint revision `b968826d9c46dd6066d109eabc6255188de91218`; thinking disabled; temperature 0.7, top-p 0.8, top-k 20; 8,192 output-token limit. Prompt explicitly requests a boxed final answer.
- Reference-answer parsing, duplicate removal, pilot-question exclusion, pinned dataset revisions, recorded seeds, and question-level splits are implemented in the collection pipeline.
- All 9,272 outputs that reached their normal stop had a parseable final answer. Another 88 reached the length limit; stopping reason and answer grade are recorded separately.

## Matched training-data comparison

Each method below uses 796 questions and 1,592 answers. Inputs are the same layer-24 representation type, followed by a regularized linear probability predictor. Regularization is selected on development questions. Loss is negative log likelihood (NLL): a score of probability prediction quality, where lower is better. Ranking is AUROC: higher is better, with 0.5 for chance ordering.

| Training examples | All 500 test questions: loss | Familiar math: loss | New counting/probability: loss | Overall ranking |
|---|---:|---:|---:|---:|
| Word problems only | 0.3260 | 0.3561 | 0.3419 | 0.820 |
| Easy math only | 0.3173 | 0.3449 | 0.3125 | 0.832 |
| Harder math only | 0.2753 | 0.2890 | 0.2659 | 0.829 |
| Easy + harder math | 0.2851 | 0.3018 | 0.2824 | 0.830 |
| Word problems + easy + harder math | 0.2705 | 0.2923 | 0.2663 | 0.846 |

The mixed recipe contains 398 word problems, 199 easy math questions, and 199 harder math questions. Harder math alone also performs well: it supplies varied failure examples while preserving many successes. In the full 800-question source pools, easy math produced 38 failures and harder math produced 278 failures from 1,600 answers each.

## Coverage versus repetition

| Recipe | Questions | Answers per question | Total training answers | Test loss | Test ranking |
|---|---:|---:|---:|---:|---:|
| More questions, one answer each | 2,388 | 1 | 2,388 | 0.2672 | 0.847 |
| Fewer questions, two answers each | 1,194 | 2 | 2,388 | 0.2804 | 0.838 |

The two sampled training answers have the same correctness outcome on 93.9% of eligible questions. Broader coverage adds new problem structures; many second answers repeat an already observed outcome. Both conditions cover the same three source/difficulty pools in equal proportions. The broader condition uses the first sampled answer for every question. Evaluation uses all six answers to each test question.

## Full-data and feature comparisons

| Method | Training questions | Development selection loss | Test loss | Test ranking |
|---|---:|---:|---:|---:|
| Historical MMLU predictor | 6,741 | 0.3799 | 0.3517 | 0.817 |
| Constant training success rate | 2,396 | 0.4435 | 0.3730 | 0.500 |
| All math | 1,600 | 0.2848 | 0.3075 | 0.822 |
| All cleaned data, layer 24 | 2,396 | 0.2759 | 0.2863 | 0.831 |
| All cleaned data, final layer | 2,396 | 0.2961 | 0.2704 | 0.845 |
| Length/count features | 2,396 | 0.3836 | 0.3506 | 0.716 |
| Word-frequency features | 2,396 | 0.3904 | 0.3871 | 0.672 |
| Before percentage-label correction | 2,396 | 0.2781 | 0.2876 | 0.825 |

The development-selected model is `all_data`: 2,396 questions, layer-24 features, C=0.01. Its test probability loss is 18.6% lower than the historical MMLU predictor on the same new questions. The historical predictor was trained on the earlier released answering records; all new-data conditions share the recorded collection policy.

The data-size results point to regularization as the next fitting refinement. The full layer-24 head selected C=0.01 from development data, while the mixed and broader one-answer heads selected C=0.001. A smaller C penalizes large fitted weights more strongly. Those more strongly regularized heads transfer well. Future model selection will compare performance across several held-out training families to favor settings that work consistently across families.

## Paired comparisons

Intervals below resample test questions, keeping all six answers together. They compare loss on identical questions. Negative differences favor the first method.

| Comparison | Mean test-loss difference | 95% interval |
|---|---:|---:|
| Mixed − word problems | -0.0555 | [-0.0795, -0.0331] |
| Mixed − easy math | -0.0468 | [-0.0685, -0.0264] |
| More questions once − fewer questions twice | -0.0132 | [-0.0248, -0.0015] |
| Full cleaned data − historical MMLU | -0.0653 | [-0.0976, -0.0286] |

## Data decisions to carry forward

- Keep a mixture of word problems and math, including substantial coverage of harder mathematical structures. These provide informative successes and failures.
- Spend the next training-answer budget primarily on more distinct questions. Continue repeated answers on evaluation questions to estimate success frequency.
- Keep the question-aware final-answer checker and ambiguity review in the data pipeline. Preserve original and corrected labels with their reasons.
- Use the successful mixed and broad one-answer predictors as baselines for the next collection. Compare regularization across held-out task families using development data.

## Reproduction

Code: `experiment.py` and `remote_run.py`. Protocol: `PROTOCOL.md`. Quality decisions: `quality_decisions.json` and `AUDIT.md`. Aggregate metrics: `evaluate.json`. All raw records, answers, vectors, and fitted heads remain on Modal in volume `cs467-public-outcomes-20261023`, run directory `/runs/cs467-data-quality-20261028-v1`.

Example checkpoints: `fits/all_data/model.joblib`, `fits/mixed/model.joblib`, `fits/breadth_budget/model.joblib`. The prediction files were fixed before final test scoring. The final evaluation verified that training/development labels were identical to those used during fitting.
