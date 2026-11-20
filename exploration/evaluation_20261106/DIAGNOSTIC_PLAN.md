# How to read the evaluation

Written before the new answers were graded. The predictor and all comparisons are fixed.

| Potential problem | Evidence available in this run | Limit on the conclusion |
|---|---|---|
| Training features | Compare the original head with frozen length/count and word-feature baselines. Inspect existing layer heads and descriptive feature distances. | Layer heads also differ in regularization. Distance does not establish a cause. |
| Data imbalance and coverage | Count failures by training cohort. Compare routine math, level-5 math and the two MMLU groups. | There is no balancing intervention. Natural high success is not itself a defect. |
| Overfitting or unsuitable development selection | Compare the same fixed heads across held-out groups. Retain the earlier mathematics-only selection record. | A test failure alone does not isolate overfitting. Feature count above training size is not proof of overfitting. |
| Distribution shift | Compare new questions across difficulty and subject groups. MMLU groups share source, option count and prompt template. | Subjects contain different questions. This does not isolate a causal domain effect. |
| Probability calibration | Compare mean predictions with mean outcomes. Inspect predefined probability bins and prediction quartiles. Report ranking separately. | Correct mean prediction does not establish accurate probabilities for every question. |
| Label or policy inconsistency | Check completion, missing boxes, parsing and truncation. Independently compare canonical MMLU letters. Inspect a bounded random sample. | Parser agreement does not establish that every reference is correct. Truncation is part of the fixed policy, not an automatic label error. |
| Evaluation uncertainty | Bootstrap whole questions. Preserve subject allocation and repeated answers. Report fixed-question rollout SE separately. | These intervals do not cover predictor retraining, all domains or all model families. |

## Statistical targets

The score forecast is the mean of the raw success probabilities. The observed score
is the mean of each question's sampled success fraction. Each question has equal
weight within its group. The overall summary weights the four groups equally.

Question-bootstrap intervals describe sampling questions from these source populations.
For MMLU, resample within subjects. Fixed-question rollout SE concerns repeated
independent answers to the exact selected questions. Do not treat the two intervals
as the same quantity.

NLL and Brier score the individual binary outcomes, using their equivalent grouped
form. Two sampled answers do not establish a question's exact true success probability.
AUROC concerns ranking, not mean score accuracy. Scores are bounded only when
computing NLL and Brier; aggregation uses raw probabilities.

The threshold-at-0.5 and first-answer-only calculations are descriptive checks.
They do not retrain a predictor or optimize a threshold on this test set.

## Follow the evidence

If the expanded science diagnostic does not reproduce the earlier 24-question result,
report that outcome. Do not preserve an earlier explanation by selecting subjects or
removing unfavorable cases. Any reference correction must have an independent
content-based reason and apply to every predictor.

No new weights, calibration parameters or hyperparameters are selected from this run.
This evaluation does not establish transfer to a smaller answering model or a new
checkpoint. Those remain separate evidence gaps.
