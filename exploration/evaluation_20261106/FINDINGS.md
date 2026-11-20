# Findings — November 6, 2026

The fixed-head evaluation is complete. It contains 800 new controlled-policy
questions and 1,600 sampled answers. These are fixed project subsets, not official
full-benchmark scores. The predictor weights and answering policy were fixed.

## Main findings

1. **The large science overestimate did not repeat on this sample.** The final head
   predicts 89.26% success on MMLU science; observed success is 90.50%. Mean error
   is -1.24 pp, with a question-bootstrap interval of [-4.59, +2.40] pp. The earlier
   24-question pilot used validation questions; this run uses 200 official test
   questions from the same four subjects. They are different question sets and splits.

2. **Hard-math score overestimation remains.** Level-5 MATH is predicted at 73.51%
   versus 66.25% observed: +7.26 pp, interval [+2.19, +12.49] pp. AUROC is 0.731,
   interval [0.664, 0.794]. Question ranking is useful while the average forecast is high.

3. **The original final-layer head remains the strongest tested recipe overall.**
   Equal-group NLL is 0.3533, versus 0.4154 for length/count features, 0.4330 for word
   features, and 0.4433 for the training-rate constant. Mean absolute group score
   error is 2.82 pp, versus 8.34 pp for the constant. These are point comparisons;
   paired per-group intervals are in the full report.

4. **An accurate group mean does not establish strong question-level prediction.**
   On science, AUROC is 0.573 with interval [0.445, 0.694]. NLL is 0.3203 versus
   0.3150 for the constant; the paired difference interval includes zero. There is
   no clear gain over the constant in that group. Subject errors also differ:
   biology is underestimated by 7.1 pp and physics overestimated by 4.8 pp. These
   small subject results are descriptive and use pointwise intervals.

5. **Feature distance alone does not explain the score errors.** Science is farther
   from training vectors than level-5 mathematics under the recorded cosine/RMS
   summaries. Its average forecast is closer. This does not establish which features
   matter or why a head fails. The frozen layer-head comparison also changes regularization.

6. **Outcome checks found source-context concerns, not a canonical-letter parser failure.**
   All 686 canonical MMLU letter comparisons agree. Eight manually reviewed outcomes
   include two questions with missing context or unstated conventions. Retaining
   all 800 official-label items is the primary analysis. Removing those two items
   in a separate sensitivity changes each affected MMLU mean error by less than
   0.5 pp. The hard-math result is unchanged. The audit sample does not estimate
   a source error rate.

## Seven diagnostic categories

| Category | What the evidence currently says |
|---|---|
| Training features | The final-head recipe improves overall results over surface baselines. A particular layer or feature mechanism is not isolated. |
| Imbalance and coverage | Training has 393 failures in 4,792 answers. Easy mathematics contributes only 38 failures. The benefit of a balancing intervention remains untested. |
| Overfitting and development selection | The mathematics-selected layer-24 recipe transfers poorly. This does not by itself prove a specific overfitting mechanism. |
| Distribution shift | Performance differs by source, difficulty and subject. The earlier science pilot does not support a broad claim of systematic science overestimation. |
| Calibration | Positive hard-math mean error persists despite useful ranking. This is the clearest remaining score-prediction error in the new suite. |
| Label and policy consistency | Primary labels and policy are retained. Reference-context flags, parsing checks and truncation counts are reported separately. |
| Evaluation uncertainty | Question bootstrap, fixed-question rollout SE and first-answer sensitivity are reported. They do not cover new predictor training or arbitrary model families. |

The frozen predictor was not changed using these results. A smaller answering model
and new checkpoints remain separate evaluation gaps. The 8,000-question training
expansion remains paused.
