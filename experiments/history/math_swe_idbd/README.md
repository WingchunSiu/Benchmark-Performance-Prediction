# Data expansion and IDBD experiment

Started 30 October 2026. Main question: does broader same-solver supervision improve pre-execution success prediction, and does per-parameter learning-rate adaptation improve generalization further?

## Completed optimizer comparison: existing Qwen3-8B mathematics

2,396 audited training questions, 260 development questions, and 500 test questions. Each training question has two attempts; each development/test question has six. Features are the frozen solver’s final normalized layer. Hyperparameters use development labels.

| Method | Test log loss | Per-question frequency error | Unseen counting/probability log loss |
|---|---:|---:|---:|
| Training-average baseline | 0.3730 | 16.56 pp | 0.4076 |
| Existing regularized logistic head | 0.2705 | 12.52 pp | 0.2708 |
| Ridge, squared loss | 0.2795 | 13.54 pp | 0.2835 |
| Fixed-step LMS | 0.2777 | 13.22 pp | 0.2809 |
| Linear IDBD | 0.2796 | 13.35 pp | 0.2852 |

Per-question frequency error is the average absolute difference between a prediction and the observed success fraction across repeated answers. Log loss is a probability scoring rule, not an error percentage.

The existing regularized head is strongest in this controlled comparison. IDBD initially changed most feature learning rates very little. A development-only follow-up increased the meta-learning-rate range; theta=10 was selected, giving a wider spread of feature learning rates. The batch regularized head remains the primary method for the expanded experiment.

## Expanded Qwen3.5-9B experiment

4,000 training questions: 2,396 retained audited questions and 1,604 new DeepMath questions. All labels are regenerated with Qwen3.5-9B, thinking enabled, temperature 1.0, presence penalty 1.5 and an 8,192-token response budget. There are 460 development and 760 test questions. The planned 12,880 attempts consist of two per training question and four per development/test question.

The 5,220 question representations have been extracted on one Modal H100 in 243 seconds, including model loading. Raw records, generated answers, features, and fitted weights remain in the Modal volume.

The AIME panel is evaluation-only. Expanded training can include counting/probability through DeepMath, so the historical MATH counting panel is named explicitly rather than called an unseen-subject test. SWE provides the cross-domain comparison with 50 tasks and 795 valid scored attempts.

Compare math-only, SWE-only, and joint supervision with unchanged task folds. Joint training preserves both domains instead of discarding mathematics supervision. See PROTOCOL.md for selection rules, matched controls, and scoring.

## Execution

Cloud root: `/runs/cs467-math-swe-idbd-20261030-v1`, volume `cs467-public-outcomes-20261023`.

`remote_cpu.py --stage prepare|extract|existing_math|grade|fit|status` runs individual stages. `remote_run.py --stage pilot` checks generation; `remote_run.py --stage pipeline` completes collection, feature extraction, grading and fitting with resumable batches. Use `modal run --detach` for long stages.

IDBD reference: https://cdn.aaai.org/AAAI/1992/AAAI92-027.pdf

The training-only sampling check completed 24 attempts under each setting: coding settings gave 15 correct final answers, while the recommended general-thinking settings gave 18. Elementary word problems improved from 5/8 to 7/8. Both sets of raw attempts are archived; formal data use the general-thinking settings throughout.

## Fixed 8B heads on the existing broader evaluation

1,051 audited questions across nine panels. Apply the selected heads directly, with no additional fitting.

| Method | Equal-panel log loss | Mean panel forecast error |
|---|---:|---:|
| constant | 0.5447 | 14.28 pp |
| logistic | 0.3053 | 4.81 pp |
| ridge | 0.3184 | 6.02 pp |
| lms | 0.3189 | 5.95 pp |
| idbd | 0.3176 | 5.89 pp |

New 9B data include one manually corrected reference (two people each make nine cakes; required additional flour is1,400g rather than500g). See repair_reference.json. The historical 8B comparisons use the existing audited collection unchanged.
