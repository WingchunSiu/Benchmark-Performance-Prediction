# Reading model representations to predict its success

Date: 25 October 2026 (America/Los_Angeles). The representation experiment is complete. The answering model stayed fixed. The selected predictor uses the last prompt position from layer 24 of the 36-layer Qwen3-8B model, followed by a linear probability head.

## Main finding

Changing the internal layer gave a supported improvement on new questions from familiar subjects and on subjects excluded from predictor training. It required no new outcome labels, no larger head, and no changes to the answering model. Combining three layers also improved unseen-subject results, but did not beat the development-selected layer-24 readout. Averaging representations across user-input tokens did not help.

The math result is mixed. Layer 24 ranks successes and failures better, but its equal-subject probability loss is essentially unchanged. It underestimates the mean math success rate. Thus this is evidence for more useful internal representations, not a solved math-capability predictor.

## Fixed comparison

- Model: Qwen/Qwen3-8B, revision b968826d9c46dd6066d109eabc6255188de91218. No weight updates.
- Training: 6,741 questions from 41 MMLU subjects.
- Development: 793 questions from six different subjects; used to select regularization and representation.
- Unseen-subject evaluation: 3,090 questions from ten other subjects, including 411 math questions in abstract algebra, college mathematics, and high-school statistics.
- Familiar-subject evaluation: 2,439 separate questions from the 41 training subjects.
- Same question groups, historical outcomes, and non-thinking question wrapper as the previous study. Features contain neither answers nor correctness labels.
- Extracted outputs after decoder blocks 12 and 24, and final normalized output after block 36. Last-prompt-token and mean-user-content positions were cached. Mean-user-content excludes chat markers but includes the supplied question instructions and options.
- All normalization fitted on training examples only. Logistic-regression regularization chosen from C = 0.00001, 0.0001, 0.001, 0.01 on equal-subject development loss.
- Candidate and prediction hashes were locked before evaluation labels were read by this experiment.

## Results

NLL means negative log likelihood: a probability prediction loss, lower is better. It penalizes confident wrong predictions strongly. This table averages loss equally across subjects, rather than letting larger subjects dominate.

| Representation | Head parameters | Development NLL | Familiar-subject NLL | Unseen-subject NLL | Unseen-math NLL |
|---|---:|---:|---:|---:|---:|
| Final layer, last position (baseline) | 4097 | 0.45102 | 0.45720 | 0.47135 | 0.41740 |
| Layer 12, last position | 4097 | 0.47048 | 0.50321 | 0.50675 | 0.42759 |
| Layer 24, last position (selected) | 4097 | 0.42278 | 0.42533 | 0.45602 | 0.41730 |
| Average standardized layers, last position | 4097 | 0.42832 | 0.43261 | 0.47468 | 0.42124 |
| Concatenate three layers, last position | 12289 | 0.42502 | 0.42508 | 0.46059 | 0.40910 |
| Final layer, mean user-content positions | 4097 | 0.46090 | 0.48354 | 0.50167 | 0.42408 |
| Three layers, mean user-content positions | 12289 | 0.45047 | 0.46226 | 0.48877 | 0.42554 |

A concatenation retains all three vectors and has three times as many head weights. The layer-average and individual-layer heads have exactly the baseline number of weights. The selected layer-24 head and the baseline both chose C = 0.0001. The selected head improves nine of ten unseen subjects; abstract algebra is the exception.

## Uncertainty for the selected method

Negative differences favor layer 24. Intervals resample held-out questions within subjects, or resample subject means. Fitted models remain fixed; these intervals do not include all training-set or research-selection uncertainty.

| Evaluation | NLL difference vs baseline | 95% interval, fixed subjects | 95% interval, subject resampling |
|---|---:|---|---|
| id_test | -0.03188 | [-0.03952, -0.02415] | [-0.03996, -0.02318] |
| ood_test | -0.01533 | [-0.02291, -0.00753] | [-0.02482, -0.00337] |
| math_test | -0.00010 | [-0.01496, 0.01422] | [-0.01786, 0.02503] |

## Ranking and probability scale

AUROC measures whether successful answers tend to receive higher predicted probabilities than failures: 0.5 is chance ordering and 1.0 is perfect ordering. It does not measure whether a probability such as 70% is numerically correct. The following rates and AUROC weight questions equally.

| Evaluation | Baseline AUROC | Layer-24 AUROC | Baseline mean prediction | Layer-24 mean prediction | Actual success |
|---|---:|---:|---:|---:|---:|
| id_test | 0.7741 | 0.8114 | 77.6% | 77.6% | 77.5% |
| ood_test | 0.7321 | 0.7523 | 63.0% | 62.9% | 64.2% |
| math_test | 0.7113 | 0.7380 | 79.3% | 77.7% | 84.7% |

## What this changes in our hypothesis

The evidence supports a narrower claim than “more layers are always better”: final-layer vectors are not the most useful readout for this prediction task. A different existing layer exposes signals that a small trained predictor can use more effectively. This is compatible with the hypothesis that the final layer is specialized for the immediate language-output objective. It does not establish a causal explanation for what each layer represents.

The prediction head learns from external correct/incorrect outcomes. It does not require the model to possess an already accurate verbal understanding of its own ability. Access to multiple positions or dimensions by itself is insufficient: pooling across the question was worse here.

## Reproduction and limits

This is exploratory reuse of previously studied historical data, not an untouched benchmark collected for this experiment. It evaluates one recorded answer per question. The full original generation policy is not documented, so it does not establish calibrated per-question pass@K or fully matched deployment behavior. All math questions here are multiple choice, not new free-response reasoning rollouts.

The old study reported baseline NLL 0.47755 on unseen subjects and 0.45929 on familiar subjects. This experiment re-extracted the final layer with the same settings but different batch shapes; BF16 numerical differences slightly changed development selection between near-tied regularization values. Its refitted baseline uses C=0.0001 instead of the old C=0.001, giving 0.47135 and 0.45720. Primary comparisons use the refitted baseline from the same extraction, not the weaker historical number. Vector cosine similarity to the old cache was 0.99985 at the median and 0.99747 at the minimum.

All data, feature arrays and model objects are stored on Modal at /runs/cs467-multilayer-success-20261025-v1. Local files contain source and aggregate results only. One H100 extracted the vectors in approximately 89 seconds after model loading; CPU workers trained the linear heads. This is not an end-to-end compute saving measurement.

An initial extraction attempt stopped before extracting features because of an incorrect assumed layer count (32); the pinned model config confirmed 36, and layer choices were corrected to 12/24/36 before any result selection.

Files: protocol.json, experiment.py, remote_run.py, extract.json, fit.json, lock.json, evaluate.json.

## Direct self-confidence comparison

To address whether the trained predictor can outperform the model’s stated confidence, the same frozen Qwen3-8B model was asked for a probability before solving each question. The confidence prompt was fixed once, requested an integer from 0 to 100, and supplied no reference answer or correctness outcome. The non-thinking model generated at most eight tokens greedily. This comparison was added after the representation study; the layer-24 candidate remained fixed, and no confidence-prompt search was performed.

Of 13,546 reports, 13,537 were parsed successfully; 13,128 of the valid reports (96.98%) were exactly 85%. The nine missing reports used the training success rate. This near-constant response explains why the verbal estimates give little question-specific discrimination. It is evidence about this particular elicitation prompt, not all possible ways to obtain self-assessments.

The raw percentages were compared with a second baseline: a monotone probability adjustment fitted on all 6,741 training outcomes. This adjustment learns an overall level and slope while preserving the ordering of valid reports. It uses no development or evaluation outcomes. Predictions and calibration parameters were saved before this comparison loaded evaluation labels. The fitted intercept was 0.90944 and slope was 0.20639; neither reached its optimization bound.

| Evaluation | Raw self-report NLL | Training-adjusted self-report NLL | Layer-24 predictor NLL |
|---|---:|---:|---:|
| id_test | 0.54876 | 0.53219 | 0.42533 |
| ood_test | 0.54233 | 0.52589 | 0.45602 |
| math_test | 0.44198 | 0.45146 | 0.41730 |

These are equal-subject average losses. The corresponding ranking scores and mean probabilities on all 3,090 unseen-subject questions are:

| Method | AUROC | Mean predicted success | Actual success |
|---|---:|---:|---:|
| self_raw | 0.4938 | 84.8% | 64.2% |
| self_calibrated | 0.4938 | 78.0% | 64.2% |
| layer24 | 0.7523 | 62.9% | 64.2% |

The selected head reduces unseen-subject NLL by 0.06987 versus the adjusted verbal baseline, with a fixed-subject paired 95% interval of [-0.08508, -0.05456]. On math, the corresponding difference is -0.03415, interval [-0.06482, -0.00338]. This second comparison does not remove the main limitation: the selected head’s math loss is essentially unchanged relative to the previous final-layer head.

On math, the raw verbal estimate happens to match the overall mean (84.5% predicted versus 84.7% recorded success) while its AUROC is 0.4948. A correct average alone therefore does not establish useful predictions for individual questions. The layer-24 head has AUROC 0.7380 but underpredicts the mean at 77.7%. Better ranking and correct probability scale are separate requirements.

Collecting the confidence reports took approximately 173 seconds after model loading on a Modal H100. These are new confidence reports, not new solutions or correctness labels. The historical answering policy remains incompletely documented, which limits the interpretation of the confidence-versus-outcome comparison.

Files: self_protocol.json, self_confidence.py, self_report.json, compare_self.json. Exact prompts and probability-adjustment rules are in self_protocol.json.

## Decision

Use the layer-24 last-position linear predictor as the next baseline for this fixed model. Keep the answering weights unchanged. Do not adopt three-layer concatenation merely because it is more elaborate; it was not the development winner. Do not claim that math probability prediction is solved. The next focused experiment should address the probability mismatch on new, verifiable reasoning questions under a documented answering policy, retaining the representation and verbal-confidence baselines.

The EAGLE-inspired intuition has partial support: the choice of internal representation matters. The specific successful change here is reading one intermediate layer, not autoregressive drafting or simulating a reasoning trajectory. We have not trained an autoregressive prediction head.
