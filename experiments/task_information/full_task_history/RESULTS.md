# Task difficulty before full inference: complete-task and history comparison

**Core question: given a task and a target model, estimate how difficult that task is for the model without completing its full inference.**

This completed exploratory round reuses Qwen3-1.7B outcomes. It compares full-task representations and task-matched outcome memory with the established solver-state head across the retained mathematics, knowledge and instruction-following tasks. No new solver answer generation or per-query LLM API call.

## Fixed design

- Common eligible MMLU-Pro pool: 2,015 train and 168 source-dev questions. Prospective fit conflicts with retained legacy queries were excluded before fitting; all query tasks and original scores remain intact.
- Fixed queries: 600 covered MMLU-Pro, 512 subject-shift MMLU-Pro, 660 eight-subject MMLU-Pro, 413 IFEval, 172 IFBench, and 800 historical custom-protocol math/knowledge questions. These suites were previously inspected; this is regression/development evidence.
- The generic text encoder reads every complete serialized solver prompt. A rank-8 LoRA version learns from the same MMLU-Pro outcomes and selects its epoch on source dev only; it is then frozen for every support condition. Target IF labels never adapt this shared encoder.
- Full-task TF-IDF retains single-character words and numbers. Small task readers receive source-trained text features, a 64-dimensional label-independent lexical projection, and temperature/output-limit/thinking features. The solver-fusion reader also receives its own prefill vector.
- The history reader learns task-query/key representations and reads binary outcomes. Every training episode excludes its own canonical task from memory. Query tasks never enter training, development or history. A within-family history-label permutation at inference is reported as a separate reliance diagnostic.
- Same permitted label pool and support identities for all methods. Each available training family has equal total loss weight; binary pass rates within families remain natural. Family IDs are used only for weighting, splitting and evaluation.
- Source-only: MMLU-Pro labels. Mixed: add 128 IFEval + 128 IFBench labels. Adaptation: MMLU-Pro + 128 other-IF labels + 0/8/32/128 target labels. Three nested support orders/optimizer seeds; at 128 labels the three conditions share identities and the leave-target settings alias mixed128.
- Selection uses only the same source dev. Every target support label counts; no target-dev/calibration labels are used. Reported means average three separate fits, not predictions from a larger union of support sets.

## Full comparison

Each cell is **NLL / within-group AUROC / group-score MAE in percentage points**. Lower NLL/MAE and higher AUROC are better. Subject/group weights are equal within a suite; different official and historical protocols remain separate.

### MMLU-Pro outcomes only

| Method | MMLU-Pro covered | MMLU-Pro subject shift | MMLU-Pro eight subjects | IFEval | IFBench | Legacy math / knowledge |
|---|---:|---:|---:|---:|---:|---:|
| Training rate | 0.692 / 0.500 / 4.3 | 0.705 / 0.500 / 7.9 | 0.701 / 0.500 / 11.4 | 0.747 / 0.500 / 25.4 | 0.623 / 0.500 / 26.6 | 0.723 / 0.500 / 15.5 |
| Solver linear | 0.618 / 0.700 / 2.1 | 0.655 / 0.670 / 7.6 | 0.673 / 0.620 / 9.4 | 0.679 / 0.511 / 11.7 | 1.390 / 0.445 / 60.3 | 0.886 / 0.613 / 27.6 |
| Full-task TF-IDF | 0.676 / 0.603 / 3.2 | 1.009 / 0.514 / 34.7 | 0.925 / 0.528 / 27.1 | 1.293 / 0.538 / 52.1 | 0.476 / 0.459 / 1.1 | 1.028 / 0.538 / 38.7 |
| Generic text linear | 0.669 / 0.614 / 2.8 | 1.509 / 0.531 / 47.7 | 1.023 / 0.519 / 24.0 | 0.704 / 0.548 / 4.0 | 0.761 / 0.576 / 27.5 | 0.829 / 0.541 / 14.2 |
| Outcome-trained text linear | 0.673 / 0.600 / 2.8 | 0.805 / 0.549 / 22.1 | 0.731 / 0.577 / 14.3 | 0.663 / 0.533 / 14.3 | 0.567 / 0.503 / 17.3 | 0.668 / 0.567 / 10.5 |
| Task reader | 0.680 / 0.588 / 4.4 | 0.739 / 0.553 / 15.7 | 0.712 / 0.567 / 12.4 | 0.676 / 0.522 / 14.0 | 0.674 / 0.498 / 29.2 | 0.681 / 0.578 / 11.3 |
| Task + history | 0.683 / 0.590 / 3.4 | 0.740 / 0.565 / 15.1 | 0.713 / 0.573 / 11.4 | 0.671 / 0.534 / 14.5 | 0.669 / 0.500 / 29.4 | 0.674 / 0.594 / 11.1 |
| Task + history + solver | 0.637 / 0.693 / 3.3 | 0.659 / 0.651 / 6.2 | 0.673 / 0.632 / 10.3 | 0.622 / 0.501 / 5.9 | 0.867 / 0.416 / 43.2 | 0.673 / 0.592 / 12.4 |

### Add both 128-label IF support pools

| Method | MMLU-Pro covered | MMLU-Pro subject shift | MMLU-Pro eight subjects | IFEval | IFBench | Legacy math / knowledge |
|---|---:|---:|---:|---:|---:|---:|
| Training rate | 0.692 / 0.500 / 4.2 | 0.704 / 0.500 / 7.8 | 0.700 / 0.500 / 11.4 | 0.744 / 0.500 / 25.1 | 0.626 / 0.500 / 26.9 | 0.721 / 0.500 / 15.2 |
| Solver linear | 0.639 / 0.681 / 2.1 | 0.681 / 0.581 / 5.5 | 0.676 / 0.622 / 9.7 | 0.736 / 0.533 / 8.9 | 0.540 / 0.640 / 10.4 | 1.091 / 0.660 / 41.5 |
| Full-task TF-IDF | 0.680 / 0.576 / 2.9 | 0.937 / 0.521 / 31.9 | 0.889 / 0.510 / 25.7 | 0.693 / 0.548 / 8.6 | 0.416 / 0.777 / 10.4 | 0.735 / 0.585 / 17.4 |
| Generic text linear | 0.686 / 0.546 / 2.6 | 0.741 / 0.508 / 12.9 | 0.726 / 0.478 / 12.8 | 0.688 / 0.526 / 18.4 | 0.565 / 0.500 / 18.8 | 0.694 / 0.573 / 13.4 |
| Outcome-trained text linear | 0.684 / 0.562 / 2.5 | 0.742 / 0.513 / 13.1 | 0.725 / 0.519 / 12.8 | 0.683 / 0.529 / 18.0 | 0.561 / 0.503 / 18.5 | 0.699 / 0.570 / 14.2 |
| Task reader | 0.680 / 0.583 / 3.3 | 0.738 / 0.526 / 12.9 | 0.756 / 0.543 / 15.6 | 0.756 / 0.528 / 20.7 | 0.521 / 0.562 / 12.6 | 0.746 / 0.553 / 16.4 |
| Task + history | 0.669 / 0.606 / 3.1 | 0.703 / 0.575 / 11.1 | 0.710 / 0.579 / 11.9 | 0.797 / 0.548 / 16.9 | 0.536 / 0.613 / 10.4 | 0.809 / 0.545 / 16.7 |
| Task + history + solver | 0.636 / 0.686 / 2.4 | 0.678 / 0.610 / 6.3 | 0.722 / 0.623 / 15.2 | 0.712 / 0.528 / 16.1 | 0.485 / 0.619 / 8.3 | 0.957 / 0.608 / 36.0 |

## History reliance diagnostic

Same trained weights; permute memory outcomes within each source family while preserving its pass rate. Cells are **normal NLL → permuted-history NLL**. This changes predictor evidence only; official solver tasks and outcomes stay fixed.

| Condition / reader | MMLU-Pro covered | MMLU-Pro subject shift | MMLU-Pro eight subjects | IFEval | IFBench | Legacy math / knowledge |
|---|---:|---:|---:|---:|---:|---:|
| mmlu_only / Task + history | 0.683 → 0.681 | 0.740 → 0.734 | 0.713 → 0.709 | 0.671 → 0.677 | 0.669 → 0.662 | 0.674 → 0.677 |
| mmlu_only / Task + history + solver | 0.637 → 0.648 | 0.659 → 0.668 | 0.673 → 0.677 | 0.622 → 0.645 | 0.867 → 0.772 | 0.673 → 0.671 |
| mixed128 / Task + history | 0.669 → 0.670 | 0.703 → 0.709 | 0.710 → 0.712 | 0.797 → 0.766 | 0.536 → 0.532 | 0.809 → 0.776 |
| mixed128 / Task + history + solver | 0.636 → 0.642 | 0.678 → 0.683 | 0.722 → 0.716 | 0.712 → 0.708 | 0.485 → 0.487 | 0.957 → 0.888 |

## Compute and verification

- Source task-encoder training: 579.7 seconds; selected epoch 2/8; 1,149,697 trainable parameters.
- Complete-prompt encoder component: 12.89 ms/question on the fixed training-task timing set, A100, batch eight. Excludes loading/tokenization/network. Maximum input length: 2,044 tokens; no truncation.
- 240 locked prediction vectors. All predictions precede query-label scoring in this round. 10 verification checks pass; maximum metric replay difference 8.8e-09.
- Raw tasks, binary labels, responses, arrays, adapters, transforms and small-model weights remain on Modal volume `cs467-public-outcomes-20261023`, under `/runs/cs467-general-task-prediction-20261119-v1/execution`. Local outputs contain code, configuration, aggregate results and figures.
- Original reported 8B results remain in their original studies. This round fits 1.7B-target predictors only.

## Reproduction

```sh
bash experiments/task_information/full_task_history/run.sh
```

The registered training/scoring source is preserved for the frozen run. The wrapper uses a scalar-safe JSON verification exporter; model fits, predictions and metric formulas are unchanged.

[Registered design](protocol.json) · [All methods, budgets and seed results](evaluate.json) · [Verification](verify_execution.json)

## Interpretation

- The source-only solver head remains strongest on the three MMLU-Pro comparisons: NLL 0.618 / 0.655 / 0.673. Adding full-task text and history gives 0.637 / 0.659 / 0.673 in the fusion reader; no overall replacement is selected.
- Outcome training changes the text representation usefully in some shifts: generic text-linear subject-shift NLL falls from 1.509 to 0.805. It remains above solver-linear 0.655. Report both parts of this comparison.
- Source-only fusion improves IFEval probability loss (0.679 to 0.622) and score error (11.66 to 5.94 pp), with AUROC 0.501. This gain concerns probability scale; per-question discrimination remains weak in that suite.
- With both IF support pools, TF-IDF reaches IFBench NLL 0.416, versus solver-linear 0.540 and fusion 0.485. On the other retained suites, the same mixed training recipe has visible regressions. More source coverage does not give a uniform improvement here.
- Explicit history has mixed effects relative to its task-reader control. Preserve the complete normal/permuted-memory table and adaptation curves; do not promote one favorable result as a general history-reader win.

![All retained suites](figures/full_comparison.png)

![Predicted and actual group scores](figures/group_score_forecasts.png)

![Adaptation curves](figures/adaptation_curves.png)

## Frozen-prediction diagnosis and midterm comparison — November 26

The user asked whether current NLL is driven by a small confident-error tail or by weak question-level separation, and why the midterm result was stronger. We recorded the competing explanations and fixed diagnostics before loading the per-question vectors for this analysis. This is a post-hoc analysis of previously inspected predictions. It adds no solver answers, GPU execution, predictor refits, prompt changes or new benchmark scores.

### Where the current MMLU loss comes from

Primary results use the unchanged `mmlu_only` solver-linear predictions from this study. Those predictions are identical across its three seeds. NLL and AUROC below average subjects equally; quartiles are formed **within each subject** and then averaged equally.

| Frozen 1.7B suite | Questions | NLL | Within-subject AUROC [95% question interval] | Actual success, lowest → highest predicted quartile | NLL from >=80%-confident wrong predictions |
|---|---:|---:|---:|---:|---:|
| Covered subjects | 600 | 0.6178 | 0.700 [0.660, 0.742] | 26.7% → 72.0% | 0.44% |
| Biology / physics shift | 512 | 0.6550 | 0.670 [0.625, 0.718] | 32.8% → 69.5% | 0.51% |
| Eight subjects | 660 | 0.6729 | 0.620 [0.577, 0.667] | 37.0% → 65.2% | 0.51% |

Confidence means `max(p, 1-p)`. No forecast in these three suites reaches 90% confidence. Predictions between 40% and 60% account for 37.5%, 63.7% and 52.1% of questions under the respective equal-subject weighting. Predictions below 80% confidence contribute **98.45%, 99.32% and 99.38%** of total NLL. The highest-loss 5% of questions within each subject contribute 10.90%, 8.79% and 9.12% of loss, respectively. These are loss-accounting slices; every original question remains in every official result.

The primary problem is therefore moderate separation across many questions, rather than a few extreme mistakes. There is useful ranking information: covered-subject quartiles have actual success 26.7%, 40.0%, 48.0% and 72.0%, versus forecasts 28.4%, 38.7%, 48.7% and 64.3%. Intermediate probabilities largely correspond to genuinely mixed outcomes in these groups. Making the probabilities more extreme is not a justified fix.

### How much can probability recalibration change?

As a diagnostic, fit a nonnegative-slope affine transformation of the frozen logit using five-fold cross-fitting **within each evaluation subject**. Each question is predicted by a calibrator that excludes that question; repeated answers stay together. This uses evaluation outcomes and subject identity for diagnosis, so it is not a deployable source-only method or a revised benchmark result.

| Suite | Frozen NLL | Cross-fit diagnostic NLL | Change [conditional 95% interval] |
|---|---:|---:|---:|
| Covered subjects | 0.6178 | 0.6195 | +0.0016 [−0.0079, +0.0110] |
| Biology / physics shift | 0.6550 | 0.6401 | −0.0148 [−0.0322, +0.0030] |
| Eight subjects | 0.6729 | 0.6701 | −0.0029 [−0.0226, +0.0187] |

The diagnostic leaves most loss in place. The shift-suite improvement is primarily biology: actual success is 59.8%, mean forecast 48.3%, and diagnostic NLL changes 0.659 → 0.625. A second biology sample in the eight-subject suite shows the same direction: actual 64.0%, forecast 47.1%, NLL 0.662 → 0.601. Physics in that latter suite is overestimated (47.5% versus 33.0%); economics is underestimated (44.7% versus 63.0%) and has AUROC 0.472. These patterns distinguish systematic subject offsets from weaker within-subject ranking.

Intervals resample questions within fixed subjects 1,000 times, conditional on frozen predictors and already fitted cross-fit outputs. They exclude predictor-training and calibrator-refitting variability. Small groups, such as the 40-question math slice, have wide ranking intervals; its AUROC is 0.537 [0.350, 0.720].

### Why midterm NLL was lower

A useful descriptive reference is the NLL obtained by reporting each evaluation group's observed success rate for every question in that group: its binary entropy. This reference uses the answers retrospectively; it is **not** an available forecasting baseline. It reveals the effect of different success/failure balances on the scale of NLL.

| Setting | Hindsight group-rate NLL | Frozen predictor NLL | Reduction relative to this reference | Mean within-group AUROC |
|---|---:|---:|---:|---:|
| Midterm 8B, nine historical groups | 0.3493 | 0.3053 | 12.6% | 0.784 |
| Official MMLU-Pro 1.7B, three covered subjects, n2100 | 0.6858 | 0.6195 | 9.7% | 0.697 |
| Official MMLU-Pro 8B, identical three subjects/questions, n2100 | 0.6102 | 0.5231 | 14.3% | 0.760 |

The original midterm **training-rate** constant remains 0.5447; it forecasts 91.8% success even on AIME. The hindsight reference above separates group prevalence differences from question-specific improvement and must not replace that recorded baseline. The training-rate reference for current source-only covered MMLU is 0.6923.

Several factors matter:

- **Outcome balance explains much of the raw NLL contrast.** Midterm's GSM8K, SVAMP, ASDiv and ARC groups have roughly 93%–98% success. A high-probability constant already has low loss there. Current 1.7B covered MMLU subjects have 41.5%–53.5% success, near the maximum-entropy region. The hindsight-reference difference (0.349 versus 0.686) is comparable to the raw predictor difference. This is an arithmetic comparison, not a causal decomposition of dataset difficulty.
- **Midterm also has real within-group signal.** Its mean group AUROC is 0.784 [0.748, 0.822]; MATH geometry reaches 0.869 and AIME 0.820. By contrast, ARC's NLL is only 0.193 with AUROC 0.527, illustrating how an easy group can look good on raw loss without useful ranking. Midterm is not uniformly strong across task types.
- **Solver size contributes in the matched covered-domain study.** On the same 600 official questions and n2100 fitting procedure, 8B has NLL 0.523 / within-subject AUROC 0.760, versus 1.7B 0.619 / 0.697. In the biology/physics shift, 8B has lower NLL (0.564 versus 0.659), but not higher within-subject AUROC (0.642 versus 0.667). Thus the supported size advantage is strongest in covered domains. These within-subject AUROCs differ from the pooled AUROC columns in the older training-scale table.
- **Tasks, prompts and decoding changed together.** Midterm trained on GSM8K/MATH and used chat-formatted custom boxed-answer prompts, temperature 0.7, an 8,192-token limit and four evaluation samples per question. Current MMLU uses the pinned official five-shot CoT prompt, temperature zero, a 2,048-token limit and one outcome. The existing comparison does not isolate one of these as the sole cause; formal benchmark protocols remain unchanged.
- **Repeated answers do not mechanically reduce NLL.** Binary cross entropy against a success fraction exactly equals the average loss against its constituent binary outcomes. Repeats can affect training supervision and measurement variance. The earlier equal-answer-budget comparison (2,388 questions once versus 1,194 twice) had NLL 0.325 versus 0.319, with its difference interval including zero.
- **The saved membership sensitivity is small.** Midterm's final-head NLL is 0.3053 on 1,051 audited questions and 0.3092 on the preserved 1,053-question original-membership view. That difference is much smaller than the current-versus-midterm gap. This view does not reverse every historical checker change; original custom-protocol artifacts remain separate from official MMLU results.

### Baseline-relative NLL and net log-score gain — November 26

The user requested one baseline-relative scoring rule for midterm and current results. Use three explicitly named references, with original group weights and memberships unchanged:

1. **Training-rate constant:** the original frozen training prevalence. This is an available baseline without evaluation outcomes. Improvement can reflect both recognizing easy/hard groups and distinguishing questions within a group.
2. **Hindsight group-rate constant:** the observed success rate within each evaluation subject/panel. This retrospective reference gives the constant the correct prevalence for each group. Remaining improvement measures net question-specific log-score value after that advantage has been removed.
3. **Cross-fit group-rate constant:** the previously saved five-fold rate estimate, excluding the evaluated question. This checks sensitivity to estimating the group rate; it still uses evaluation-label access and is a diagnostic.

For each reference, compute `gain = macro NLL_constant − macro NLL_predictor`, `relative reduction = gain / macro NLL_constant`, and `gain in bits = gain / ln(2)`. First average questions within each group, then average groups equally, then take the ratio. Do not average per-group percentages. These bits quantify net predictive log-score improvement, including the effect of probability errors; they are not a direct estimate of mutual information, all available task information, or a representation ceiling. Positive means better than the named constant.

#### Unified point comparison

| Setting | Predictor NLL | Training constant NLL | Reduction vs training constant | Hindsight group constant NLL | Reduction vs group constant | Net group-relative gain (bits) |
|---|---:|---:|---:|---:|---:|---:|
| Midterm 8B, nine groups | 0.3053 | 0.5447 | 43.95% | 0.3493 | 12.62% | +0.0636 |
| Current 1.7B, covered | 0.6178 | 0.6923 | 10.76% | 0.6858 | 9.91% | +0.0981 |
| Current 1.7B, subject shift | 0.6550 | 0.7049 | 7.08% | 0.6801 | 3.70% | +0.0363 |
| Current 1.7B, eight subjects | 0.6729 | 0.7009 | 4.00% | 0.6681 | -0.72% | -0.0070 |
| Official 8B, covered, n2100 | 0.5231 | 0.6291 | 16.85% | 0.6102 | 14.27% | +0.1256 |
| Official 8B, subject shift, n2100 | 0.5641 | 0.5990 | 5.83% | 0.5869 | 3.89% | +0.0330 |

The latest 1.7B head uses 2,015 eligible training rows after the existing overlap audit. The older matched-size study uses 2,100 rows for each solver. In that strictly matched study, 1.7B covered NLL is 0.6195, training-constant reduction 10.45%, group-constant reduction 9.68%, and net group-relative gain 0.0957 bits. Its shift values are 0.6591, 6.27%, 3.09%, and 0.0303 bits. Both matched 1.7B rows and all midterm training variants are retained in the aggregate JSON. Historical versus official datasets and answering policies still differ; this is a common scoring language, not a controlled comparison of methods on identical tasks.

#### Paired uncertainty and rate-estimation sensitivity

Use 2,000 question resamples within each fixed group, preserving a question's repeated answers. Each bootstrap recomputes its hindsight group rate and entropy. Predictors and original training priors remain fixed. Cross-fit-rate intervals hold the existing cross-fit forecasts fixed, so they exclude rate-refitting variability. All intervals exclude predictor-training variability and are pointwise.

| Setting | Group-relative gain, nats [95% interval] | Group-relative gain, bits [95% interval] | Reduction vs cross-fit group rate |
|---|---:|---:|---:|
| Midterm 8B, nine groups | +0.0441 [+0.019, +0.060] | +0.0636 [+0.027, +0.087] | 15.13% |
| Current 1.7B, covered | +0.0680 [+0.044, +0.088] | +0.0981 [+0.064, +0.127] | 10.39% |
| Current 1.7B, subject shift | +0.0252 [-0.002, +0.046] | +0.0363 [-0.003, +0.066] | 4.43% |
| Current 1.7B, eight subjects | -0.0048 [-0.037, +0.011] | -0.0070 [-0.053, +0.016] | 1.41% |
| Official 8B, covered, n2100 | +0.0871 [+0.059, +0.111] | +0.1256 [+0.085, +0.160] | 14.85% |
| Official 8B, subject shift, n2100 | +0.0229 [-0.005, +0.048] | +0.0330 [-0.007, +0.069] | 4.31% |

The eight-subject result is close to zero: −0.72% against the hindsight rate and +1.41% against the cross-fit rate; both corresponding gain intervals include zero. Its within-subject AUROC remains 0.620. The measured interpretation is ranking signal whose net probability-score benefit is small and sensitive to group-rate estimation, rather than evidence that all question information is absent.

#### What this changes in our interpretation

- **Midterm's advantage is smaller after accounting for group prevalence.** Its 43.95% improvement over the training constant becomes 12.62% over the group-rate reference. The training constant predicts 91.8% success even on the AIME group, whose observed rate is 23.3%. Learning which groups are easy or hard is useful for capability evaluation, but differs from distinguishing their individual questions.
- **Covered-domain prediction is a substantive positive result in both periods.** Midterm, current 1.7B covered, and 8B covered improve on the hindsight group constant by 12.6%, 9.9%, and 14.3%, respectively; all three absolute-gain intervals are above zero. Raw NLL 0.305 versus 0.618 therefore does not imply a twofold loss of question-specific predictive value. In absolute log-score units, the corresponding gains are 0.064, 0.098 and 0.126 bits per question's binary outcome, with repeated outcomes averaged within question.
- **The main unresolved weakness is subject transfer.** Current 1.7B shift improves 3.7% over its group-rate reference; the eight-subject net improvement is approximately zero. The 8B shift value is 3.9%. Their hindsight-reference gain intervals include zero. The available training-constant comparisons are still positive: 7.1%, 4.0%, and 5.8%, respectively. Both statements matter: some forecasting value remains, while the additional within-group net benefit is less stable.
- **A loss difference is not pure ranking information.** The midterm word-only head has AUROC 0.791 but group-relative loss reduction −29.27%; probability errors offset its useful ranking. Mixed training has 9.42% group-relative reduction and final-layer full-data training has 12.62%. Keep AUROC and probability-scale diagnostics alongside NLL gains.

There is an exact arithmetic decomposition:

`training_constant_NLL − predictor_NLL = (training_constant_NLL − group_rate_NLL) + (group_rate_NLL − predictor_NLL)`.

For midterm this is `0.23940 = 0.19532 + 0.04408` nats. The first term is 81.6% of the total training-constant gap; for current 1.7B covered it is 8.7%. These fractions describe the gap between the two references, not a causal attribution of learned mechanisms. Report the available training baseline, the retrospective within-group diagnostic, and raw NLL together. Do not replace official results or promote any post-hoc diagnostic into a new method score.

[Protocol](relative_nll_protocol.json) · [CPU runner](relative_nll.py) · [All aggregates and group results](relative_nll.json) · [Figure/report builder](build_relative_nll_report.py)

All ten cases exactly reproduce the earlier point NLLs and constants. Source hashes are unchanged. This calculation used 13.3 seconds of remote CPU work, zero GPU, zero new answers, and zero predictor/calibrator fits. Remote results and source are under `execution/prediction_diagnostics_v1/relative_nll_v1` in the existing run. Raw arrays stay on Modal.

```sh
modal run experiments/task_information/full_task_history/relative_nll.py
python3 experiments/task_information/full_task_history/build_relative_nll_report.py
```

![Baseline-relative NLL and net log-score gain](figures/relative_nll.png)

### Updated interpretation and prior-experiment audit

The confident-tail hypothesis is not supported on the core MMLU suites. The broad-overlap hypothesis fits the observed loss distribution, modest ranking and small recalibration changes. Subject-specific probability shifts are an additional problem, particularly in biology, physics and economics. SFT, probability blending, and another calibration sweep are not the priority suggested by these findings.

**The proposed fixed-budget coverage experiment substantially repeats completed work and is withdrawn as the immediate next experiment.** A follow-up review of the full inventory, archived protocols/results, and both merged worktrees found the following direct precedents:

| Completed study | Matched-budget intervention | Relevant result |
|---|---|---|
| [Historical MMLU, October 24](../../history/robust_success/REPORT.md) | 1,000 labeled questions from 12 versus 41 subjects; ten other subjects held out; three fixed sampling seeds | Unseen-subject NLL 0.50459 → 0.48949; difference −0.01510, fixed-subject 95% interval [−0.02450, −0.00539]. |
| [Controlled math / midterm](../../controlled_math/generalization/RESULTS.md) | 796 questions, two answers each: GSM8K-only versus a mix of word problems, easy math and harder math | Nine-group NLL 0.4516 → 0.3164; 29.9% reduction under the historical custom protocol. |
| [Official MMLU-Pro, November 7](../../coverage_readouts/official_coverage/FINDINGS.md) | 600 math labels versus 200 math + 200 chemistry + 200 engineering; same 180-row dev; test on 256 biology + 256 physics, both absent from training/dev | 1.7B NLL 0.7232 → 0.6904, difference CI [−0.0798, +0.0123]; 8B 0.5897 → 0.5855, CI [−0.0371, +0.0280]. Both intervals include zero. Ranking point estimates improve, while 8B subject-score MAE worsens from 3.16 to 10.10 pp. |

The official study already tests the central hypothesis and controls proposed above: more subject coverage at the same label budget, the same predictor family, and further unseen subjects for evaluation, separately for 1.7B and 8B. Moving from three to more subjects would be an extension or replication under new conditions. It is not an untested general explanation to prioritize merely because the latest diagnosis shows weak separation.

Adjacent comparisons are also complete: [600/1200/2100-label scaling](../../coverage_readouts/training_scale/FINDINGS.md), [target-label support and cross-benchmark adaptation](../method_comparison/README.md), and [0/8/32/128 support in this full-task/history study](RESULTS.md). These measure label count or adaptation to a target source, which differ from equal-budget unseen-subject coverage. The specific proposal to include labels from additional current MMLU-Pro subjects while testing on independent questions from those subjects was not found as a completed run; that would be target-subject adaptation and would need its own scientific reason and budget accounting. It is not selected here.

**Current decision:** retain the frozen-prediction diagnosis and the completed coverage results together; do not queue another generic coverage, sample-size or architecture sweep. Existing data show that coverage can help, but its ranking and probability-scale effects vary across task/policy conditions. A future experiment needs a specific explanation for that variation and a discriminating control beyond “more subjects help.” No new training or label collection is launched by this audit. The useful measured starting point remains within-subject difficulty ordering, including the stronger covered-domain 8B official reference, with explicit subject-shift results before considering multi-turn extensions.

### Artifacts and replay

- [Diagnostic specification](diagnostic_protocol.json), [CPU-only runner](diagnose_predictions.py), [aggregate results](prediction_diagnostics.json), [figure script](plot_prediction_diagnostics.py).
- Remote diagnostic arrays remain in `/runs/cs467-general-task-prediction-20261119-v1/execution/prediction_diagnostics_v1`; no raw question, label or prediction vector was exported locally.
- All **19** original suite/method NLLs replay to within `2.3e-16`; all tracked source files are unchanged. Independent weighted-AUROC checks agree within `1e-12`. The remote computation took 12.2 seconds, with zero GPU use and no new solver answers.
- Primary source-only predictions are identical across seeds. The secondary mixed128 diagnostic uses the predeclared seed 467, rather than averaging its three slightly different fits. All six suites and both fitting conditions are retained in the JSON; the formal and historical protocols are not pooled into one score.
- Secondary IF/legacy results have different failure patterns. For example, source-only IFBench has AUROC 0.445 and cross-fit diagnostic NLL 1.390 → 0.477, approaching a rate-only forecast. This large probability-shift correction does not provide the missing ranking signal and does not change the core MMLU conclusion.

```sh
modal run experiments/task_information/full_task_history/diagnose_predictions.py
python3 experiments/task_information/full_task_history/plot_prediction_diagnostics.py
```

![Frozen prediction diagnostics](figures/prediction_diagnostics.png)

### Within-domain priorities and duplicate audit — November 26

The current priority is prediction on new questions within the fitted domain.
This section records a read-only audit and proposed next comparisons, not new
training results or a registered launch.

**Diagnosis.** Current 1.7B covered-domain AUROC is .700; matched-size 8B is
.760. The diagnostic within-group constant-relative NLL reductions are 9.91%
and 14.27%, respectively, with the different fitting pools documented above.
Both have useful item information. Covered-domain affine cross-fit calibration
changes NLL from .6178 to .6195 at 1.7B and .5231 to .5280 at 8B; both change
intervals include zero. The current priority is stronger item separation.

Calibration here compares prediction averages with observed binary-outcome
frequencies across different held-out questions. Each question can contribute
one outcome. Estimating a single question's stochastic success rate is a
different measurement, using repeated successes divided by attempts. Pass@k
instead measures at least one success in k attempts. Fitting a calibration map
uses separate calibration data; the existing query-cross-fit exercise remains
a labeled diagnostic.

**A decision-oriented illustration from existing aggregates.** In the 1.7B
covered set, take the lowest predicted quartile within each of the three
subjects: 150 of 600 questions, containing 110 failures and 40 successes.
Treating these as failures would have 73.3% failure precision and discard
40/280 = 14.3% of all original successes. Counts are computed from
`groups[*].prediction_quartiles[0]` and `groups[*].observed` in
`prediction_diagnostics.json`. This is descriptive arithmetic on prefill
predictions, not a selected deployment threshold or a multi-turn result.

| Candidate direction | Completed precedent | Implication for the next choice |
|---|---|---|
| More labels | [Training scale](../../coverage_readouts/training_scale/FINDINGS.md): 600/1200/2100 labels; two-solver covered NLL .5959/.5739/.5713 | Most gain occurred in the first doubling; another generic size sweep is not selected. |
| Separate domain heads | [Domain experts](../../coverage_readouts/domain_experts/FINDINGS.md), then the 2100-label extension | Separate weights are permitted, but tested experts did not improve the pooled reference. |
| Larger/nonlinear heads | [Benchmark-specific](../benchmark_specific/RESULTS.md): covered logistic .629/.698 NLL/AUROC versus MLP .638/.690; R-Drop and LightGBM also completed | Keep the matched comparisons; no new architecture sweep. |
| Layers and token pooling | [Official 1.7B layer study](../../coverage_readouts/layer_readout/FINDINGS.md), [token readers](../information_channels/FINDINGS.md), and [historical 8B study](../../history/multilayer_success/REPORT.md) | Official 1.7B intermediate layers gave no overall gain; historical 8B layer 24 improved familiar-subject NLL .4572→.4253. An official-policy 8B replication is a specific remaining comparison. |
| Future-confidence teacher | [Completed 8B pilot](../../history/future_qwen3/REPORT.md): outcome MLP NLL .4823 versus future+outcome .4821; teacher-only, smoothing and five-fold teacher cross-fitting included | Correct the earlier description as unrun. No clear incremental benefit in that custom-policy pilot. |
| Trajectory supervision | [SFT and behavior-mode experiments](../trajectory_supervision/RESULTS.md) | No consistent core ranking improvement; no new SFT iteration is selected. |
| Repeated labels | [Data recipe](../../controlled_math/data_recipe/RESULTS.md), [four-group follow-up](../../controlled_math/four_group_eval/RESULTS.md) | Repeats versus distinct questions already tested; repeats are not needed just to assess group calibration. |
| Real prefixes | [Prefix replay](../prefix_replay/RESULTS.md): 0/8/32/128 tokens on category shifts; K=32 gate failed | Completed adjacent experiment; no automatic restart as a multi-turn study. |
| Fitting variability | Learning curves used a fixed nested sample; existing loss intervals hold heads fixed; some studies average neural initializations and the baseline study tested a two-head blend | No completed experiment found separating training-question resampling from development-selection resampling for the current official linear baseline. This is narrower than claiming ensembles have never been tested. |

**First proposed comparison: fitting stability with cached features.**

- Hypothesis: finite training/development samples make some question ranks or
  regularization choices unstable, contributing to remaining loss. The repeated
  dev/test ordering reversals motivate this hypothesis; they do not establish it.
- Use current eligible training identities, fixed covered-domain regression
  questions, exact official labels, frozen features and the retained logistic
  family. Separately vary training questions at fixed regularization and
  development questions at fixed training data; then examine their combination.
  Resample within subjects by question. Refitting the deterministic logistic
  head with only a different random seed is not this experiment.
- Freeze the existing mean-loss penalty grid and all weighting/scaling choices.
  The full-task and benchmark-specific pipelines currently use reference_n=600
  and 2015, respectively; matching C_reference alone does not match the penalty.
  These differences must be reconciled before interpreting .618 versus .629 as
  variability or a method effect.
- Controls: the unchanged full-data baseline, single refits, and one prespecified
  uniform probability average of resampled fits, using the same unique labels.
  Record per-question probability/rank variability, NLL and within-subject AUROC.
- Prediction: a variance-reduction benefit, if present, is expected to be modest;
  current evidence does not justify a numerical magnitude. Stable predictions
  with no aggregate gain would lower the priority of this fitting explanation.
  NLL-only improvement would be recorded separately from improved ranking.
- Cost: cached-feature CPU fits, no new answers or model forward passes. This
  proposal has not been executed; repetition counts and selection rules must be
  fixed in the existing experiment protocol before running.

**Second proposed comparison: the historical 8B layer result under current conditions.**

- Hypothesis: layer 24 exposes outcome-relevant features more effectively than
  the final layer for the current 8B solver. Supporting evidence is the historical
  familiar-subject gain, including its matched-normalization follow-up; the
  historical math result and official 1.7B comparison give mixed evidence across
  policies/tasks. This is a replication/extension, not a new layer-probing method.
- Compare only layer 24 with final layer 36 on the current official 8B prompts,
  with matched normalization, feature dimension, labels, eligible training pool,
  regularization-selection rule and covered-domain question set. Re-extract the
  final layer as a numerical control. A changed eligible pool requires a matched
  final-layer refit, rather than direct comparison with the old n2100 number.
- Prediction: lower NLL accompanied by higher within-subject AUROC is plausible
  with limited confidence; the historical effect size is not a forecast for this
  different policy. If only probability scale changes, report that mechanism. If
  the bounded comparison gives no consistent gain, stop this layer extension.
- Cost: feature extraction and small-head fits using existing outcomes; no new
  solver answer generation. The current covered set is development/regression
  evidence. A later fixed-candidate confirmation requires auditing availability
  of unused same-domain questions before collecting labels.

Multi-turn remains a later extension of the same conditional-outcome target:
the prefix head outputs failure risk, and a separately selected stopping rule
thresholds that score. Evaluate the entire sequential rule's lost-success rate,
failure precision and saved remaining cost on complete held-out trajectories.
Useful ranking permits empirical threshold selection before global probability
calibration is solved; repeated checks must be assessed together.

### Completed 1.7B fitting stability — November 27

**Decision:** retain the original full-data logistic predictor. The registered average does not improve covered-domain NLL or ranking. Stop expanding resampling/ensembling as the immediate improvement route. Continue iteration on 1.7B; 8B remains deferred by the user.

[Pre-fit hypotheses and controls](stability_protocol.json) · [Aggregate results](stability_results.json) · [Fit lock](stability_fit.json) · [Runner](fit_stability.py)

#### Frozen design and replay

Use the original 2,015 training questions (695 chemistry, 700 engineering, 620 math), 168 development questions (59/60/49), and 600 covered-domain regression questions (200 each). Preserve cached complete-official-prompt features, solver policy, official outcomes, train-only scaling, and the retained mean-loss penalty grid: C_reference = .0001/.001/.01, actual C = C_reference × 600/2015. This is the full-task-history baseline; the separate benchmark-specific grid uses reference_n=2015 and is not substituted.

Fit all three penalties to the original training data and each of 50 stratified question-bootstrap training sets: 153 CPU fits. Independently draw 200 stratified development bootstraps, then cross the 50×200 combinations for selection. Refit the scaler within each training resample. Preserve outcome imbalance within each subject rather than outcome-stratifying. All choices and uniform probability averages were saved and hashed before reading query outcomes. The baseline reproduces with maximum prediction error 6.83e-15 and development-loss error 4.32e-14.

Four controlled arms distinguish training-sample sensitivity at fixed C, development-only selection, training resampling with fixed original development selection, and their full crossing. Bootstrap multisets contain repeated questions; this is sensitivity around the empirical pools, not 50 independently collected datasets. The 600 queries were already inspected before this experiment.

#### Where variability comes from

| Arm | Item probability SD, median / p90 (pp) | Mean within-subject rank correlation with baseline | Lowest-quartile overlap | NLL across resamples, mean ± SD |
|---|---:|---:|---:|---:|
| Train, fixed C | 5.84 / 7.67 | 0.913 | 79.6% | 0.6270 ± 0.0049 |
| Dev selection only | 1.92 / 4.32 | 0.993 | 97.9% | 0.6212 ± 0.0097 |
| Train + fixed dev | 5.99 / 7.83 | 0.911 | 79.3% | 0.6289 ± 0.0086 |
| Train × dev | 6.10 / 8.25 | 0.906 | 78.2% | 0.6334 ± 0.0115 |

The crossed per-question probability variance splits into training main effect **60.6%**, development main effect **14.6%**, and interaction **24.8%**. These shares concern refit/selection-induced prediction variance, not fractions of total prediction error.

Development-only resampling retains the original C_reference=.001 in 178/200 draws (89%); the remaining 22 choose .0001, and none chooses .01. The alternative .0001 model has query NLL .6488 versus .6178 for the original choice. This occasional change creates larger NLL dispersion even though it changes item ranks much less than training resampling.

Metric dependence matters: the factorial decomposition of **aggregate NLL variation** is 24.9% training, 33.3% development, and 41.7% interaction. Thus the pre-fit prediction that training sampling dominates is supported for item probabilities/ranks, not uniformly for every metric.

#### Does averaging improve the original predictor?

| Predictor | Macro NLL | Within-subject AUROC | ΔNLL vs baseline [conditional 95% interval] | ΔAUROC [conditional 95% interval] |
|---|---:|---:|---:|---:|
| Original full-data fit | 0.6178 | 0.7002 | — | — |
| Average: Train, fixed C | 0.6192 | 0.6987 | +0.0013 [-0.0002, +0.0030] | -0.0015 [-0.0058, +0.0024] |
| Average: Dev selection only | 0.6199 | 0.7001 | +0.0021 [+0.0007, +0.0036] | -0.0000 [-0.0017, +0.0016] |
| Average: Train + fixed dev | 0.6207 | 0.6983 | +0.0029 [+0.0009, +0.0050] | -0.0019 [-0.0066, +0.0024] |
| Average: Train × dev | 0.6250 | 0.6978 | +0.0072 [+0.0031, +0.0112] | -0.0024 [-0.0077, +0.0028] |

The primary fixed-C average improves over its average bootstrap member (.6270→.6192), but not over the original full-data fit (.6178). Its NLL change is +.00134 [−.00019,+.00296], and AUROC change is −.00150 [−.00580,+.00237]. Probability averaging removes the measured member variance, as confirmed by the exact Brier decomposition, without producing held-out improvement over the original fit. Every registered average has a higher NLL point estimate. The dev-only, reselected-training and joint-average NLL intervals lie above zero.

The paired intervals resample evaluation questions 2,000 times within subjects, conditional on the frozen averages. The resampling standard deviations in the preceding table summarize fitting/selection variability. They are different uncertainty quantities and are not combined into a total population confidence interval.

#### Per-subject check

| Subject | Baseline NLL / AUROC | Fixed-C average NLL / AUROC |
|---|---:|---:|
| chemistry | 0.6160 / 0.7175 | 0.6171 / 0.7175 |
| engineering | 0.6365 / 0.6443 | 0.6380 / 0.6413 |
| math | 0.6010 / 0.7387 | 0.6024 / 0.7372 |

Engineering has the weakest baseline ranking (.644), versus chemistry .717 and math .739. Averaging does not improve any subject NLL; chemistry AUROC ties the baseline and the other two decrease. The existing permitted-domain-head and layer experiments remain relevant precedents, rather than automatically becoming new proposals.

#### Compare predictions with results and update the explanation

- **Training sampling matters for individual predictions:** median probability SD is 5.84 pp and lowest-quartile overlap is about 80%. Development-only changes are smaller for item probabilities and ranks. The pre-fit directional expectation is supported for these measurements.
- **The current original penalty choice is stable and effective within the tested grid:** 89% of dev resamples retain it; no alternative penalty has better query NLL or AUROC in this registered comparison. Occasional stronger-penalty selection explains the dev-only loss jumps.
- **No averaging progress:** the forecast of at most modest gains is consistent with the data; the actual point estimates show no gain. Averaging recovers part of the degradation of bootstrap members but does not improve the original full-data head. Retain the original predictor and its established data/penalty rule.
- **Next decision:** lower the priority of more bagging, larger resampling counts, or selection-grid sweeps. The remaining question is which outcome-relevant information the 1.7B readout misses. A subsequent information/representation comparison needs a distinct hypothesis and controls beyond the completed layer, pooling, prefix and trajectory experiments. No second experiment or 8B work is launched by these results.

#### Verification and cost

All 9 artifact/numerical checks pass, including source immutability, baseline replay, selection replay, sklearn AUC parity, pre-outcome prediction locking, and both variance identities. Four local numerical tests pass. All 153 fits converge; maximum optimizer iterations = 76.

Measured remote fit work: 27.0 seconds; scoring: 3.0 seconds, on one 4-CPU worker. Startup/network overhead is additional. Zero GPU, zero new solver answers, zero new feature extraction. Raw resample identities, per-question forecasts, scalers and all fitted models remain at `/runs/cs467-general-task-prediction-20261119-v1/execution/fitting_stability_v1`. Local files contain aggregates, code, protocol and the exploratory figure.

![1.7B fitting stability](figures/fitting_stability.png)

## Completed 1.7B pre/post-answer diagnostic — November 27

**Scope:** a controlled endpoint diagnostic for the fixed Qwen3-1.7B solver. Post-answer arms observe the complete saved response, so their scores describe a privileged comparator. The deployable pre-answer reference and all official solver outcomes remain unchanged.

[Registered hypothesis and predictions](answer_state_protocol.json) · [Aggregates](answer_state_results.json) · [Extraction](answer_state_extract.json) · [Fit lock](answer_state_fit.json) · [Runner](answer_state.py)

### Hypothesis, precedents, and controls

The working hypothesis was that the selected prefill state exposes less readily learnable outcome information than the state after actual answering. The saved prediction was about −.020 macro NLL, lower Brier, with moderate-low confidence. The previously stated +.050 AUROC expectation was retained as auxiliary; the user clarified that the research target is predicting the outcome of each task–solver pair, not recovering a latent difficulty order. The primary support rule is ΔNLL ≤ −.010, its paired interval below zero, and lower Brier.

Completed related experiments were checked first: historical 8B future-confidence teacher/distillation, 1.7B short-prefix replay on shifted subjects, and trajectory SFT/behavior-mode supervision. This comparison specifically supplies the full-answer endpoint on the current 1.7B covered-domain data. It adds no new solver answers and does not restart those training branches.

All arms use the same 2,015 cleaned training questions, 168 development questions and 600 covered-domain queries (200 per subject). Prefill and post-answer heads each receive 2,048 normalized-state coordinates, train-only standardization and the same three-penalty logistic selection procedure. The prefill replay checks numerical consistency. Fusion retains both states; the length control appends observed response length with matched block energy. Length alone gets a separate three-point low-dimensional penalty grid. Exact definitions and grids are in the protocol. The queries were previously inspected and constitute regression evidence.

### Outcome prediction

NLL and Brier are primary probability-error measurements; accuracy uses the fixed .5 threshold. Score MAE averages absolute errors over subjects. AUROC is an auxiliary diagnostic. All entries average subjects equally.

| Arm | NLL | Brier | Accuracy | Subject score MAE (pp) | Auxiliary AUROC |
|---|---:|---:|---:|---:|---:|
| prefill_cached | 0.6178 | 0.2144 | 64.83% | 2.07 | 0.7002 |
| prefill_replayed | 0.6182 | 0.2145 | 64.67% | 2.07 | 0.7002 |
| post_answer | 0.5809 | 0.1947 | 69.83% | 3.13 | 0.7638 |
| prefill_plus_post | 0.5795 | 0.1971 | 71.33% | 2.70 | 0.7657 |
| prefill_plus_length | 0.6116 | 0.2121 | 66.33% | 1.80 | 0.7103 |
| length_only | 0.6587 | 0.2338 | 59.50% | 5.57 | 0.6367 |
| training_subject_constant | 0.6888 | 0.2477 | 55.67% | 3.27 | 0.5000 |

| Paired comparison, candidate minus reference | ΔNLL [95% CI] | ΔBrier [95% CI] |
|---|---:|---:|
| prefill_replayed__minus__prefill_cached | +0.00032 [-0.00027, +0.00091] | +0.00012 [-0.00015, +0.00039] |
| post_answer__minus__prefill_cached | -0.03697 [-0.07362, +0.00337] | -0.01969 [-0.03204, -0.00726] |
| prefill_plus_post__minus__prefill_cached | -0.03838 [-0.05797, -0.01807] | -0.01722 [-0.02557, -0.00869] |
| prefill_plus_length__minus__prefill_cached | -0.00623 [-0.01859, +0.00712] | -0.00229 [-0.00777, +0.00369] |
| length_only__minus__prefill_cached | +0.04085 [+0.01688, +0.06677] | +0.01948 [+0.00829, +0.03135] |
| post_answer__minus__prefill_plus_length | -0.03073 [-0.06611, +0.00706] | -0.01740 [-0.02962, -0.00508] |
| prefill_plus_post__minus__prefill_plus_length | -0.03214 [-0.04875, -0.01489] | -0.01494 [-0.02228, -0.00766] |

Intervals use 2,000 paired question resamples within the three fixed subjects, conditional on the fitted predictors. They do not measure total retraining uncertainty. Fits are deterministic; development choices are locked before the query outcome array is opened.

| Subject | Prefill NLL / accuracy | Post-answer | Prefill + post | Prefill + length |
|---|---:|---:|---:|---:|
| chemistry | 0.6160 / 62.5% | 0.5924 / 72.5% | 0.5905 / 72.5% | 0.6331 / 64.5% |
| engineering | 0.6365 / 67.5% | 0.6143 / 63.5% | 0.6098 / 67.5% | 0.6199 / 66.5% |
| math | 0.6010 / 64.5% | 0.5359 / 73.5% | 0.5380 / 74.0% | 0.5818 / 68.0% |

### Saved prediction versus observation

Observed post-minus-prefill ΔNLL is **-0.03697**, ΔBrier **-0.01969**, and auxiliary ΔAUROC **+0.06358**. The primary support rule is **not met**. Interpretation and the ensuing decision are recorded in the current research notes after inspecting the complete comparison, including the length and fusion controls.

The endpoint point estimates improve more than the saved −.020 NLL expectation, and Brier/accuracy intervals favor the endpoint. Its primary NLL interval nevertheless crosses zero, so the registered primary rule is not met. The predeclared fusion control has ΔNLL −.03838 [−.05797, −.01807], lower Brier and higher fixed-threshold accuracy. Fusion also improves NLL over the prefill-plus-length control: −.03214 [−.04875, −.01489]. All three subjects have lower NLL with either endpoint or fusion; endpoint-only engineering accuracy falls from 67.5% to 63.5%, while fusion retains 67.5%. The matched penalty grid favors post over pre in NLL at all three C values, so the point-estimate difference is not solely a different development choice.

**Belief update:** increase confidence that adding the saved post-answer state supplies useful outcome information to the current prefill-based predictor in this 1.7B readout/data setting. The strongest resolved NLL evidence is the registered secondary fusion contrast. The length control does not account for that gain. This localizes a useful information/representation difference; it does not establish which part can be obtained before answering. Retain the original deployable prefill head. Do not automatically start another SFT, scalar-teacher distillation or architecture sweep: their completed precedents remain relevant. The next method hypothesis should explain how to expose or learn the useful signal before completion.

Per-question prediction improvement and aggregate score accuracy are distinct observations: subject score MAE changes from 2.07 pp for prefill to 3.13 pp for endpoint and 2.70 pp for fusion. The official solver score is unchanged.

### Development selection and training gaps

An asterisk marks the development-selected penalty. Every candidate was locked before scoring; none is selected on query results. C_actual = C_reference × 600/2015.

| Arm | C_reference | Train NLL | Dev macro NLL | Query macro NLL |
|---|---:|---:|---:|---:|
| prefill_cached | 0.0001 | 0.6374 | 0.6265 | 0.6488 |
| prefill_cached | 0.001 * | 0.5764 | 0.6107 | 0.6178 |
| prefill_cached | 0.01 | 0.4598 | 0.6780 | 0.6394 |
| prefill_replayed | 0.0001 | 0.6373 | 0.6267 | 0.6489 |
| prefill_replayed | 0.001 * | 0.5763 | 0.6113 | 0.6182 |
| prefill_replayed | 0.01 | 0.4597 | 0.6787 | 0.6393 |
| post_answer | 0.0001 | 0.5992 | 0.6073 | 0.6130 |
| post_answer | 0.001 | 0.5483 | 0.5715 | 0.5851 |
| post_answer | 0.01 * | 0.4780 | 0.5625 | 0.5809 |
| prefill_plus_post | 0.0001 | 0.6016 | 0.6079 | 0.6153 |
| prefill_plus_post | 0.001 * | 0.5325 | 0.5776 | 0.5795 |
| prefill_plus_post | 0.01 | 0.4090 | 0.5925 | 0.5938 |
| prefill_plus_length | 0.0001 | 0.6304 | 0.6182 | 0.6362 |
| prefill_plus_length | 0.001 * | 0.5857 | 0.6062 | 0.6116 |
| prefill_plus_length | 0.01 | 0.4941 | 0.6420 | 0.6166 |
| length_only | 0.001 | 0.6798 | 0.6679 | 0.6854 |
| length_only | 0.1 | 0.6591 | 0.6439 | 0.6594 |
| length_only | 10 * | 0.6589 | 0.6436 | 0.6587 |

### Input integrity and execution

All 9 remote artifact/selection checks and 3 local numerical tests pass. Exact prompt joins cover all 2,783 rows; no answer is generated, rewritten or truncated. Saved answer text is re-tokenized, without inventing a terminal token. Empty answers: 0; maximum replay length: 4044 tokens. GPU inputs contain token IDs and provenance only; no gold/scorer/outcome fields. The same-shape suffix-replacement check leaves the prompt state exactly unchanged. Cached/replayed prefill cosine mean/min: 0.99995507/0.99936060. Original baseline maximum probability discrepancy: 5.55e-17.

One A100-80GB extraction took 163.8 seconds, processed 5,457,985 replay tokens and used 4.13 GiB peak allocated GPU memory. 18 CPU fits took 4.0 seconds; scoring took 1.4 seconds. Startup/image/network overhead is additional. All raw responses, token IDs, features, forecasts and fitted artifacts remain at `/runs/cs467-general-task-prediction-20261119-v1/execution/answer_state_v1` on Modal. No new 8B work.

Reproduce: `modal run experiments/task_information/full_task_history/answer_state.py --stage pipeline`, then `python3 experiments/task_information/full_task_history/build_answer_state_report.py`.

## Historical distillation audit and partial-execution opportunity — November 27

The user asks to revisit the 8B distillation pilot and consider prediction from a partial reasoning trace or a few completed interaction rounds, while retaining prefill-only prediction as the main inexpensive setting. This permits a bounded investigation of partial execution; the earlier prefix gate remains a completed negative result.

**Length audit registered before reading the new aggregates.** Hypothesis: the current covered-domain answers include enough long outputs for an observable fixed checkpoint to leave substantial decoding unfinished. The existing all-row median of 170 tokens and heavy upper tail suggest some opportunity at 64/128 tokens, but the query-specific amount is unknown. Confidence is moderate about remaining work, low about whether a predictor can safely identify it. Read only role, subject and response-token counts from the existing 2,783 answer-state input rows on Modal. Freeze checkpoints at 32/64/128/256. Report the fraction still unfinished and the fraction of all response tokens remaining, separately for train/dev/query and the three query subjects; no outcomes or new models. A token remaining fraction is a maximum opportunity if every unfinished answer were stopped, not achieved useful saving or wall-clock reduction. If most work is already done, deprioritize this corpus for early prediction; if substantial work remains, a bounded prediction comparison becomes informative. This metadata audit does not authorize a checkpoint/model sweep.

### What the 8B pilot actually trained

Audited historical [`fit_predictors.py`](../../history/future_qwen3/fit_predictors.py), [`extract_modal.py`](../../history/future_qwen3/extract_modal.py), fit diagnostics, validation layer diagnostics and locked test aggregates. The October pilot used Qwen3-8B thinking with stochastic sampling, 256 train / 64 dev / 128 test questions, two train/dev samples and four test samples per question. These differ from the current deterministic, official-protocol 1.7B setting; absolute NLL across the two experiments is not a method comparison.

- Frozen layer-24 residual vectors at the last prompt token and the final non-EOS generated token; train-only standardization and whitened PCA to 128 dimensions on each side.
- Post-answer teacher: logistic regression selected on dev rollout Brier. Five-fold **question-level** cross-fitting refitted scaling, PCA and the teacher inside each fold. Average its two out-of-fold predictions per training question into **one scalar**.
- Prefill student: LayerNorm → 64-unit GELU MLP → sigmoid, 8,577 trainable parameters. No transformer update, no matching of future hidden vectors, no answer-token reconstruction. Loss was outcome BCE plus λ times MSE to the teacher probability, λ ∈ {.25, 1, 4}. Teacher-only and ordinary label-smoothing controls were also run. Three training seeds, two learning rates, identical dev selection and calibration opportunities across arms.
- Training labels were empirical rates from two samples, not precise per-question success probabilities. Best epochs were around 12–16, followed by 20-epoch patience; there is no evidence here for simply extending the training horizon.

| 8B arm | Train NLL | Dev NLL | Test NLL | Test Brier |
|---|---:|---:|---:|---:|
| Outcome-only student | .3473 | .5462 | .48229 | .15453 |
| Future-confidence student (selected λ=4) | .4192 | .5261 | .48207 | .15396 |
| Teacher-only student | .4905 | .5241 | .49198 | .15817 |
| Post-answer teacher, observes each completed sample | — | .4718 | .46454 | .14297 |

Future-minus-outcome test Brier was −.00057, paired question-bootstrap 95% interval approximately [−.0104, +.0081]. Equal calibration opportunities and completed-only scoring did not produce a resolved gain. Ordinary smoothing did not improve test NLL (.48395). The validation-only layer comparison already tested layers 12/24/36: layer 36 had a better validation post teacher (.4401 NLL), but that teacher was not transferred to the locked test/student. This remains historical diagnostic evidence, not a newly established improvement.

**Interpretation, with evidence strength separated.** The observed train/dev gap makes limited independent questions and student generalization the first suspect. Distillation reduced fitting to the training outcomes and improved dev loss, but the change did not persist on held-out test questions. The teacher's modest test advantage and two-sample scalar target also limit the quality of additional supervision. These are plausible joint explanations, not isolated causal results. Frozen PCA may discard predictive directions, but this pilot did not compare full-state distillation. Stochastic realized-answer information is also different from question-level expected success; the estimated rollout Brier floor (.0254) is far below student Brier (.1545), so randomness alone does not explain the result. The pilot tested scalar soft-label learning on fixed features; it did not test teaching the transformer to construct a future-state representation.

### What the 1.7B endpoint does and does not measure

The endpoint readout is one final normalized vector at the last answer token, with a linear predictor. It is not a readout of every reasoning token, every layer or the full KV cache. Its training task remains final official correctness, with no gold answer in the input. Useful evidence can be distributed across positions, and a model can produce an incorrect answer without representing an explicit correctness flag at its ending. Thus 69.8% endpoint / 71.3% fusion accuracy is the performance of this particular readout and supervision budget, not the information ceiling of a completed trace. “Compression” is a possible explanation of poor accessibility, not an established mechanism. A small fixed selection of earlier states, contrasted with the current state at matched readout capacity, would directly test whether retaining trajectory history helps; generic pooling, extra layers and stronger prefill heads already have completed precedents.

The strongest observed update is that adding the endpoint to prefill improves NLL by .0384, beyond the response-length control. This raises the value of asking **when useful evidence becomes available**, while leaving the amount transferable to prefill as a separate empirical question.

### Completed remaining-decode audit

[`remaining_decode_audit.json`](remaining_decode_audit.json) was produced by [`remaining_decode_audit.py`](remaining_decode_audit.py), CPU-only, no new answers, labels, fitting or GPU. The input hash matches the original locked `inputs.jsonl`; split counts and monotonic/bounded token totals pass. [Modal execution](https://modal.com/apps/michaelxiao1219/main/ap-OH9HPSLGpn0ksSHRYZrQkf).

| Observable token checkpoint | Unfinished covered-query answers / 600 | Unfinished fraction | Remaining share of all response tokens |
|---|---:|---:|---:|
| 32 | 585 | 97.5% | 91.0% |
| 64 | 522 | 87.0% | 82.7% |
| 128 | 375 | 62.5% | 69.2% |
| 256 | 192 | 32.0% | 52.8% |

Query mean/median response lengths are 355.7/169 tokens. At 128 tokens the unfinished outputs have 393.8 tokens remaining on average. Heavy tails explain why a majority of token work remains even as many short answers finish. The saved expectation of a remaining-compute opportunity is supported. These are retokenized cached-text counts, not online timing or achieved savings; include prompt processing, state access and predictor overhead in any application comparison.

### Earlier proposed follow-up and subsequent execution

Status update: the user subsequently authorized Priority 1. Its frozen protocol and completed 64/128-token results appear below. Priority 2 and the multi-turn extension remain proposals. The original predictions and decision rules below are preserved.

**Priority 1: localize the gain in partial execution on 1.7B, within the fitted domain.** Working hypothesis: some of the endpoint's useful signal appears during reasoning, before the answer has finished. Predict a roughly .01–.02 NLL improvement at 128 tokens over the prefill control on the same unfinished tasks, with low confidence; this is a new, query-informed prediction, not an observed result. Use only K=64 and K=128 (128 primary), with the current 2,015/168/600 identities and unchanged official outputs. At each K, compare prefill, current state, and prefill+current state, with the same linear family and development budget. Match training/dev identities between each partial-state arm and its prefill control; retain the original full-training prefill as an additional practical reference. Explicitly report all counts and outcomes. The checkpoint eligibility flag is whether the response has already finished at K, not its future total length. Do not feed the unobserved suffix, final state or final length to the predictor. Keep completed-answer diagnostics separate from forecasts on unfinished answers; compare K values on a common unfinished subset only as a secondary diagnostic, since per-K populations differ.

**Key controls and decision:** unchanged prompt-only prediction on the same eligible tasks; same label budget; fixed K / observable elapsed length baseline; no outcome-driven checkpoint choice. A primary NLL improvement ≥.010 with a paired interval below zero and improved Brier supports this specific partial-state route. Fixed-threshold accuracy and score-estimation error are reported separately. A null result would make the useful endpoint signal appear later or remain inaccessible to this readout; it would not motivate blindly extending K. If one checkpoint works, then test a fixed, small history of states against the current-state readout to investigate the single-vector hypothesis. Existing pooling/head and trajectory-mode/SFT comparisons remain relevant controls, not new ideas.

This is an informed follow-up to the **completed** 600-train, shifted biology/physics prefix pilot: K=32 had ΔNLL +.0001, while K=128 had −.0181 with an interval crossing zero; 318/512 answers had already finished at 128. The new question uses larger existing in-domain supervision and the newly measured endpoint effect. These changes are explicit; a favorable result would require fresh confirmation before a final claim. Before fitting, freeze the exact input/eligibility/selection/reporting matrix in a protocol; this proposal starts no GPU extraction or head training.

**Priority 2: prefill-only transfer, conditional on a useful teacher.** If revisiting distillation, use the current 1.7B data and the stronger matched endpoint/fusion teacher, question-level out-of-fold teacher targets, and the existing full prefill features without the historical PCA bottleneck. Compare outcome-only, ordinary smoothing, matched scalar distillation, and teacher targets shuffled **within each outcome class**. The latter preserves generic success/failure-dependent softening while removing task-specific teacher alignment. Hypothesis: teacher supervision helps by supplying a task-dependent learning target, beyond label smoothing; confidence is low after the 8B result. Improvement over smoothing and the shuffled control would increase confidence in useful transferable supervision. No improvement would lower the priority of this scalar transfer route. Do not assume that predicting every coordinate of the future state is necessary, or that answer-token SFT is an untested solution. Updating an evaluator encoder to preserve a success-relevant teacher representation is a separate, more expensive hypothesis, not the first follow-up.

**Multi-turn extension:** apply the same target to the actual task/action/environment context available by round 3 or 4 and predict eventual success if the original policy and budget continue. Environment observations can supply evidence unavailable at the initial prompt. Register fixed observable rounds, not “half of the eventual run”; actual total duration is unknown online. For repeated stopping decisions, measure the whole-run false-stop rate and actual remaining work saved. For low-cost evaluation, measure probability/score error versus total compute; early-aborted runs do not become new official benchmark outcomes. [Doomed](https://arxiv.org/html/2607.06503v2) is a verified direct precedent for per-round hidden-state probes and episode-level success-retention control. This extension remains subsequent to a useful 1.7B starting point.

## Completed 1.7B partial-execution prediction — November 27

Registered [protocol](partial_execution_protocol.json), [runner](partial_execution.py), [aggregate results](partial_execution_results.json). Cached official Qwen3-1.7B trajectories, unchanged deterministic policy, original prompts and outcomes. No new answers, 8B work, teacher distillation or stopping-policy search.

**Saved hypothesis/prediction:** some endpoint evidence appears before completion; expect K=128 fusion minus matched prefill ΔNLL about −.010 to −.020. This magnitude was a judgment, not a theoretical estimate. The primary arm was selected before extraction: prefill+current at K=128, compared with prefill fitted on the same eligible training tasks. These previously inspected questions provide regression/development evidence.

### Cohorts and metrics

At each K, only responses still unfinished at K enter the forecast comparison. All three newly fitted arms share eligible train/dev/query identities and the same three-point regularization grid. Features contain exactly the original prompt plus the first K cached response tokens. Completed answers are counted separately. Macro metrics weight subjects equally; micro accuracy weights tasks equally.

**K=64:** 1766 train / 154 dev / 522 unfinished query. Query subjects: {'chemistry': 192, 'engineering': 168, 'math': 162}.

| Predictor | Macro NLL | Brier | Macro accuracy | Micro accuracy | Subject-score MAE (pp) | Auxiliary AUROC |
|---|---:|---:|---:|---:|---:|---:|
| constant | 0.6869 | 0.2468 | 54.45% | 54.60% | 4.36 | 0.5000 |
| prefill_full_training | 0.6313 | 0.2204 | 63.61% | 63.60% | 3.10 | 0.6727 |
| prefill_matched | 0.6380 | 0.2235 | 63.25% | 63.22% | 3.48 | 0.6633 |
| current | 0.6484 | 0.2283 | 61.63% | 61.69% | 1.28 | 0.6512 |
| prefill_plus_current | 0.6310 | 0.2200 | 66.18% | 66.09% | 3.06 | 0.6809 |
| privileged_endpoint_full_training | 0.5863 | 0.2002 | 70.81% | 70.88% | 3.81 | 0.7561 |

Original prefill and privileged endpoint references retain the original 2,015 training tasks; the latter reads the complete answer and is not an early predictor.

| Contrast | ΔNLL [95% CI] | ΔBrier [95% CI] | Δmacro accuracy (pp) [95% CI] |
|---|---:|---:|---:|
| current__minus__prefill_matched | +0.0105 [-0.0130, +0.0325] | +0.0047 [-0.0063, +0.0150] | -1.6167 [-5.9043, +2.9911] |
| prefill_plus_current__minus__prefill_matched | -0.0069 [-0.0173, +0.0029] | -0.0036 [-0.0084, +0.0009] | +2.9284 [+0.4805, +5.5621] |
| prefill_plus_current__minus__prefill_full_training | -0.0002 [-0.0114, +0.0109] | -0.0004 [-0.0055, +0.0047] | +2.5711 [-0.4732, +5.6180] |
| prefill_matched__minus__prefill_full_training | +0.0067 [+0.0016, +0.0119] | +0.0031 [+0.0007, +0.0055] | -0.3573 [-2.3957, +1.6391] |
| prefill_plus_current__minus__current | -0.0174 [-0.0315, -0.0020] | -0.0083 [-0.0148, -0.0011] | +4.5451 [+0.7622, +8.3711] |

Intervals use 2,000 paired within-subject question resamples conditional on the fitted heads; they do not include training-sample variability.

| Subject | n | Constant NLL | Original prefill NLL | Matched prefill NLL / accuracy | Current NLL / accuracy | Fusion NLL / accuracy |
|---|---:|---:|---:|---:|---:|---:|
| chemistry | 192 | 0.6883 | 0.6162 | 0.6257 / 62.5% | 0.6422 / 62.5% | 0.6138 / 64.6% |
| engineering | 168 | 0.6771 | 0.6513 | 0.6550 / 64.3% | 0.6568 / 61.9% | 0.6494 / 66.7% |
| math | 162 | 0.6952 | 0.6263 | 0.6333 / 63.0% | 0.6462 / 60.5% | 0.6298 / 67.3% |

Already completed at K=64: 78 answers, official success rate 67.95%. Their outcomes are not counted as successful early forecasts.

**K=128:** 1274 train / 115 dev / 375 unfinished query. Query subjects: {'chemistry': 156, 'engineering': 113, 'math': 106}.

| Predictor | Macro NLL | Brier | Macro accuracy | Micro accuracy | Subject-score MAE (pp) | Auxiliary AUROC |
|---|---:|---:|---:|---:|---:|---:|
| constant | 0.6784 | 0.2426 | 60.02% | 59.20% | 6.91 | 0.5000 |
| prefill_full_training | 0.6375 | 0.2230 | 63.57% | 63.47% | 5.33 | 0.6404 |
| prefill_matched | 0.6535 | 0.2292 | 64.62% | 64.53% | 5.93 | 0.6194 |
| current | 0.6577 | 0.2325 | 60.56% | 60.27% | 5.08 | 0.6113 |
| prefill_plus_current | 0.6443 | 0.2260 | 64.62% | 64.53% | 6.18 | 0.6467 |
| privileged_endpoint_full_training | 0.5860 | 0.2001 | 70.85% | 71.20% | 5.60 | 0.7488 |

Original prefill and privileged endpoint references retain the original 2,015 training tasks; the latter reads the complete answer and is not an early predictor.

| Contrast | ΔNLL [95% CI] | ΔBrier [95% CI] | Δmacro accuracy (pp) [95% CI] |
|---|---:|---:|---:|
| current__minus__prefill_matched | +0.0042 [-0.0294, +0.0371] | +0.0033 [-0.0113, +0.0178] | -4.0625 [-9.1289, +0.9813] |
| prefill_plus_current__minus__prefill_matched | -0.0092 [-0.0229, +0.0049] | -0.0032 [-0.0091, +0.0029] | +0.0000 [-2.8970, +2.7926] |
| prefill_plus_current__minus__prefill_full_training | +0.0068 [-0.0082, +0.0219] | +0.0030 [-0.0037, +0.0097] | +1.0529 [-2.4114, +4.7109] |
| prefill_matched__minus__prefill_full_training | +0.0160 [+0.0007, +0.0305] | +0.0062 [-0.0002, +0.0120] | +1.0529 [-2.1736, +4.3577] |
| prefill_plus_current__minus__current | -0.0134 [-0.0341, +0.0076] | -0.0065 [-0.0158, +0.0029] | +4.0625 [-0.3280, +8.4042] |

Intervals use 2,000 paired within-subject question resamples conditional on the fitted heads; they do not include training-sample variability.

| Subject | n | Constant NLL | Original prefill NLL | Matched prefill NLL / accuracy | Current NLL / accuracy | Fusion NLL / accuracy |
|---|---:|---:|---:|---:|---:|---:|
| chemistry | 156 | 0.7007 | 0.6166 | 0.6301 / 64.1% | 0.6742 / 57.7% | 0.6313 / 64.1% |
| engineering | 113 | 0.6553 | 0.6432 | 0.6672 / 63.7% | 0.6428 / 65.5% | 0.6479 / 63.7% |
| math | 106 | 0.6793 | 0.6527 | 0.6631 / 66.0% | 0.6560 / 58.5% | 0.6537 / 66.0% |

Already completed at K=128: 225 answers, official success rate 56.44%. Their outcomes are not counted as successful early forecasts.

### Saved prediction versus observed result

Primary observed ΔNLL **-0.00917**, 95% CI [-0.02292, +0.00492]. Registered support rule met: **False**. NLL and Brier improve over the original full-training prefill on the same cohort: **False**; practical NLL interval below zero: **False**.

### Interpretation and decision

The K=128 fusion point estimate (−.00917 NLL) is slightly smaller than the saved −.010 to −.020 prediction, and its interval includes zero. The matched-data comparison therefore does not satisfy the registered support rule. At K=64 the fusion improves fixed-threshold macro accuracy over matched prefill (+2.93 pp, interval [.48, 5.56]), while its probability-loss intervals include zero. Against the original full-training prefill, K=64 NLL is effectively tied and K=128 is higher. Retain the original prefill predictor as the practical probability-forecast baseline.

The matched prefill itself is worse than the original full-training prefill: at K=128, .65347 versus .63750 on the same 375 questions. Training had been restricted from 2,015 tasks to the 1,274 still unfinished at K. Fusion recovers part of that difference but does not outperform the original baseline. This observes the joint change in training size and task composition; it does not isolate which of those caused the difference. Partial-state information and utilization of existing labels both matter when judging a usable predictor.

All six arms selected C_reference=.001 on dev; that candidate also has the lowest query NLL within each registered three-point grid. The result is not rescued by another recorded penalty. Current-only states are worse than matched prefill at both checkpoints. K=128 fusion improves matched NLL in engineering and mathematics but not chemistry. These observations lower confidence in a strong early gain from this single-state readout, while preserving the evidence for useful completed-answer states. The complete-answer fusion reference still reaches .58598 NLL on the same 375 tasks, with its original full training pool. No longer-checkpoint, architecture or distillation run is started from this result.

### Same unfinished query population at both checkpoints

The following uses the 375 queries unfinished at 128 tokens. Each predictor retains its own registered eligible-training population and dev selection; differences are not a pure time intervention.

| Predictor | Macro NLL | Brier | Macro accuracy |
|---|---:|---:|---:|
| k64__prefill_matched | 0.6428 | 0.2255 | 64.08% |
| k64__current | 0.6440 | 0.2261 | 63.90% |
| k64__prefill_plus_current | 0.6335 | 0.2209 | 65.86% |
| k128__prefill_matched | 0.6535 | 0.2292 | 64.62% |
| k128__current | 0.6577 | 0.2325 | 60.56% |
| k128__prefill_plus_current | 0.6443 | 0.2260 | 64.62% |
| prefill_full_training | 0.6375 | 0.2230 | 63.57% |

### Remaining work and execution cost

| K | Completed / unfinished queries | Consumed / remaining response tokens | Remaining response share |
|---|---:|---:|---:|
| 64 | 78 / 522 | 36,961 / 176,446 | 82.7% |
| 128 | 225 / 375 | 65,733 / 147,674 | 69.2% |

The 600 queries additionally contain 952,688 prompt tokens. Remaining fractions describe an opportunity ceiling if every unfinished run were stopped. They are not measured safe savings or wall-clock acceleration. Replay uses retokenized saved outputs; online state-access/predictor overhead and any stopping rule require separate measurement.

One A100 extraction: 198.1 seconds, 7,101,131 replay tokens, 4.09 GiB peak allocated memory. 18 CPU fits: 3.7 seconds; scoring: 2.2 seconds. Startup/image/network time is additional.

### Development selection and all frozen candidates

| Arm | C_reference | Selected | Train macro NLL | Dev macro NLL | Query macro NLL |
|---|---:|:---:|---:|---:|---:|
| k64__prefill_matched | 0.0001 |  | 0.6360 | 0.6252 | 0.6570 |
| k64__prefill_matched | 0.001 | * | 0.5720 | 0.6190 | 0.6380 |
| k64__prefill_matched | 0.01 |  | 0.4439 | 0.6932 | 0.6725 |
| k64__current | 0.0001 |  | 0.6550 | 0.6538 | 0.6719 |
| k64__current | 0.001 | * | 0.5676 | 0.6514 | 0.6484 |
| k64__current | 0.01 |  | 0.3850 | 0.7350 | 0.7201 |
| k64__prefill_plus_current | 0.0001 |  | 0.6397 | 0.6325 | 0.6605 |
| k64__prefill_plus_current | 0.001 | * | 0.5487 | 0.6283 | 0.6310 |
| k64__prefill_plus_current | 0.01 |  | 0.3518 | 0.7241 | 0.6798 |
| k128__prefill_matched | 0.0001 |  | 0.6198 | 0.6115 | 0.6546 |
| k128__prefill_matched | 0.001 | * | 0.5422 | 0.5855 | 0.6535 |
| k128__prefill_matched | 0.01 |  | 0.3874 | 0.6223 | 0.7300 |
| k128__current | 0.0001 |  | 0.6384 | 0.6362 | 0.6642 |
| k128__current | 0.001 | * | 0.5333 | 0.6188 | 0.6577 |
| k128__current | 0.01 |  | 0.3228 | 0.7103 | 0.7173 |
| k128__prefill_plus_current | 0.0001 |  | 0.6231 | 0.6172 | 0.6561 |
| k128__prefill_plus_current | 0.001 | * | 0.5148 | 0.5816 | 0.6443 |
| k128__prefill_plus_current | 0.01 |  | 0.2923 | 0.5841 | 0.6891 |

C_actual = C_reference × 600 / eligible training count. Query scores do not select a candidate.

### Integrity and reproduction

All 12 remote checks passed. Four local boundary/weighting tests passed. Parent source hashes and question identities are fixed; query labels remain masked through fitting. Every feature forward ends at its checkpoint; three subject-specific suffix-invariance checks passed. Cached/replayed prefill cosine checks passed at both checkpoints. Every development selection and selected prediction vector was replayed from the locked grid. The original full-query prefill NLL is reproduced at .6178282131.

Raw artifacts: `/runs/cs467-general-task-prediction-20261119-v1/execution/partial_execution_v1` on Modal. [Execution](https://modal.com/apps/michaelxiao1219/main/ap-Nf8DtWtbCPq1oV79OeOUhX).

Reproduce: `modal run experiments/task_information/full_task_history/partial_execution.py --stage pipeline`, then `python3 experiments/task_information/full_task_history/build_partial_execution_report.py`.

## Score forecast review — November 28

The user clarified that the primary downstream metric is the error in predicting a model's actual benchmark/subset score. Re-reading the frozen results under this objective changes the priority of several methods: source-only sequential SFT has the broadest consistent score improvement in the current comparisons; the benchmark-specific MLP improves average whole-suite score estimation despite worse average NLL. These are retrospective observations on previously inspected queries. Original protocols, registered gates, official outcomes and fitted predictions remain unchanged. No new training, feature extraction or solver answers were run.

### Metric and comparison units

- **Suite absolute error:** `100 × |mean prediction − recorded suite score|`, in percentage points (pp), using the original question population and weighting. These are scores on the fixed query subsets, not newly measured full-benchmark scores.
- **Subject-score MAE:** mean absolute error of the individual subjects' predicted scores within that suite. This was often the existing `score_mae_pp`. It differs from `score_error_pp`, the error after pooling the suite. Both are retained; improvements in one do not replace the other.
- **Three-suite mean:** equal weight to covered600, biology/physics512 and eight-subjects660. This summarizes the existing MMLU report scope retrospectively. It is not an average of three independent benchmarks, and does not turn transfer gains into covered-domain gains.
- **Multiple runs:** compute each run's absolute error first, then average all three saved runs. Do not select the best seed or take the absolute error of averaged predictions unless evaluating a declared ensemble. Sequential SFT has one seed; the MLP and history comparisons have three.

The audit script [review_score_forecasts.py](review_score_forecasts.py) extracts 630 frozen method/run/suite records from eight aggregate files, retaining their SHA256 hashes in [score_forecast_review.json](score_forecast_review.json). It checks suite-error reconstruction to .0001 pp (some exported prediction means use float32), preserves original residual metrics where provided, and verifies input hashes remain unchanged. For partial execution it reconstructs the pooled score using the actual unequal subject counts, rather than treating macro bias as pooled bias. Other historical comparisons below link their original reports separately.

### Current prefill methods: matched comparisons

All rows below use Qwen3-1.7B and the same three fixed MMLU query suites. Each candidate is compared with the baseline fitted in its own experiment; the benchmark-specific experiment has a different regularization grid from the current full-task baseline.

| Comparison | Mean suite absolute error (pp) | Mean subject-score MAE (pp) | Mean NLL | Observed scope |
|---|---:|---:|---:|---|
| Source-only sequential SFT vs solver linear | **3.896 → 2.401** | **6.343 → 5.081** | .64856 → .64529 | Both score metrics improve on all three suites; one fitting seed. |
| Benchmark-specific MLP vs its logistic baseline | **4.538 → 3.098** | 6.174 → 6.158 | .65606 → .66295 | Whole-suite gain on both transfer suites, regression on covered; all three seeds averaged. |
| Task + history + solver vs solver linear | **3.896 → 3.314** | 6.343 → 6.632 | .64856 → .65645 | Gain mainly on biology/physics; other two suite errors increase. |
| Outcome-only adapter vs solver linear | 3.896 → 4.065 | 6.343 → 6.203 | .64856 → .64607 | Lower NLL does not yield a lower mean whole-suite score error. |
| Joint SFT/outcome adapter vs solver linear | 3.896 → 4.109 | 6.343 → 5.768 | .64856 → .64769 | Subject-score improvement, whole-suite regression. |

**Sequential SFT deserves renewed priority.** It uses the same 2,015 source tasks and their existing assistant responses, followed by the same logistic readout. The extra work is offline adapter training; prediction still uses only the query prompt. No additional target labels or query decoding are introduced. These are forecasting gains for the original target solver's fixed outcomes, not gains in the solver's official capability scores.

| Fixed suite | Baseline suite error → SFT (pp) | Baseline subject MAE → SFT (pp) | Baseline NLL → SFT |
|---|---:|---:|---:|
| Covered600 | 1.634 → **1.547** | 2.067 → **1.896** | .61783 → .61907 |
| Biology/physics512 | 3.852 → **1.361** | 7.579 → **5.076** | .65495 → .65096 |
| Eight-subjects660 | 6.203 → **4.295** | 9.383 → **8.269** | .67291 → .66583 |
| IFEval413, secondary transfer | 11.657 → **2.140** | Same as suite error | .67927 → .63019 |
| IFBench172, secondary transfer | 60.269 → **52.002** | Same as suite error | 1.39046 → 1.07436 |

The covered-domain improvement is small (.087 pp whole-suite, .171 pp subject MAE); the larger gains are in transfer. IFBench remains substantially misestimated. The historical custom legacy800 comparison also improves (suite error 27.625→10.385, subject MAE 27.625→13.117), separately from the official suites. Existing SFT intervals cover NLL/AUROC, not score error or variability across training runs. The matched shuffled-trace control has worse three-MMLU suite error, 11.633 pp, but this alone does not establish which aspect of real traces causes the gain. Source: [SFT protocol and results](../trajectory_supervision/RESULTS.md), [frozen metrics](../trajectory_supervision/score.json).

The mixed128 SFT setting is a different result: three-MMLU suite error improves 5.009→4.418 pp, but IFEval error increases 8.936→10.998 and IFBench 10.391→12.132 despite their NLL improvements. The renewed candidate is specifically source-only sequential SFT, not an unqualified endorsement of every SFT variant.

**The MLP has a useful score-estimation result that NLL obscured.** Its own logistic baseline gives suite errors 1.755 / 5.051 / 6.807 pp; the MLP gives 2.074 / 3.332 / 3.887. Its mean suite error is about 32% lower, while average NLL increases. Subject-score MAE is essentially tied overall and worsens in-domain (1.815→4.321). The three-run mean retains that regression. This is a substantive nonlinear comparison for the MMLU-focused report, with a clearly stated transfer scope. Source: [benchmark-specific results](../benchmark_specific/RESULTS.md).

**The history fusion has a narrower gain:** biology/physics suite error 3.852→.911 pp and subject MAE 7.579→6.236, despite NLL .65495→.65898. Covered suite error rises 1.634→2.432 and eight-subject error 6.203→6.598. Its three-suite average improves, but that result does not justify replacing the covered-domain baseline. It additionally requires the text/history reader at inference. Source: [original full-task/history aggregates](evaluate.json).

### Target labels and simple calibration

The older within-benchmark study uses 128 disjoint target support labels per behavior benchmark; the old head additionally has 2,100 MMLU source labels. Its original query outcomes and policy are retained.

| Method, 128 target labels | IFEval suite error (pp) | IFBench suite error (pp) | IFEval / IFBench NLL |
|---|---:|---:|---:|
| Target support rate | .664 | 1.550 | .6152 / .4636 |
| Old source head without offset | 14.171 | 63.051 | .7011 / 1.4890 |
| Old head + target-fitted offset | **.456** | **1.082** | .6368 / .4982 |
| Solver RBF kernel | 1.237 | .703 | .6343 / .4498 |
| Text RBF kernel | 2.199 | .336 | .6497 / .4275 |

The offset beats the target-rate baseline on score error in these fixed subsets while having worse NLL on both. This is directly relevant to score estimation, although the gain over simply averaging support outcomes is .208/.468 pp. Count the target labeling budget and source history; do not describe it as free zero-label transfer. At 128 labels the three orders contain the same support identities, so deterministic fits are not three independent support-set replications. The table also preserves the kernel gains specific to IFBench. Source: [method comparison](../method_comparison/README.md), [aggregates](../method_comparison/evaluate.json).

### Recent diagnostics: gains depend on which score is estimated

| Matched comparison | Suite error (pp) | Subject MAE (pp) | Interpretation |
|---|---:|---:|---|
| Prefill → prefill + complete answer, covered600 | 1.634 → 1.440 | 2.067 → 2.696 | Strong NLL change (.61783→.57945), small suite-error gain, worse subject estimates; privileged diagnostic. |
| Full-training prefill → current-only at K64, same 522 unfinished questions | .604 → 1.332 | 3.105 → 1.277 | Subject-score improvement, pooled-score regression, extra 64 decoded tokens. |
| Full-training prefill → current-only at K128, same 375 unfinished questions | .324 → 2.318 | 5.325 → 5.083 | Small subject-score change, pooled-score regression, extra 128 decoded tokens. |
| Original prefill → joint train/dev resampling ensemble, covered600 | 1.634 → 1.628 | 2.067 → 1.892 | Whole-suite estimate essentially unchanged; small subject MAE reduction. |

K64's subject-MAE difference versus the original full-training prefill is −1.828 pp, with a saved paired query interval [−2.611, +1.886]. The joint ensemble difference is −.176 pp [−.347, +.371]. These conditional intervals include zero and do not describe training-population uncertainty. The registered fixed-C training ensemble worsens subject MAE (2.067→2.270). The total errors above concern each exact unfinished cohort, not the original 600-question score; a full early-evaluation estimator would also incorporate completed outcomes and actual costs. Original sources: [partial execution](partial_execution_results.json), [answer states](answer_state_results.json), [stability](stability_results.json).

The endpoint teacher remains evidence about answer-dependent information. It is not yet evidence that distillation would improve benchmark/subset score forecasting. In the separate historical 8B scalar-distillation pilot, total-score error is 5.649 pp for outcome-only and 6.185 for future+outcome; ordinary smoothing is 3.230. The matched calibrated comparison is also slightly worse for future+outcome, 3.148→3.485 pp. That custom stochastic-policy result remains separate from the current official setting. Source: [historical locked test results](../../history/future_qwen3/test_results.json).

### Other completed branches and practical consequences

- **Training-data scale:** the existing official 8B 600→2,100-label comparison improves subject MAE 4.04→2.29 pp. For 1.7B it worsens 1.50→2.21 while NLL improves .6327→.6195. This is a scale/label-budget-dependent benefit, not a newly discovered equal-budget method gain. [Training-scale findings](../../coverage_readouts/training_scale/FINDINGS.md).
- **Layers and pooling:** the dev-selected intermediate layer improves covered whole-suite error 1.518→1.202 but worsens covered subject MAE 2.214→2.798 and shift whole-suite error 4.435→6.555. Token readers have some local gains, without a consistent advantage across the retained MMLU suites. [Layer results](../../coverage_readouts/layer_readout/FINDINGS.md), [information channels](../information_channels/FINDINGS.md).
- **Behavior subclasses:** the source-only text-mode model improves IFEval score error 11.657→.618 pp, while its MMLU subject errors regress. Under mixed128, shape modes improve IFBench 10.391→7.144 even though NLL worsens .5403→.602. Keep these scoped score gains rather than summarizing the whole family as uniformly negative. All stored settings/methods are included in the audit JSON. [Mode results](../trajectory_supervision/modes_score.json).
- **Filler compute:** the historical 9B post64 example improves IFBench error 22.06→.12 pp but worsens IFEval 22.21→50.20; the mean of the two increases. It does not become an overall winner after changing metrics. [Filler results](../prefill_intervention/RESULTS.md).
- **Evaluation sampling:** fixed prediction-stratified correction already improves the five-suite average sampling RMSE, 7.945→7.690 pp at 32 labels and 5.333→5.164 at 64. Adaptive allocation does not beat that fixed strategy overall. This is an existing score-and-budget result, not one missed because of NLL. [Active evaluation](../active_evaluation/RESULTS.md).
- **Older custom-policy signals:** ordinary smoothing in the 8B pilot and the historical centroid predictor have score gains in particular aggregations despite weaker NLL. They are historical supporting observations, not official-protocol confirmations or a reason to reopen every old architecture. [Future pilot](../../history/future_qwen3/test_results.json), [historical generalization](../../controlled_math/generalization/evaluate.json).

**Updated judgment:** earlier reports often already contained score error, but NLL/AUROC gates and narrative priority underweighted its gains. Preserve source-only SFT as the strongest consistent existing score-improvement candidate; preserve the MLP's transfer gains as a useful nonlinear result; retain simple target-rate/offset estimation as a practical matched-budget comparator. Main-domain SFT improvement is small, so do not infer a covered-domain breakthrough from larger transfer gains. Any subsequent confirmation should freeze score units, weights, budget and candidate using development data, then evaluate on independent questions. No new run is launched by this review.

Reproduce this aggregation locally: `python experiments/task_information/full_task_history/review_score_forecasts.py`.
