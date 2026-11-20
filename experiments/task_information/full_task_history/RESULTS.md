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
