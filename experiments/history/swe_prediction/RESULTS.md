# Fixed-goal SWE prediction: initial results

30 October 2026. Frozen Qwen3.5-9B predicts its final issue-resolution success before its first action. A small linear head learns from public success/failure records.

## Data and execution

The public collection contains 50 distinct tasks: 25 Django and 25 Sphinx issues. Each has 16 Qwen3.5-9B attempts, giving 800 captured attempts, 795 scored outcomes and 392 successes. Five unscored outcomes are excluded from the probability-fitting objective. Each task receives equal weight. The task-average observed success rate is 49.0%.

The Terminus-2 agent receives the full goal in its initial prompt, then interacts with a terminal for up to 100 turns. Temperature is 0.6 and each model call allows 8,192 output tokens. Median recorded agent-step count is 54. All 50 selected initial API requests match the corresponding initial trajectory message. Input selection uses the lexicographically first trial ID per task, independent of its outcome.

There are 13 tasks with no scored successes, 11 with all scored successes and 26 with mixed outcomes. Splitting repeated attempts into two halves gives mean difficulty-rank correlation 0.930, and mean absolute frequency difference 8.46 percentage points. These are averages over 200 random within-task splits.

The paired 4B collection covers the same 50 tasks. Its task-frequency rank correlation with 9B is 0.883.

## Methods and evaluation

The solver weights stay fixed. Inputs are the final prompt-token representation after layer 24 or final normalized layer 32. Both vectors are normalized to unit length before fitting a logistic regression head. Its output is a probability of eventual success. All scored repeats contribute through each task's success fraction, with equal total weight per task.

Baselines use the training success rate, a smoothed rate for the task's repository, four initial-text length/count features, or TF-IDF word/word-pair features. TF-IDF means weighting words by their frequency in a question and their rarity across training questions. Its vocabulary is fitted on training tasks only.

Five outer folds each test ten unseen tasks. Regularization is selected by four inner folds within the outer training set, using C in [0.01, 0.1, 1, 10, 100]; smaller C penalizes large coefficients more strongly. All repeats of a task remain together. The layer comparisons are prespecified and both are reported.

MAE is the average absolute difference between a task's predicted probability and its observed success fraction, in percentage points. NLL is probability log loss, with lower values better; it is not percentage accuracy. Rank correlation measures whether predicted-easy tasks actually succeed more frequently.

## New tasks, 40 training tasks per fold

| Method | Predicted mean | Observed mean | Per-task frequency MAE | NLL | Training NLL | Task rank correlation |
|---|---:|---:|---:|---:|---:|---:|
| Training-rate constant | 49.0% | 49.0% | 38.6 pp | 0.707 | 0.691 | -0.238 |
| Repository-rate baseline | 49.2% | 49.0% | 39.4 pp | 0.725 | 0.686 | -0.222 |
| Prompt-length features | 47.8% | 49.0% | 38.2 pp | 0.717 | 0.661 | 0.185 |
| Question-text TF-IDF | 50.7% | 49.0% | 38.2 pp | 0.703 | 0.633 | -0.135 |
| Layer 24 linear head | 48.8% | 49.0% | 41.2 pp | 0.770 | 0.617 | -0.166 |
| Final layer 32 linear head | 48.8% | 49.0% | 41.1 pp | 0.768 | 0.608 | -0.154 |

## Learning curve: 20 training tasks per fold

The same outer test folds are used; twenty training tasks are selected without using their outcomes. Regularization is selected again within that smaller training set.

| Method | Predicted mean | Observed mean | Per-task frequency MAE | NLL | Training NLL | Task rank correlation |
|---|---:|---:|---:|---:|---:|---:|
| Training-rate constant | 47.6% | 49.0% | 36.6 pp | 0.680 | 0.679 | 0.176 |
| Repository-rate baseline | 47.2% | 49.0% | 39.2 pp | 0.742 | 0.643 | -0.054 |
| Prompt-length features | 46.6% | 49.0% | 37.4 pp | 0.706 | 0.651 | 0.119 |
| Question-text TF-IDF | 48.0% | 49.0% | 36.9 pp | 0.683 | 0.586 | 0.163 |
| Layer 24 linear head | 47.5% | 49.0% | 37.4 pp | 0.701 | 0.626 | 0.186 |
| Final layer 32 linear head | 47.5% | 49.0% | 37.4 pp | 0.698 | 0.622 | 0.178 |

## New repository

Train on 25 Django tasks and test on 25 Sphinx tasks, then reverse the direction. Regularization is selected within the training repository. The table pools the fifty held-out predictions, giving equal weight to each task.

| Method | Predicted mean | Observed mean | Per-task frequency MAE | NLL | Training NLL | Task rank correlation |
|---|---:|---:|---:|---:|---:|---:|
| Training-rate constant | 49.0% | 49.0% | 37.8 pp | 0.700 | 0.690 | -0.083 |
| Repository-rate baseline | 49.0% | 49.0% | 37.8 pp | 0.700 | 0.690 | -0.083 |
| Prompt-length features | 41.4% | 49.0% | 37.2 pp | 0.708 | 0.630 | 0.229 |
| Question-text TF-IDF | 55.6% | 49.0% | 37.6 pp | 0.703 | 0.484 | 0.034 |
| Layer 24 linear head | 56.2% | 49.0% | 39.0 pp | 0.737 | 0.577 | -0.052 |
| Final layer 32 linear head | 55.9% | 49.0% | 39.0 pp | 0.729 | 0.566 | -0.055 |

## Sampling uncertainty

The intervals below resample whole tasks from the fifty saved held-out predictions. They summarize the sampling variability of the paired loss differences for these predictions.

| Comparison against training-rate constant | NLL difference | Task bootstrap 95% interval |
|---|---:|---|
| Question-text TF-IDF, n40 | -0.005 | [-0.017, 0.007] |
| Layer 24 linear head, n40 | 0.062 | [0.018, 0.113] |
| Final layer 32 linear head, n40 | 0.061 | [0.016, 0.112] |
| Question-text TF-IDF, new_repository | 0.003 | [-0.035, 0.041] |
| Layer 24 linear head, new_repository | 0.037 | [-0.036, 0.112] |
| Final layer 32 linear head, new_repository | 0.029 | [-0.039, 0.097] |

## Compute and artifacts

All outcomes were reused; this round generated no new repair attempts. Initial representation extraction used one Modal H100: 12.6 seconds to load the model and 6.3 seconds for 50 prompts (55,361 tokens). CPU fitting and evaluation took 16.6 seconds.

Source: https://huggingface.co/datasets/ZhuofengLi/Harbor-SWE-Trajectory

Dataset revision: `111fa57da0c6d2039c330d0aa48e94ad3b5dac37`.
Model revision: `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.
Raw inputs, features, heads and predictions: `/runs/cs467-swe-prediction-20261030-v1` on Modal volume `cs467-public-outcomes-20261023`.

See `fit_evaluate.json` for per-fold model selection, repository-specific scores and prediction bins; `PROTOCOL.md` for the prespecified design.

## Follow-up: read the issue description directly

Manual inspection found that every initial request includes a long shared terminal/JSON instruction template, followed by the issue, then a shared terminal-screen suffix. We tested averaging hidden states over the issue-description tokens while processing the same full prompt. This follow-up reuses the original pilot folds and keeps the initial last-token results above.

| Representation | New-task frequency MAE | New-task NLL | New-repository frequency MAE | New-repository NLL |
|---|---:|---:|---:|---:|
| Last token, layer 24 | 41.2 pp | 0.770 | 39.0 pp | 0.737 |
| Last token, final layer | 41.1 pp | 0.768 | 39.0 pp | 0.729 |
| Issue-token mean, layer 24 | 38.6 pp | 0.711 | 37.9 pp | 0.702 |
| Issue-token mean, final layer | 39.1 pp | 0.722 | 37.9 pp | 0.704 |

## What this round teaches us

1. **Repeated outcomes provide a useful measurement of task difficulty.** Independent halves of the attempts give very similar difficulty rankings. The 4B/9B agreement also indicates substantial shared task difficulty across these two solvers.
2. **The small-sample fits are unstable.** There are 800 attempts but only 50 distinct inputs. The last-token final-layer head's training NLL is 0.608 versus 0.768 on unseen tasks; its regularization selection switches between near-constant and much more flexible fits across folds. The twenty-to-forty-task comparison is unstable. The next comparison must restore the same-solver mathematics baseline before attributing this result primarily to data quantity.
3. **Where we read the representation matters.** Issue-token pooling reduces the overfitting gap and brings the head back close to the constant baseline. For layer 24, new-task NLL changes from 0.770 to 0.711, while the constant baseline is 0.707. Retain this representation comparison in the same-solver mathematics/SWE study.
4. **A good overall average can conceal large per-task errors.** The original final-layer head predicts 48.8% overall versus 49.0% observed, yet its average per-task frequency error is 41.1 percentage points. Both collection-level forecasting and task-level distinctions should remain in evaluation.

## Example-level inspection

The original final-layer head predicted 63.3% for `django__django-11885` (combining cascade-delete queries), which succeeded in 0/16 attempts. It predicted 24.0% for `django__django-11999` (overriding `get_FIELD_display`), which succeeded in 14/16 attempts. The first description concerns coordinating deletion behavior across relationships; the second describes a specific override regression with an explicit expected behavior. This suggests examining whether the training collection covers localized fixes and broader behavioral changes, rather than treating repository name or prompt length as sufficient difficulty indicators.

## Next data decision

First collect mathematics outcomes for Qwen3.5-9B and establish prediction performance on held-out short tasks. Then compare mathematics-only, SWE-only, and joint mathematics/SWE supervision using that same frozen solver, the same feature definition and matched SWE splits. Evaluate both mathematics and SWE for every head. This separates a general prediction-pipeline problem from a cross-task transfer problem, and tests whether mathematics supervision helps the small SWE training set. More distinct SWE tasks remain a candidate improvement to assess after this missing comparison. Qwen3-8B's existing mathematics results remain the reference for that earlier solver.

BFCL whole-conversation prediction is excluded from the project's generalization evidence: later user turns introduce goals that are absent from the first-turn input. Its measured forecasts are retained only as historical results for that different prediction target. The fixed-goal SWE pilot is relevant to the current scope; the missing same-solver short-task baseline is the next priority.
