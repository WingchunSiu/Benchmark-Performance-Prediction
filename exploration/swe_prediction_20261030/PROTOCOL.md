# Fixed-goal SWE probability prediction pilot

30 October 2026. Predict final issue resolution before the first agent action.

Use the public Harbor-SWE repeated-attempt collection, pinned to dataset revision `111fa57da0c6d2039c330d0aa48e94ad3b5dac37`. Begin with Qwen3.5-9B: 50 distinct tasks, 16 attempts each. The corresponding 4B labels cover the same tasks. Both collections contain 25 Django and 25 Sphinx tasks. Inspect 4B labels for comparison. The initial task and tools are the input; final programmatic success is the outcome. Unscored infrastructure failures are tracked separately from scored failures.

The first round trains a small prediction head from SWE outcomes. The solver weights stay frozen. It does not require rebuilding the Qwen3-8B mathematics experiments for a new solver. A later mathematics-only versus mathematics-plus-SWE comparison requires mathematics outcomes from that same new solver.

## Small-sample evaluation

- The independent unit is the task, not the attempt. All attempts of one task stay in the same fold.
- Use five outer folds, each testing ten tasks, and grouped inner cross-validation on the other forty tasks to select regularization. Every reported prediction is for a task excluded from fitting and selection.
- Compare a smoothed training success-rate constant, initial-text TF-IDF features, simple prompt-length features, and frozen solver representations with a regularized linear probability head.
- Use one final normalized representation and one representation at three quarters of model depth. Prespecify both and report both; do not select the better layer on test results.
- Report mean predicted/observed success, mean absolute per-task frequency error, probability log loss, ranking, and task-level bootstrap uncertainty. Log loss is a scoring rule, not percentage accuracy.
- Report training versus held-out loss to expose overfitting. Compare learning from 20 versus 40 training tasks with the same outer test folds.
- Inspect repository composition before generating folds; also evaluate training on the 25 tasks of one repository and testing on the 25 tasks of the other, in both directions.

Task membership and splitting are determined without using outcomes. No new solver trajectories are generated in this round. Features and raw trajectories stay on Modal. Local files contain source code and aggregate reports.

## Targeted follow-up after the first results

The initial last-token heads showed a training/held-out gap. Manual input inspection found a long shared terminal-response template before the issue and a shared terminal-screen suffix after it. Test one representation change: average hidden states over tokens between `Task Description:` and the standard `Work efficiently...` suffix. The full original prompt is still processed; only the locations read by the prediction head change. Keep both layers, the original folds, baselines and regularization-selection procedure. Save this follow-up separately under the `issue_` prefix and describe it as a follow-up on the same pilot tasks.
