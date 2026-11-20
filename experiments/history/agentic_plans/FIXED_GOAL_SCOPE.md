# Current scope: one complete user goal, multiple environment interactions

30 October 2026. User clarification after the BFCL study. This document supersedes the BFCL continuation recommendation and the six-new-single-turn-panel plan.

## Target

At the first action boundary, predict whether a fixed model will complete the user's stated task within the fixed execution budget. The entire user objective is supplied at the start. The model may subsequently read files, run commands, edit code, run tests and revise its work. Those operations change the state and produce observations; the user does not introduce new objectives later.

Example: an initial instruction asks the model to repair a specific bug. It inspects the repository, edits files, runs tests, reads failures, revises the patch and finishes. The prediction is made before the first inspection/tool action, using the supplied task and any initial visible environment information. Outcomes come from the final evaluator.

Single user prompt does not imply single model call. Multiple action/observation exchanges are the desired evaluation setting.

## Consequence for BFCL

Archive the completed BFCL study and exclude its predictors and whole-conversation results from active comparisons. Its later user requests change the goal; the current project predicts completion of a goal supplied entirely at the start. Preserve existing artifacts as historical records.

## Next dataset selection

Prioritize code repair or terminal tasks with:

1. A full objective provided once at the beginning.
2. Multiple meaningful state-changing actions and tool observations.
3. Programmatic final success labels.
4. Public records with both successes and failures from one identifiable model and execution setup, preferably the existing Qwen3-8B.
5. Recoverable initial prompts and initial observations, plus task IDs for grouped splitting.

A published dataset's model name must refer to the solver, not merely an embedding encoder. Fine-tuned Qwen derivatives have separate outcome targets from the original Qwen3-8B. Reuse public records first; fill a specific data gap with Modal rollouts if needed. Select task membership before observing our new test outcomes.

Candidate families are SWE-bench-style repository repair and Terminal-Bench-style terminal work. The exact collection remains to be selected on record quality and an informative difficulty range for the fixed solver. No new training or rollouts were launched during this scope correction.

Initial source check:
- https://www.swebench.com/ describes repository issues and programmatic evaluation; Lite is a smaller evaluation collection.
- https://huggingface.co/datasets/ZhuofengLi/Harbor-SWE-Trajectory contains previously inspected Qwen3-8B records, but only 52 historical trial rows before deduplication.
- https://huggingface.co/datasets/violetxi/tb2-eval-qwen3-8b-base reports 89 trials, 70 scored, zero resolved for its specific Qwen3-8B/Terminus-2 run and omits raw completion logs. This particular release is not the first prediction-training choice; it does not determine success under other task collections or execution setups.
- https://huggingface.co/datasets/tarsur385/swebench-verified-top15-embeddings-8k uses Qwen3-8B as an encoder for other solvers; its labels must not be assigned to Qwen3-8B.

## Previous best method

On the completed nine-group mathematics/science evaluation, the 2,396-question full-data final-layer predictor had the lowest equal-group NLL (0.305). The 796-question mixed-data layer-24 predictor scored 0.316. NLL is probability prediction loss, not percentage accuracy. Both remain references for the next fixed-goal experiment.
