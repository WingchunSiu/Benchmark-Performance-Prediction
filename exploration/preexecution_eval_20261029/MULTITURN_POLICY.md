# Archived evaluation policy: BFCL

Archived 30 October 2026 and excluded from the active project. Use [FIXED_GOAL_SCOPE.md](FIXED_GOAL_SCOPE.md) and [PLAN.md](PLAN.md) for current work. The protocol below records the historical experiment; its continuation recommendations are superseded.

Completed 30 October 2026: [experiment results](../bfcl_prediction_20261030/RESULTS.md). Public data imported, initial vectors extracted on Modal, nine predictors/baselines evaluated, development cases reviewed and checks passed. Primary split after grouping: 240 training, 78 development, 82 test records. No new solver rollouts.

Original policy, 30 October 2026. Replaces the planned six-new-single-turn-panel collection in EVAL_POLICY.md. The execution protocol records the preparation findings and final split.

## Decision

Use the multi-turn portion of Berkeley Function Calling Leaderboard (BFCL), beginning with existing Qwen3-8B model responses and scores. Preserve the completed mathematics evaluation as the single-turn reference. Defer the six fresh single-turn panels and a separate SWE-bench rollout campaign.

BFCL supplies executable simulated tools, multiple user turns, tool-result feedback and state-dependent actions. It exercises planning, information gathering, clarification and subsequent actions. Its evaluator checks environment states and required response paths. These are multi-turn tool tasks; they do not require a browser, a changing website or a separate LLM user simulator.

## Public records selected

The official leaderboard links to https://github.com/HuanzhiMao/BFCL-Result . Its README states that it archives model responses and evaluation scores.

- Repository commit inspected: `cadd76a8dc62984e7bf15ecaf358f070bae745cc`.
- Snapshot directory: `2025-12-16`.
- Snapshot tree SHA: `2bcce9646dff3093a235670a3e4b71650f360e70`.
- Main model directory: `Qwen_Qwen3-8B` (prompt-based tool interface).
- Separate available policy: `Qwen_Qwen3-8B-FC` (native function-calling interface). Keep its labels separate.

Verified score-file headers in the main model directory:

| Category | Records reported | Successful | Success rate | Role |
|---|---:|---:|---:|---|
| multi_turn_base | 200 | 83 | 41.5% | Main evaluation |
| multi_turn_long_context | 200 | 53 | 26.5% | Main evaluation, extra information to process |
| multi_turn_miss_func | 200 | 77 | 38.5% | Additional available clarification/tool-availability diagnostic |
| multi_turn_miss_param | 200 | 54 | 27.0% | Additional available missing-information diagnostic |

These are the publisher's scores, read from the archived score headers. Native function-calling records separately report 50.5%, 34.5%, 42.0%, and 40.0%, respectively. They are not repeated trials of the same policy.

Result files are under `result/<model>/multi_turn/BFCL_v4_<category>_result.json`; score files use the corresponding path under `score/` and suffix `_score.json`.

A sampled result record contains task ID, nested model responses, inference logs, reasoning fields, token counts and latency. A sampled score record contains ID, validity, error details, task description and evaluator references. The sampled inference log includes turn-start queries and step-level records; it also contains simulator-only `state_info` entries. Record-schema inspection is complete; full ID reconciliation and prompt reconstruction are the preparation step.

## Why this benchmark

The recorded 8B success rates leave substantial successes and failures, making probability prediction informative. Both sequential tool feedback and follow-up requests are present. Existing model responses remove the need to generate a full new evaluation just to obtain initial outcome labels. The official code provides a route to reproduce grading or collect missing samples later.

The long-context category tests handling larger tool outputs and distractors. Treat interaction length separately: record user-turn counts and tool-call counts instead of equating long context with a longer action sequence.

Other inspected sources:
- Harbor-SWE-Trajectory has 52 historical Qwen3-8B trial records with mixed job snapshots. Its larger 16-attempt collections use Qwen3.5-4B/9B. Keep this as a possible later SWE study rather than the first fixed-Qwen3-8B dataset.
- AgentSuite tau-bench trajectories list 30 models and 165 tasks per model, but the published model list does not include Qwen3-8B.
- clementepasti/bfcl-rollouts has extensive repeated Qwen3-8B outcomes, but covers single-turn tasks; it does not fill this evaluation gap.

## Prediction and labels

At the beginning of a conversation, predict whether Qwen3-8B will complete the entire recorded benchmark conversation successfully under that interface and user protocol. Input is only the first actual model request: system instructions, tool definitions, first user request and any initial observation actually supplied to the model. Extract features before the first assistant action.

Later user requests, future tool results, reference paths, ground-truth answers and hidden simulator state are label/audit material, not predictor inputs. The forecast averages over the subsequent user requests of this benchmark's fixed interaction protocol; do not place all scripted future requests into the initial prompt.

Use the archived whole-conversation binary score. One recorded run per task supplies one success/failure observation. Do not turn different interface variants or copied archive snapshots into repeated samples. Repeated runs are useful later if individual success-frequency estimates become the next question.

## Preparation before fitting

1. Import the selected archive files into a new Modal run directory; record hashes. Keep raw tasks, logs, vectors and fitted weights on Modal.
2. Reconcile task IDs, results and score membership. Determine whether the score file lists all tasks or only failures, then derive complete labels using its actual schema and reconcile header totals. Preserve genuine model failures; identify infrastructure failures separately.
3. Recover the exact first model request from turn-start/step logs and the matching BFCL handler. Record model provenance, thinking settings, tool interface and context handling. Public labels remain attached to their recorded configuration. Match feature extraction to the recorded model/prompt as closely as the provenance supports; if missing information affects reproduction, resolve it before fitting.
4. Verify the base-task relationship of augmented records. All variants of one underlying scenario belong to the same split, including variants with different surface wording or initial state. Also group duplicates across snapshots.
5. Inspect a small fixed sample of successful and failed records to confirm that the labels reflect task completion and the reconstructed input contains only initial visible information. This is a data-preparation check, not new inference.

## Split and comparisons

Primary groups: base and long-context, nominally 400 records. Assign underlying scenarios to 60% training, 20% development, 20% test with seed 20261030. If there are exactly 200 paired scenario groups, this yields 240/80/80 records, with 40 test records per main category. Report actual counts after grouping. Missing-function and missing-parameter variants inherit these same assignments and are evaluated as secondary diagnostics. Initial fitting uses the two main categories.

Evaluate both:
- Frozen math-trained predictors on held-out multi-turn records: does current pre-execution prediction transfer?
- A small predictor trained on the public multi-turn training records: can initial model representations learn this interaction-specific capability?

For the latter compare a constant training success rate, TF-IDF text features, layer-24 linear head and final-layer linear head on identical records. Use training-only scaling and development-only regularization selection. This small first study prioritizes data and task differences over adding architectures.

Report predicted versus observed mean success, absolute percentage-point error, NLL, and within-category AUROC. NLL is a loss for probability predictions; AUROC measures ordering of successful versus failed runs. Include grouped uncertainty intervals and probability-bin success rates. Aggregate by underlying scenario when resampling paired variants.

For interaction analysis, report performance by benchmark/reference-required step counts when available. Actual executed length is a secondary outcome analysis, since early failure itself can shorten a trajectory. Keep predictions fixed at the start in all analyses.

## Rollout decision

Begin with public records and initial-prompt feature extraction only. If complete labels and initial requests are recoverable, no new solver rollout is needed for the first experiment. Supplement only a specific missing portion (for example, reproducible local-policy outcomes or repeated trials) after the public-data experiment identifies that need. Any GPU work runs on Modal.

## Sources

- Benchmark mechanics and scoring: https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html
- Official result archive: https://github.com/HuanzhiMao/BFCL-Result
- Main score directory: https://github.com/HuanzhiMao/BFCL-Result/tree/cadd76a8dc62984e7bf15ecaf358f070bae745cc/2025-12-16/score/Qwen_Qwen3-8B/multi_turn
- Main result directory: https://github.com/HuanzhiMao/BFCL-Result/tree/cadd76a8dc62984e7bf15ecaf358f070bae745cc/2025-12-16/result/Qwen_Qwen3-8B/multi_turn
- SWE candidate: https://huggingface.co/datasets/ZhuofengLi/Harbor-SWE-Trajectory
- Tau candidate: https://huggingface.co/datasets/AgentSuite/tau-bench-trajectories
- Single-turn repeated-label candidate: https://huggingface.co/datasets/clementepasti/bfcl-rollouts
