# Evaluate practical pre-execution forecasting

Updated 30 October 2026. Active scope: [FIXED_GOAL_SCOPE.md](FIXED_GOAL_SCOPE.md). One complete user objective at the start, followed by multiple environment interactions. BFCL whole-conversation prediction is archived and excluded from active method selection and evaluation. The six-new-single-turn-panel proposal is deferred.

Completed pilot: [SWE pilot](../swe_prediction_20261030/README.md), using Qwen3.5-9B public outcomes for 50 fixed-goal tasks, 16 attempts each. Train a frozen-representation head directly on SWE records; use nested task-disjoint cross-validation and reciprocal Django/Sphinx holdouts.

Pilot outcome: last-token heads overfit the small task collection. Averaging issue-token representations reduced the gap and returned performance close to the constant baseline. Repeated outcomes gave stable task difficulty rankings. Next priority: restore the same-solver short-task baseline and compare mathematics-only, SWE-only and joint supervision. See [the corrected comparison plan](../swe_prediction_20261030/NEXT_COMPARISON.md). Full results: [SWE results](../swe_prediction_20261030/RESULTS.md).

## Objective

Before the answering model starts solving a task, estimate its probability of eventual success under a fixed model, prompt/tool policy and budget. The primary practical use is forecasting performance on a new task collection. All predictions use only information supplied at the start. Mid-trajectory intervention and restart selection are outside this experiment's objective.

## Existing evidence, re-expressed for the use case

On the existing nine test groups, the full-data final-layer predictor has an equal-group mean absolute benchmark forecast error of 4.80 percentage points. The mixed layer-24 predictor has 6.14; the constant training-rate baseline has 14.28; verbal confidence has 19.18. These are additional summaries of the completed evaluation, not a new test.

The final-layer head's largest group error is AIME: 40.8% predicted versus 23.3% observed. Five groups have absolute errors below three percentage points. DeepMath and science provide different transfer challenges. Report every group so their mean does not conceal a large error.

## Focused evaluation sequence

1. Collect Qwen3.5-9B mathematics outcomes on an easy/hard mixture using disjoint training, development and evaluation questions. Reuse suitable existing question IDs and verifiers; obtain fresh outcome labels for the new solver. Fix the mathematics execution settings and retain the existing SWE execution settings.
2. Establish mathematics prediction performance against the training-rate and text baselines. This is the missing same-model short-task reference.
3. Fit mathematics-only, SWE-only and jointly supervised heads. Fix the representation and preprocessing across these comparisons. Keep the same SWE task folds and use development data for selection.
4. Evaluate all three on held-out mathematics and fixed-goal SWE tasks. Use this comparison to decide whether the priority is prediction design, transfer of short-task supervision, or additional SWE task coverage. GPU work runs on Modal.

The solver remains frozen. Joint training retains mathematical supervision in the fitting objective. Merely initializing a convex linear classifier with mathematical weights and then fitting the same SWE-only objective to convergence is not a distinct transfer method.

BFCL's whole-conversation scores are excluded from generalization evidence because the first-turn input omits later user goals.

## Comparisons and practical metrics

Keep the constant training success rate, spoken confidence, length/word features, and the matched learned heads. For a learned comparison, align training records and representation; distinguish a data-budget comparison from an algorithm comparison.

Primary report: per-source predicted versus actual mean success, signed error, and absolute error in percentage points. Also report equal-source mean error, the worst source, and whole-question bootstrap intervals. Show errors for prespecified task families/difficulty strata to detect cancellation in an overall average. Treat intervals from the existing small panels as sampling uncertainty for those panels, not guarantees for arbitrary new tasks.

Retain NLL and ranking quality to understand where forecast errors arise. Any pass@k measurement is an evaluation of a forecast made before execution. The central question remains whether the initial prediction is useful on new tasks.

## How evaluation changes the next experiment

- Errors concentrated on hard questions suggest expanding hard-example training coverage.
- Ranking remains useful but source means shift: test probability adjustment learned from separate development sources.
- Different task formats cause abrupt shifts: compare representation/normalization and add disjoint format coverage.
- Long-task estimates remain weak after in-policy training: compare initial information/representation choices, using only information available before execution.

The latest user clarification makes this diagnostic evaluation the next priority. Additional difficulty coverage, new architectures, or direct pass@k training follow the measured failure pattern rather than preceding it.
