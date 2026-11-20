# Restore the same-solver short-task baseline

30 October 2026. Updated after user review of the SWE pilot.

## Question

Does mathematics success supervision teach a useful prediction relationship for Qwen3.5-9B, and does retaining that supervision improve fixed-goal SWE predictions when SWE training tasks are scarce?

The solver weights remain fixed. The learned object is the small head mapping an initial representation to probability of success. Mathematics training develops that mapping; it does not teach the solver to solve mathematics or write code.

## Required comparison

| Head supervision | Held-out mathematics | Held-out SWE |
|---|---|---|
| Mathematics only | Establish the short-task reference | Measure transfer |
| SWE only | Measure reverse transfer | Retain the existing comparison |
| Mathematics and SWE jointly | Check preservation of short-task prediction | Test whether mathematical supervision helps |

Keep the solver revision, feature extraction and head family matched. Each domain has a fixed, recorded execution policy. Reuse the SWE task folds. All repeated attempts of a task stay together. Choose settings from development data only. Report task-frequency error, collection forecast error and probability loss, alongside training-rate and text baselines.

Use the explicitly filtered SWE records in `/runs/cs467-swe-prediction-20261030-v1/cleaned/`: 795 scored 9B attempts and 796 scored 4B attempts. Exclude verifier/infrastructure failures with no valid final score from both training and evaluation denominators. Preserve genuine model failures with valid final scores. Apply the same distinction to newly collected data.

Collect fresh mathematics outcomes from Qwen3.5-9B using existing audited question pools and graders. Include easier and harder problems selected by source difficulty, with disjoint training/development/test questions. Qwen3-8B outcome labels remain attached to Qwen3-8B. Pilot the new solver's difficulty range before committing the larger collection size.

Joint supervision must retain both domains in the training objective and make their relative weights explicit. A warm start followed by convergence to an unchanged convex SWE-only objective would give the same optimum as fitting that objective from scratch; it does not test a mathematical prior.

## How the result informs the next change

- A useful mathematics predictor establishes that the new solver's initial representations support success prediction on short tasks.
- Improvement from joint supervision supports using broader existing behavior records to stabilize small-domain fitting.
- A strong mathematics reference alongside weak fixed-goal SWE prediction focuses the next experiment on task transfer and SWE coverage.
- Weak mathematics prediction focuses work on data difficulty, representation and head fitting before collecting a large agent-task dataset.

BFCL whole-conversation prediction is excluded from generalization evidence because later user goals were absent from the prediction input. More SWE data is a candidate intervention, not the established explanation for the pilot result.

Status: Qwen3.5-9B mathematics collection is active with 4,000 training questions, 460 development questions, and 760 test questions. GPU concurrency is capped at two. See ../math_swe_idbd_20261030/STATUS.md for current progress. Qwen3-8B is a historical control; the current main experiment predicts Qwen3.5-9B.
