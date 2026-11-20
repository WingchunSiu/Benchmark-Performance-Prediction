# Fixed-head evaluation — November 6, 2026

The purpose is to evaluate the existing Qwen3-8B success predictor. Predictor fitting,
calibration, data expansion, hints, and new architectures are outside this run.

`protocol.json` fixes 800 questions and two answers per question. Groups are GSM8K,
level-5 MATH, MMLU mathematics, and MMLU science, 200 questions each. MMLU uses
the four-subject mathematics and four-subject science sets from the earlier small
diagnostic, with 50 official test questions per subject. MATH topics are sampled in
round-robin order. The mathematics and science multiple-choice prompts use the same
four-choice template. This comparison is descriptive, not a causal domain experiment.
The scores concern fixed project subsets, not the official full benchmark scores.

Sources are already known. These are new controlled-policy outcomes and exact-text
holdouts against the recorded controlled runs, not new benchmark families. Historical
MMLU data have been used in other project experiments. The frozen primary predictor
was trained only on GSM8K/MATH, under the recorded non-thinking policy.

## Procedure

Run from `/Users/michaelx/school/cs467/project`:

```sh
python3 -m unittest discover -s experiments/controlled_math/four_group_eval -p 'test_*.py'
modal run experiments/controlled_math/four_group_eval/remote.py --stage inventory
modal run experiments/controlled_math/four_group_eval/remote.py --stage prepare
modal run experiments/controlled_math/four_group_eval/remote.py --stage historical_review
modal run experiments/controlled_math/four_group_eval/remote.py --stage pipeline
modal run experiments/controlled_math/four_group_eval/remote.py --stage subgroup_audit
modal run experiments/controlled_math/four_group_eval/remote.py --stage reference_sensitivity
python3 experiments/controlled_math/four_group_eval/verify_results.py
python3 experiments/controlled_math/four_group_eval/build_report.py
```

The pipeline extracts question features, saves and fingerprints all predictions,
generates answers, grades them, and evaluates the fixed predictors. GPU stages are
sequential and use at most one H100. The original model hash must match `predictor/baseline.json`.
Interrupted generation resumes committed batches. Raw data and arrays stay on Modal.
The `audit_examples` stage prints bounded examples for manual inspection; do not save
its raw return value locally.
`reference_flags.json` records two post-hoc source-context flags from that review.
The primary score retains both items. The separate sensitivity applies the same
two-item exclusion to every frozen method.

## Interpretation

- Report mean score error with NLL, Brier, and AUROC. Keep probability and hard-threshold
  aggregation distinct. The threshold calculation is a diagnostic, not a new trained method.
- Question bootstrap intervals preserve repeated answers and fixed MMLU subject allocation.
  They concern sampling questions from these source populations. A separate estimated
  rollout standard error concerns the exact selected questions and independent sampled answers.
- Inspect feature distances descriptively. They do not identify the cause of prediction errors.
- Frozen layer-24 and final-layer heads differ in selected regularization. Their difference
  does not isolate the causal effect of a representation layer.
- Report failures and grading flags. Natural high success is not itself a data defect.
- Historical tests have already been examined. The retrospective review is not another fresh test.
- No smaller answering model or new checkpoint is evaluated by this run.
