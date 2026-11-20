# Evaluation complete — November 6, 2026

The user authorized continued evaluation after the discussion of Hinted Scaling Laws
and BenchPress. Keep the existing method simple. Let held-out evidence establish its
scope. The user prefers English, with short technical sentences following ASD-STE100
as a guide. No subagents. Project concurrency stays below two GPUs.

## Completed

- Checked the original final-layer model hash and all frozen baseline files.
- Consolidated earlier first-test, broader-test and fresh500 results in
  `historical_review.json`. These are retrospective diagnostics.
- Fixed 800 official-test questions before observing outcomes: 200 GSM8K, 200
  level-5 MATH, 200 MMLU math, 200 MMLU science. Each has two sampled answers.
- MMLU uses four subjects per group, 50 questions per subject, and the same
  four-choice prompt template for both groups.
- Excluded normalized exact matches with recorded controlled runs, the paused
  expansion and available pilots. Source revisions and data hashes are saved.
- Three statistical-unit checks passed. They cover binary-label aggregation,
  subject-stratified question resampling, and probability clipping.
- All 800 questions / 1,600 answers completed and were scored. The original model,
  question set, protocol, predictions and scoring coverage passed 20 artifact checks.
- Final-layer mean predictions / observed scores: GSM8K 94.28% / 95.25%; level-5
  MATH 73.51% / 66.25%; MMLU math 86.94% / 88.75%; MMLU science 89.26% / 90.50%.
- Level-5 MATH is overestimated by 7.26 pp, question interval [2.19, 12.49] pp.
  Its AUROC is 0.731. The large science overestimate from the small validation
  pilot did not repeat on this expanded official-test sample. Science AUROC is
  0.573 [0.445, 0.694], and NLL shows no clear gain over the constant baseline.
- Final-layer equal-group NLL is 0.3533 versus constant 0.4433. Mean absolute
  group score error is 2.82 pp versus constant 8.34 pp.
- All 686 canonical MMLU choice comparisons agree with the grader. The eight-outcome
  manual review found two source-context ambiguities. Retain all 800 official-label
  items in the primary result. The separate two-item sensitivity changes affected
  MMLU mean errors by less than 0.5 pp and leaves hard mathematics unchanged.
- Subject/topic summaries, feature diagnostics, verification, manual review and
  source-context sensitivity are complete. The report and overview image were built
  and visually inspected. Read `FINDINGS.md` first, then `RESULTS.md` for details.

## Execution record

- Detached Modal app: `ap-ExOlCEQvhVZF8sMCIzTDMn`.
- App URL: https://modal.com/apps/michaelxiao1219/main/ap-ExOlCEQvhVZF8sMCIzTDMn
- Local exec session: 48020 completed. All evaluation apps were observed stopped,
  with zero tasks. No project GPU work remains from this run.
- Remote data root: `/runs/cs467-evaluation-20261106-v1`.
- Pipeline: feature extraction, prediction/hash lock, answer generation, grading,
  evaluation, descriptive feature audit. At most one H100, stages sequential.
- Feature extraction, prediction lock, generation, grading, evaluation and feature
  audit all completed. Later CPU-only subgroup, manual and sensitivity audits completed.

## Next decision, not launched

Research direction and paper-method lessons are consolidated in
`../../RESEARCH_NOTES.md`. Keep the original seven-item checklist. The user raised
ceiling effects and asked for a solid empirical project, controlled verification,
first-principles diagnosis of failures, and selective learning from strong papers.
Smaller-model design notes are recorded there; no smaller-model job has been launched.

The clearest score error in this new suite is level-5 mathematics, including large
descriptive errors on intermediate algebra. The smaller-solver / new-checkpoint gap
remains. No method change or new training was selected from these test labels.
Do not repeat completed generation. The new suite is now an examined evaluation,
not an untouched test for selecting future methods.

## Scope

No new head fitting, calibration, hints, rebalancing, smaller solver, or checkpoint
study is part of this run. The paused 8,000-question expansion stays paused. The
new MMLU outcomes use the controlled answering policy, but the benchmark family
and historical public MMLU data were already used in earlier research.

Report benchmark mean error alongside question-level NLL, Brier and AUROC. Keep
the two statistical units clear: question bootstrap concerns source populations;
the separate rollout standard error concerns independent answers to fixed questions.

Training features, class imbalance, overfitting, distribution shift, calibration,
grading/policy consistency and evaluation uncertainty are diagnostic categories.
Feature-distance associations alone do not identify a cause. Comparing old layer
heads also changes regularization. A smaller answering model remains a future gap.
