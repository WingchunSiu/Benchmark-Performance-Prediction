# CSCI 467 midterm report

English report updated 2 November 2026 in the course ICML 2021 template. Four body pages plus one reference page. Title and author are unchanged. The report now connects pre-generation prediction to cheaper capability evaluation. Training is an initial investment amortized over later predictions; accuracy and transfer are the research bottlenecks. The current scope is one fixed Qwen3-8B solver on short tasks.

## Deliverables

- `main.tex`: editable source, with all seven assignment sections.
- `main.bib`: bibliography, including the No Answer Needed comparison.
- `main.pdf`: compiled and visually checked report.
- `../output/pdf/cs467_midterm_report.pdf`: final distribution copy.
- `verification.json`: source/output hashes, evidence checks, and page counts.
- `REVISION_REVIEW.md`: writing outline, paragraph roles, claim-evidence map, and remaining limitations.

Compile in this folder with `tectonic -X compile main.tex --keep-logs`, or use the Codex LaTeX editor. Both compilers passed. The previous source/PDF are preserved in `../tmp/pdfs/midterm_before_20261029/`.

## Evidence map

- Training, development, first-test counts and hyperparameter trials: `../experiments/controlled_math/data_recipe/evaluate.json`, `data_summary.json`, and `AUDIT.md`.
- Broader test counts, all method metrics, paired intervals, forecasts, and grading decisions: `../experiments/controlled_math/generalization/evaluate.json`, `evaluate_official.json`, `finalize_audit.json`, and `RESULTS.md`.
- Nonlinear and class-mean comparators: `../experiments/controlled_math/generalization/fit_extra.json`.
- CPU fit timings, token counts and GPU component timings: `../experiments/controlled_math/generalization/cost_accounting_20261029.json`, `generate.json`, and `extract.json`.
- Historical random development error sample: `../experiments/history/midterm_audit/aggregate.json` and `REVIEW.md`.
- Historical representation comparisons: `../experiments/history/multilayer_success/` and `../experiments/history/layer_norm/`.
- Original final-head AIME bias and interval: `../experiments/controlled_math/frozen_head_eval/historical_audit.json`.
- Follow-up frozen500: `../experiments/controlled_math/frozen_head_eval/evaluate.json` and `quality_summary.json`.
- Same-template MMLU diagnostic: `../experiments/controlled_math/prompt_diagnostic/evaluate.json`; official validation questions are used only for diagnostic evaluation.

Raw questions, sampled answers, vectors and fitted models remain on Modal. The report distinguishes the historical development review, new collection audits, and broader-test audit.

## Course requirements covered

Introduction with changed scope and progress; related work with limitations; data/splits and outcome counts; baselines and learned methods; features, hyperparameters and development selection; result tables; manual error analysis; concrete explanations of scarce failures, noisy labels and overfitting; and two focused next improvements. The MLP's layer mismatch with the strongest logistic head is explicit. Revised next steps target outcome coverage and development selection across task types.

## Introduction clarification, 30 October

Clarified the success-probability objective and motivation for the frozen-model predictor. Named the GSM8K-only matched-budget comparator, NLL, equal-group averaging, and the 2,396-question full-data budget. Recompiled with Tectonic and visually reviewed all five pages. The previous source/PDF and verification record are preserved in `../tmp/pdfs/midterm_before_intro_20261030/`.

## Motivation and scope revision, 1 November

Applied [research-paper-writing](https://github.com/Master-cai/Research-Paper-Writing-Skills/blob/main/research-paper-writing/SKILL.md), humanizer, and PDF skill. No skill was installed or external repository code executed. The introduction now explains expensive post-training evaluation and benchmark aggregation. Compute distinguishes initial label cost from reusable prediction. Removed pass@k as a future objective, added original-final AIME and frozen500/MMLU findings, and bounded checkpoint/agentic claims. No new training or GPU jobs were launched. Previous files are preserved in `../tmp/pdfs/midterm_before_motivation_20261101/`.

## Editorial detail policy, 1 November

Keep details needed to understand the method, fair comparisons, and reliability of conclusions. Sampling seeds, audit-batch chronology, and superseded intermediate scores belong in code and audit records. Removed the historical sample seed and condensed the audit paragraph; sample size, random selection, error examples, final results, and grading decisions remain. The seed is retained in ../experiments/history/midterm_audit/aggregate.json.

## Scope clarification, 2 November

The opening now motivates the current mathematical reasoning study through solution-generation and grading costs. It explicitly states math training and math/science transfer tests. Agentic evaluation appears as related work and a longer-term scope boundary, not an implemented experimental setting. No experimental results changed.
