# Pre-execution success prediction: historical evaluation proposal

Archived proposal, 29 October 2026. The six-panel collection below is deferred. The active plan is [PLAN.md](PLAN.md), with scope defined in [FIXED_GOAL_SCOPE.md](FIXED_GOAL_SCOPE.md). The subsequent BFCL experiment is also archived and excluded from the active evaluation.

## 1. Question and prediction target

Given a new question, predict the probability that fixed Qwen3-8B answers it correctly in one sampled attempt. Compute the prediction from the initial prompt, before generating a solution. Average question probabilities to forecast success on a task collection.

Evaluate two useful properties together:
- Forecast accuracy: predicted versus observed success for a collection and its subgroups.
- Question discrimination: whether higher-probability questions actually succeed more often.

ID means a fresh question from a source/task family represented in predictor training. OOD means a source or task family absent from predictor training. These labels describe our predictor's training, not the pretrained solver's exposure.

## 2. Evaluations already completed

Earlier work used historical MMLU (multisubject multiple-choice) and TriviaQA (knowledge QA) outcomes. The layer study trained on 6,741 MMLU questions, selected settings on 793 development questions, and evaluated 2,439 fresh questions from training subjects plus 3,090 questions from other subjects. Separate cross-source experiments tested MMLU-to-TriviaQA and the reverse. These used historical single-answer labels.

The current training collection contains 2,396 audited questions from GSM8K and MATH, with two generated answers each. Its development set has 260 questions with six answers each. The first test has 500 questions with six answers each: 350 familiar-family questions and 150 counting/probability questions, a family omitted from training. Geometry is a development family.

The subsequent broad test has 1,051 audited questions, four answers each:

| Group | Questions | Relationship to current predictor training |
|---|---:|---|
| Fresh GSM8K | 100 | Familiar source |
| MATH, trained topics | 100 | Familiar source and families |
| MATH, counting/probability | 100 | Held-out training family |
| MATH, geometry | 100 | Family used in development; fresh test questions |
| SVAMP | 149 | New word-problem source |
| ASDiv | 150 | New word-problem source |
| AIME 2024 + 2025 | 60 | New hard-math sources |
| DeepMath | 143 | New advanced-math source |
| ARC-Challenge | 149 | New science source and multiple-choice format |

These existing sets become the regression suite: use their saved outcomes to see whether a revision preserves previous strengths. Report them separately from the fresh evaluation. Existing labels are reused; no new solver answers are required for regression comparisons.

## 3. Next fresh evaluation: six groups, 600 questions

| Group | Planned questions | Selection | Purpose |
|---|---:|---|---|
| GSM8K official test | 100 | Fresh eligible questions | Familiar, easier math control |
| MATH official test | 100 | Trained families; 20 per source level 1–5 | Familiar math across difficulty |
| OlympiadBench | 100 | English, text-only, open-ended competition math (`OE_TO_maths_en_COMP`); machine-checkable numerical/expression answers | New hard-math source |
| GPQA Diamond | 100 | Subject-proportional sample across physics, chemistry, biology | Harder science multiple-choice transfer |
| MBPP+ | 100 | Python tasks from the corrected EvalPlus distribution | Basic executable coding transfer |
| LiveCodeBench | 100 | Code generation, `release_v5`; 30 easy, 40 medium, 30 hard | Coding transfer across difficulty |

Use four independent solver answers per question: 2,400 new answers in total. Four outcomes provide success-frequency observations; primary conclusions use groups of questions. Single-question frequencies are reported as counts out of four.

Use the specified LiveCodeBench release, not a moving latest alias. Sources and grading packages are pinned to exact revisions during preparation, before collection. For MBPP+, record the dataset version and file hash explicitly; the project's releases have changed task membership.

Select with seed 20261029. Remove overlap with all prior training/development/test/pilot questions using normalized text and source IDs. Check likely near-duplicates against prior pools using text similarity; review those candidates before generation. In particular, competition datasets can share questions. Reject proof/image-dependent math and invalid references before selecting from the remaining pool. Use a deterministic reserve order to replace ineligible items. If a stratum has insufficient eligible items, record a policy amendment before any outcomes are generated.

Balance using source difficulty and task categories, rather than selecting questions based on whether Qwen succeeds. Keep the original success/failure proportions in reporting. Save selected IDs, exact prompts, source revisions, grading versions and a manifest checksum on Modal before generation. New sets remain evaluation-only for this round; any later training expansion uses disjoint questions.

## 4. Solver and grading

Keep the existing Qwen/Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`, non-thinking, temperature 0.7, top-p 0.8, top-k 20, maximum 8,192 generated tokens, BF16, maximum model length 10,240. Record prompt length and stopping reason. Features are from the last prompt token using exactly the prompt the solver receives.

Math: existing boxed-answer prompt and audited mathematical-equivalence checker; use OlympiadBench's documented answer semantics where needed. Verify each reference against itself before collection.

GPQA: one deterministic option shuffle per question, shared by every predictor and all four answers; request a boxed option letter. Score the selected answer against the corresponding key.

Coding: one Python solution without execution feedback or repair. Supply the task, required interface and public examples; hidden tests and reference solutions are available only to the grader. Grade MBPP+ on its full augmented tests and LiveCodeBench with its published test harness. Freeze code extraction, Python environment and timeout settings before collection, after smoke-testing reference solutions. Run generated code in isolated Modal containers without credentials or network access. A solution must pass all required tests. Infrastructure errors trigger reruns; syntax errors, test failures and solution timeouts are outcomes.

Audit ten randomly selected questions per new group and their answer grades, plus parser/runtime anomaly flags. Correct checker defects consistently across all methods. Record question-reference defects separately and retain the original result alongside any audited membership change.

## 5. Comparators

Carry the existing frozen models into the fresh evaluation:

1. Constant probability: the historical training success rate for every question.
2. Text-feature predictor: the existing TF-IDF model, which uses word occurrence features.
3. Verbal confidence: the solver reports a probability from the question alone, using the existing confidence prompt and parsing rule.
4. Mixed-data layer-24 linear head: 796 training questions.
5. Full-data final-layer linear head: 2,396 training questions; primary existing candidate.
6. Full-data layer-24 linear head: same 2,396 questions, for the representation comparison.

Also complete the controlled comparison on cached training/development data before fresh outcomes are inspected: class-mean direction plus probability mapping, and a 256-unit neural-network head, each on layer 24 and the final layer. Compare each method at the same layer and on the same 2,396 questions. Class-mean direction means the difference between average successful and unsuccessful question vectors. The neural-network head adds one learned nonlinear transformation before outputting a probability.

Use training-only feature standardization and existing development data for all fitted choices. For linear heads retain C in {1e-5, 1e-4, 1e-3, 1e-2, 1e-1}; for neural heads retain weight decay in {1e-4, 1e-2, 1e-1}, learning rate .001, batch 128, maximum 100 epochs, patience 10. Keep the existing development selection score. Fix neural seed to 20261029. Save all predictions before grading fresh outcomes. Data-budget comparisons and method comparisons get separate tables.

Any common per-vector normalization control is a separate, prespecified layer diagnostic using old data. Freeze its configuration before adding it to fresh tests. The core evaluation does not wait for a broad architecture search.

## 6. Reporting and decision rules

Main table for every method and test group:

`questions | actual success | predicted success | signed error (percentage points) | absolute error | NLL | AUROC`

- Mean success error is the main practical metric. Example: 70% predicted versus 65% observed is +5 percentage points.
- Report familiar math (two groups), new-source math (one), science (one), and coding (two) separately. Also show the equal-weight six-group average absolute error and worst group. Old and new suites stay separate.
- NLL is a probability scoring loss; lower is better. It checks the individual predictions as well as the collection average.
- AUROC measures how well predictions rank successful versus unsuccessful attempts; 0.5 corresponds to random ordering. Compute it within sources before summarizing, using the repeated outcomes with equal total weight per question.
- Within every group, divide questions into five equal-size groups by predicted probability. Show their predicted and observed success. Also report MATH levels, GPQA subjects, and LiveCodeBench difficulty. This checks whether correct overall means hide opposite errors.
- Give 95% intervals using 2,000 paired bootstrap resamples of whole questions within each group, preserving four answers together. Bootstrap means recomputing a statistic after repeatedly resampling the questions.

Practical working target: average absolute benchmark forecast error at most 5 percentage points, no individual source above 10 points, and better within-source probability loss/ranking than the constant baseline. These tolerances are chosen for rough advance evaluation, not taken from an established benchmark standard. Report values and intervals, not only a pass/fail designation.

Pass@4 (at least one success in four attempts) is a secondary report using the same outcomes. State the prediction rule and compare directly with observed four-attempt successes; it does not select the main predictor in this round.

## 7. Use results to choose the next training change

- Familiar math strong, new hard math systematically high: add diverse hard-math training outcomes, including persistent failures.
- Both science and coding show shifts: add disjoint cross-domain training pools and development sources; repeat the same frozen regression suite.
- Ordering is useful but probabilities shift: compare a probability adjustment learned on separate development sources against broader training data.
- Mean accuracy looks good but probability groups overlap: improve the question representation or predictor; report the limited question-discrimination signal directly.
- Failures concentrate at the output limit: measure a separately specified larger-budget answering policy on a reserved subset. Keep policy-specific success labels distinct.

The deliverable is a source-by-source map of where pre-execution forecasts are useful, with a concrete training action for the largest recurring error. Multi-turn agent tasks follow as a separately specified policy after this evaluation.

## References and local evidence

- Existing broad protocol and results: `../../controlled_math/generalization/PROTOCOL.md`, `RESULTS.md`, `evaluate.json`.
- Training collection: `../../controlled_math/data_recipe/PROTOCOL.md`.
- Historical layer experiment: `../multilayer_success/REPORT.md`.
- OlympiadBench: https://github.com/OpenBMB/OlympiadBench
- GPQA: https://github.com/idavidrein/gpqa
- EvalPlus and MBPP+: https://github.com/evalplus/evalplus ; https://github.com/evalplus/evalplus/releases
- LiveCodeBench: https://github.com/LiveCodeBench/LiveCodeBench ; https://huggingface.co/datasets/livecodebench/code_generation_lite

All GPU work and raw data remain on Modal. This document fixes policy and sampling rules; preparation will produce the exact version/ID manifest before a new evaluation starts.
