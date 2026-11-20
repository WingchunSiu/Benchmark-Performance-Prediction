# Latest status — 2026-11-06, fixed-head evaluation complete

The user authorized continued evaluation, with the current method kept simple.
Use evidence from held-out questions; a general explanation of transfer is not a
prerequisite. Report benchmark-score error alongside NLL/Brier/AUROC. Treat features,
imbalance/coverage, overfitting, distribution shift, calibration, grading consistency
and evaluation uncertainty as separate possible issues. The user now prefers short
technical English, using ASD-STE100 as a guide.

`../evaluation_20261106/` contains the new fixed-head evaluation. It fixes 800
questions, 200 each from GSM8K, level-5 MATH, MMLU mathematics and MMLU science,
with two outcomes per question. MMLU groups share a four-choice template and are
balanced across the four subjects from the earlier small diagnostic. All heads and
the solver policy stay fixed. Exact matches with the recorded controlled datasets
and available pilots are excluded. The new source families are already known;
historical public MMLU data were used in other project experiments.

All 800 questions / 1,600 answers completed. Detached app
`ap-ExOlCEQvhVZF8sMCIzTDMn` and the CPU audit apps were observed stopped, with
zero tasks. Three statistical-unit tests and 20 artifact checks passed. Read
`../evaluation_20261106/FINDINGS.md`, `RESULTS.md` and `STATUS.md` for details.

Original final-head prediction / observed success: GSM8K 94.28% / 95.25%; level-5
MATH 73.51% / 66.25%; MMLU math 86.94% / 88.75%; MMLU science 89.26% / 90.50%.
Hard-math mean error is +7.26 pp, question interval [+2.19,+12.49] pp. The earlier
large science overestimate did not repeat on this expanded test sample. Science
question ranking and NLL improvement over the constant remain unestablished.
Overall equal-group NLL is 0.3533 versus constant 0.4433; mean absolute group score
error is 2.82 pp versus constant 8.34 pp. Feature distance alone does not explain
the errors.

The eight-outcome manual review flagged two source-context ambiguities. Keep all
800 official-label questions in the primary result. A separate two-item exclusion
changes affected MMLU mean errors by less than 0.5 pp. All 686 canonical MMLU
letter comparisons agree with the grader. No labels or predictor weights changed.

Raw artifacts stay on Modal. No training expansion, new predictor, calibration or
smaller-solver experiment has been launched. The 8,000-question expansion remains
paused. This suite is now examined; do not use it as an untouched final test after
method selection. No next training intervention has been selected.

## Previous status — 2026-11-01, earlier evaluations complete

## Governing motivation — latest user clarification

**Course constraint, newly checked:** final requires a new/substantively refined method beyond the midterm and beyond a linear classifier. Frozen Qwen+logistic should be treated as a linear probe; existing MLP is already in midterm. Keep logistic as reference, but data coverage/C/layer changes alone are insufficient for the final-method plan. See ../../midterm_report/COURSE_REQUIREMENTS.md. No architecture chosen or training launched by this audit.

**Further correction from user:** avoiding long rollout inference plainly reduces repeated evaluation cost. Predictor training is an initial amortizable investment; accuracy and generalization are the research bottlenecks. The cost-versus-subsampling proposal in the older paragraph below is not a required prerequisite and is not a selected action. No training was launched. The revised report removes pass@k as a future main objective; current limitations are in `../../midterm_report/REVISION_REVIEW.md`.

The project aims to **reduce the cost and latency of capability evaluation**, especially repeated post-training evaluations with expensive reasoning or agent/environment rollouts. A cheap predictor estimates how well a model would perform without executing every full rollout. This is the downstream purpose; routing, human-review triage, and pass@k forecasting are not the requested direction.

Single-question outcome prediction is a component of this goal. The decisive evaluation should compare benchmark-score estimation error versus total evaluation cost, including predictor feature extraction and label/training cost where applicable. A natural baseline is uniformly sampling fewer tasks and running the real solver under the same evaluation budget. Tracking checkpoint improvements is relevant when claiming usefulness for repeated post-training evaluation. Current fixed-model task results alone do not establish that broader claim.

No new training is authorized/launched by this clarification. The previously recommended equal-size mixed-domain training experiment below is an optional method study, **not the selected next step**. First establish whether the current predictor can reduce capability-evaluation cost at an acceptable score-estimation error.

## Completed work

User chose to keep the logistic head as the main method. Both frozen evaluations are now complete; no new head was trained. Prompt/domain results are in `../prompt_domain_20261101/RESULTS.md`. Fresh500 generation completed and committed all 2,000 answers, but its pipeline was cancelled before aggregation. Recovered by running only CPU `grade`, `evaluate`, and `quality_summary`; no GPU generation was repeated. Fresh results are in `../frozen_eval_20261101/RESULTS.md` and `evaluate.json`.

- Original final-layer logistic fresh-five-group NLL **0.296540**, versus training-success constant **0.439415**. Within-group math AUROC: GSM .852, familiar MATH .881, counting .751, geometry .909. ARC .523, based on only 22 failures in 400 answers; do not claim zero signal from the point estimate alone.
- Same-format MMLU diagnostic: original head forecasts math89.6% / science89.8%, while observed success is91.7% /72.9%. Only24 questions per group. Wording changes also change actual solver performance, so style cannot be assumed irrelevant or difficulty-preserving.
- Fresh500 mean forecast errors all have question-bootstrap intervals covering zero. This does not imply per-question calibration or accurate repeat-attempt forecasts: geometry pass@4 forecast95.2% versus observed80.0%.
- Quality audit: exactly500 questions /2,000 answers, generation complete. Eleven truncated answers, ten unparsed answers (overlap), eight pre-specified percent-unit fixes. Canonical boxed-letter ARC grading independently agrees on397/400 answers. No label correction was made from predictor performance.
- The proposed math/mixed coverage comparison was subsequently tested in [official coverage](../official_coverage_20261107/FINDINGS.md). See [RESEARCH_NOTES.md](../../RESEARCH_NOTES.md) for current work; this dated collection status is not an active plan.

The8000-question math expansion remains paused. No R-Drop, MLP, PCA-LDA, or mixed-domain training has been launched. Evaluation GPU apps and the recovery CPU apps are complete.

## Historical snapshots below — superseded by the status above

# Evaluation first — 2026-11-01

Latest steering: user said to do more evaluation **before expanding training**. Stopped collection app ap-znIbLMTogV9jT8lO4rAQ8i with `modal app stop`. Committed generation batches are preserved; do not resume data expansion, fit its new heads, or grade its fresh tests as part of the scaling study until evaluation findings justify/authorize that next phase. The stopped app may leave a cancellation traceback in collect.log; this is intentional.

Current priority is the frozen-predictor prompt/domain diagnostic in `../prompt_domain_20261101/`. Its pipeline is now being launched; check pipeline.log / local exec session for actual state. This uses one GPU sequentially for features and answers. Original final head is primary; failures of alternative LDA/layer24 heads are not evidence that the original final head shares those failures.

Two evaluation apps are now active, at most one GPU each:
- Prompt/domain app: see `../prompt_domain_20261101/pipeline.log`, local session15837. As of latest check, 96/264 prompt conditions generated; features and frozen prediction lock complete. Its `pipeline.json` and `evaluate.json` will be written locally when completed. Run its `build_report.py`, inspect paired changes and actual success before attributing error to style.
- Fresh500 frozen evaluation: **ap-Uk7GWKBvQ8mRN9qb9cygVi**, `../frozen_eval_20261101/pipeline.log`, local session5362. Reuses only the500 reserved fresh evaluation questions; zero new training or fitting. Features/prediction lock completed and generation starting. Its `remote.py` derives from the prompt diagnostic driver and returns nested evaluation; main also writes evaluate.json. Need write/read a concise report after results.
- CPU historical audit completed in `../frozen_eval_20261101/historical_audit.json`. Calculates original-final head mean bias CIs, ARC/AIME AUROC CIs and original-final pass@4 (not mixed-head numbers). This can be inspected while GPU evaluations run.
- R-Drop has NOT been implemented or launched. User asked whether it merits testing; answered that matched final-feature MLP / dropout / R-Drop is a low-priority cheap ablation after evaluation, not a presumed gain. Earlier midterm MLP was on layer24 while best logistic used final; not a matched architecture comparison.

## User requests

Scale the original fixed 8B predictor's training data; inspect LDA's poor probability estimates; determine whether poor transfer is due to prompt/answer format or different questions. User prefers concise Chinese. No subagents. At most two project GPUs concurrently. Do not resume the separate cancelled 9B pipeline or mix its labels into this study.

## Completed LDA inspection

`../shrinkage_lda_20261101/probability_audit.json`: independent residual covariance + Cholesky + Gaussian density ratios match stored LDA (coef error 4.1e-13; logit error 1.1e-11). No formula/label-direction bug found. Dev-only affine calibration slope .218, intercept 1.416 reduces cross-fitted dev NLL .81847 to .30378, but historical nine-group NLL remains .54186 vs original logistic .30527. Original logistic curvature-based local effective df ~101.95, despite 4097 nominal parameters. These are diagnostics, not guarantees.

## Current 8000-question collection

- Remote root `/runs/cs467-predictor-scale-20261101-v1`; data volume `cs467-public-outcomes-20261023`; model cache `cs467-self-success-cache`.
- Pinned Qwen3-8B revision b968826d..., non-thinking, .7/.8/top_k20, 8192 tokens. Existing 2396 questions retained; 5604 new official training questions. Full pool: GSM3250 + easyMATH1500 + harderMATH3250. Same five MATH training topics, no geometry/counting training.
- Main learning curve uses one outcome per question, old questions' first audited sample; original two-outcome baseline remains separately reported. Sizes1000/2396/4000/8000; three nested metadata-only subset seeds, one full8000 fit. Dev260 original weighted math score selects C independently per condition.
- Fresh test500 = 100 GSM +100 familiarMATH +100 counting +100 geometry +100 ARC, four attempts each. Fresh labels must not be graded until model/prediction lock exists. No new training from old test questions.
- Preparation completed (`prepare.json`). 9260 total records, 7604 new answer samples planned. Old3156 feature/label rows copied by original index, exactly.
- Collection running in detached Modal app **ap-znIbLMTogV9jT8lO4rAQ8i**, URL `https://modal.com/apps/michaelxiao1219/main/ap-znIbLMTogV9jT8lO4rAQ8i`.
- Local exec session99145; `collect.log` contains progress. `collect()` remote parent runs exactly two generation workers, then one feature extractor after both finish, then CPU training-only grading. All raw artifacts remain remote.
- Last observed generation: shard0 1792/3052, shard1 1664/3052 (not complete). Check latest log rather than treating this snapshot as live.
- `experiment.py`, `remote.py`, `build_report.py` ready. Sampling test passed. Collection source snapshot already includes fitting/evaluation methods.

## Pending execution after collection

1. Confirm collect completion (`collect.json` or log). If local client disconnected, inspect remote metadata with CPU `--stage status`; avoid re-running GPU stages just to retrieve existing artifacts.
2. Run `modal run exploration/predictor_scale_20261101/remote.py --stage audit_train` and inspect 16 bounded new-training examples (terminal only; no local raw files).
3. Run `--stage fit` (CPU). Reuses fixed baseline, validates copied features and original predictions, fits nested learning curve; writes prediction lock before fresh grading.
4. Run `--stage grade_test`, then `--stage evaluate`; generate report with `python3 exploration/predictor_scale_20261101/build_report.py`.
5. Read actual results, report effect sizes/limits, retain original baseline unless evidence warrants a distinct candidate. Do not pick a size/seed using test results.

## New prompt/domain diagnostic (authorized; queued)

`../prompt_domain_20261101/`: protocol and CPU preparation complete. 96 base questions; 264 prompt conditions; 1056 new answers planned. Existing24 free-response math +24 ARC; MMLU24 math +24 science from official validation split (diagnostic only), four subjects/six questions each. MMLU revision c30699e8356da336a370243923dbaf21066bb9fe.

Variants: original; swap only Solve/Answer first sentence with identical response requirements; for MC only use numeric1–4 options and explicitly request option number, preserving option contents/order. Re-generate all conditions with four outcomes, including original, same base-question seed across variants. No assumption that style leaves true success unchanged.

Frozen heads: original final logistic, original full-data layer24 logistic, LDA raw, LDA with already fixed math-dev calibration. Feature extraction records both layer24 and final. Predict/hash before generation and grading. Small exploratory paired question bootstrap; same-format MMLU math/science comparison is descriptive, not randomized domain assignment.

`prepare.json` exists; no diagnostic GPU stages launched yet. `experiment.py` includes prepare/extract/predict/generate/grade/evaluate; `remote.py --stage pipeline` runs them sequentially on one H100. Start **after current collection completes** so project-wide concurrency remains <=2. It can run alongside CPU main-head fitting. Rendering tests3 passed. Need add a short report builder or inspect `pipeline.json`'s nested `evaluation` and save a concise RESULTS.md.

## Clarifications already communicated

- 5604 new questions = GSM2454 + easyMATH700 + harderMATH2450. Standard questions/references are from pinned HF datasets; new generated records are this solver's answers/outcome labels.
- Current math focus is proposal scope/control, not a technical requirement. This expansion tests quantity within math, not multi-domain training.
- Historical MMLU/TriviaQA outcomes remain useful baselines but use different/incompletely recorded prompts/policy and contain known grading inconsistencies; don't silently mix them as current-policy labels.
- Tev general-task labels are task answers, not this solver's future success. BoolQ/AGNews/MMLU can also serve as question sources: have fixed8B answer, grade against reference, then use success labels. General decision warm-start is a separate, untested full two-stage proposal hypothesis.
