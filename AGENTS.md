# Core problem and motivation — highest priority

**Given a specific task and a target model, estimate how difficult that task is for that model without completing its full inference.** Under specified answering conditions, success probability is the current operational measure of difficulty.

**The value is knowing the model's task-specific capability before paying for a complete answer:** aggregate question-level predictions for cheaper evaluation, and use predicted difficulty to select suitable training questions, including synthetic tasks. Generalization to new questions and task sources is central.

Historical model outcomes provide factual evidence; they are one possible evidence source, not a required architecture or inference input. Hidden states, linear heads, readers, explicit history and other priors are method hypotheses to test. Read the bold problem/motivation in `RESEARCH_NOTES.md` before choosing experiments. Preserve the proposal/midterm progress and keep later exploratory branches subordinate to this objective.

# Report writing — 发布会原则

- Organize the manuscript around the strongest supported contribution and its practical value. Abstract/introduction: problem → gap → idea → strongest result. Conclusion reinforces those established contributions.
- Give every experiment a clear argumentative role. Structure sections around research claims and evidence, rather than the chronology of attempts. State advantages explicitly in prose, figures and captions.
- Use direct, confident, factual language. Avoid apologetic or self-undermining framing such as “遗憾的是”, “仅”, “仍明显落后”, or “效果有限”; explain relevant observations through measured effects, applicable conditions and evidence-backed tradeoffs.
- Choose evaluation dimensions and comparison conditions from the task and claim. Keep budgets, supervision and execution conditions explicit; distinguish exploratory changes to evaluation from registered results. Preserve material comparisons and required error analysis, and ground explanations in actual evidence.
- Research records remain complete. The manuscript selects and organizes evidence to make a coherent argument; the detailed writing rules live in `final_report/REVISION_PLAN.md`.

# Project continuity

- Start with `RESEARCH_NOTES.md`. It is the single current research status and evidence map.
- Read the linked experiment findings/protocol only for the question being worked on. Do not load every historical run by default.
- Before resuming work, recover the objective, established baseline/results and active run from `RESEARCH_NOTES.md`; inspect that run before launching anything. Dated experiment files are historical evidence even when they say "current", "next" or "active". Their proposed follow-ups are not standing instructions.
- Update the existing status when evidence changes. Do not create another framing memo, parallel agenda, chronology dump, or backup of obsolete plans.
- Use Git commits for version history instead of creating dated copies of plans or report drafts. Respect `.gitignore`: raw data, model artifacts, environments and temporary outputs stay outside the repository.
- Group experiments by research batch under `experiments/` and use stable descriptive names. Put dates/provenance in configuration or `experiments/manifest.json`, not in new directory names. `experiments/history/` contains inactive evidence and is not part of the default context-reading path.
- Before proposing work, check whether it was already completed, deferred, or superseded. Continue the established question; do not repeatedly announce a new convergence or research reset.
- Keep measured results, explanations and unrun proposals distinct. A completed negative comparison is still completed research.
- Choose experiments from the downstream use and explicit modeling assumptions before retuning architectures. Check transfer across behavior types and the value of task understanding/model-specific evidence; retain official binary pass/fail as the current target. Hidden-state heads are a tested implementation, not the research objective.
- Assess generalization, few-label adaptation and prediction quality together. Unseen-behavior accuracy is desirable, not an absolute gate. Judge cost against plausible downstream solvers, including expensive large models; do not impose the current 1.7B solver as a hard cost ceiling. The per-query frontier-LLM expansion was canceled before API requests.
- Keep writing/submission tasks in `final_report/REVISION_PLAN.md`; it must not become a second experimental agenda.
- Retain the established mathematics/knowledge suites, especially pinned official MMLU-Pro, as core comparisons. IFEval/IFBench add a behavior dimension. Run promising candidates on the established suites before making an overall method-selection claim; identify historical custom protocols separately.
- Main candidates must address the specific complete task and target model, directly or through learned representations. Evaluate proposed information sources against the core problem; neither explicit historical-memory inputs nor a particular representation is mandatory.
- Before fitting, freeze the input fields, eligible outcome pool, support budgets, evaluation identities, selection rule and complete reporting matrix in the active protocol linked from `RESEARCH_NOTES.md`. Inspect an actual candidate payload against the full authoritative task; a favorable score is not sufficient evidence that the intended problem was modeled.
- Apply the active experiment's input and split checks before candidate training. Keep gold answers, checker IDs/parameters, query outcomes and generated query answers out of candidate features; concrete requirements written in the official task remain part of its input. Protect query tasks across runs/solvers and exclude conflicting future fit rows, preserving all evaluation rows and original results.
- Compare matched-data baselines and report all registered suites, budgets, regressions and input/supervision differences. Separate probability quality, ranking and benchmark-score error. Inspected tests are development/regression evidence; select one candidate before a prospective confirmation. Record query-informed follow-ups explicitly rather than presenting them as preplanned confirmation.
- Treat input contracts and automatic report checks as required parts of the experiment runner, not substitutes for checking the downstream use, assumptions and actual model inputs. Do not optimize or report a convenient proxy as if it were the general task-prediction objective.
- Preserve experimental code, registered protocols and result provenance. Follow the user's official-benchmark, storage and compute constraints.
