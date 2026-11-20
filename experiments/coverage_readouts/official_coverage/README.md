# Official-protocol label-coverage experiment

Research question: with the same number of outcome labels, does training on more
subjects improve success prediction for whole subjects excluded from training and
development?

**Completed.** See [findings](FINDINGS.md) and [full results](RESULTS.md). Broader
labels improve the point AUROC in both solvers, while subject score errors change
from 11.22 to 9.98 pp for 1.7B and 3.16 to 10.10 pp for 8B. Both primary NLL
intervals include zero. All 131 integrity, adapter and aggregate checks pass.

The [design](DESIGN.md) and [protocol](protocol.json) were written before collecting
outcomes. The [preparation manifest](prepare.json) records the resulting split and
prompt hashes. Both solvers use identical question identities and exact prompt
tokens. This experiment uses the author MMLU-Pro local CoT implementation without
changing its questions, prompts, sampling, extraction or scoring. Resource-only
batch scheduling is recorded separately. These are category-subset scores.

| Predictor role | Questions |
|---|---:|
| Math-only training | 600 math |
| Mixed training | 200 math + 200 chemistry + 200 engineering |
| Shared development | 60 each: math, chemistry, engineering |
| Held-out test | 256 biology + 256 physics |
| Unique questions per solver | 1,692 |

The 200 mixed-training math questions are nested within the math-only training
set. Transforms are shared between recipes and fit on the unlabeled 1,000-question
training union only. Outcomes, feature representations and fitted heads are
separate for Qwen3-1.7B and Qwen3-8B.

Raw records, prompts, answers, feature arrays, weights and heads remain on Modal:
volume `cs467-public-outcomes-20261023`, path
`/runs/cs467-official-coverage-20261107-v1`. Weights cache uses
`cs467-self-success-cache`. Local artifacts contain only code, configuration,
aggregate metrics, checks and figures.

## Files

- `DESIGN.md`, `protocol.json`: prospective comparison, endpoints and interpretation.
- `official_sources.json`, `official/`: exact pinned upstream code, prompt and license.
- `inventory.json`, `prepare.json`: source inventory and pre-outcome split provenance.
- `research.py`, `remote.py`: sampling, features, unchanged-author execution adapter,
  fitting, test lock, analysis and integrity checks.
- `check_adapter.py`, `adapter_checks.json`: synthetic checks against original pure
  author functions, including the second-pass random fallback behavior.
- `plot_results.py`: scientific figures from aggregates only.
- `evaluation.json`, `verification.json`: written after both solvers finish.
- `diagnostics_remote.py`, `diagnostics.json`: descriptive source/dev/test errors,
  frozen-file checks and an independent numerical NLL check; no fitting.

Run from `/Users/michaelx/school`:

```sh
/Library/Frameworks/Python.framework/Versions/3.11/bin/modal run cs467/project/experiments/coverage_readouts/official_coverage/remote.py --stage pipeline
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 cs467/project/experiments/coverage_readouts/official_coverage/plot_results.py
```

At most two A100-80GB GPUs. A completed category is cached remotely with its exact
official counts, labels, outputs and RNG state; a restart preserves it. The
prediction lock precedes all test outcomes for that solver. Do not edit locked
code and silently resume; use an explicit amendment or a new run if needed.

![Study design](figures/study_design.png)

Main execution: [Modal run](https://modal.com/apps/michaelxiao1219/main/ap-1Tl01WytgHIuf5v7ozKXQp).
All experiment GPU tasks finished.
