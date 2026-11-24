# Hinted short-rollout pilot

**Exploratory, not a result.** Can a completed failure on a cheap, strongly hinted run predict failure on the unmodified, full-budget task better than a cheap unhinted run? This is an assisted evaluation protocol, not PreSolve's original no-reference, pre-inference setting. The target quantity is still the unhinted official pass rate.

## Run on Jupiter

Python 3.10+, no Python dependencies for the pilot. Connect it to your existing agent/benchmark runner with a small adapter. There is no benchmark, target checkpoint, grader, or model endpoint baked in. Run the CPU-only tests before starting any real job:

```sh
cd experiments/task_information/hinted_probe
python3 -m unittest -v
```

After preparing your adapter and a development manifest outside the Git checkout:

```sh
python3 pilot.py --tasks /path/to/dev.jsonl --out /path/to/dev-results.jsonl \
  --short-budget 10 --full-budget 100 --seed 42 \
  --adapter python3 /path/to/benchmark_adapter.py
```

The budgets are in units enforced by your adapter; the numbers above are only examples. `--full-budget` must match the original benchmark policy for the selected targets. Start with a handful of cases to verify payloads and cost metering. The pilot genuinely runs **all three arms**; it estimates savings by replay and will cost more than just running the original arm. Keep manifests, raw runs, credentials, and per-task outputs out of Git.

### Adapter contract

- Manifest: one JSON object per line with `id` (canonical unique task ID), `task` (complete original task text), `hint` (a fixed, correct intermediate result or starting direction, not the final answer), and `hint_cost` (cost assigned to obtaining the hint in the same unit as the run cost; `0` only if already available at no marginal cost, with provenance documented).
- The adapter is called once per arm, reads one JSON object on stdin containing `id`, `task`, `hint` (string or `null`), `budget` and `seed`, and emits one JSON object on stdout, e.g. `{"status":"pass","cost":0.21}`. Put logs on stderr. Do not count adapter crashes as model failures.
- For each call use a fresh environment. Append a non-null hint as additional context only; do not seed assistant outputs, modify the workspace, expose the official checker to the agent, or tell the agent to copy a final answer. A null hint means the original prompt, with no extra wrapper. Pin the model, scaffold, tool policy, grader, and sampling settings. Use the `id` for environment/grader lookup, not as extra prompt text.
- For a short run, return `pass`/`fail` for a completed run scored by the official checker; use `budget_exhausted` if the experiment's artificial cap interrupts it. For the original run, always return the official binary score, including for an artifact produced at the official cap. Include tool, model and grading costs, use a consistent cost unit, and log other cost dimensions separately if relevant.

### Readout and decisions

The fixed first rule would skip the original only after a **completed, graded failure** in the short run. A timeout is not treated as proof of failure. The readout reports skip coverage, original passes among skipped tasks, score undercount, and simulated net cost (all probes plus original fallbacks; hint cost charged only in the hinted arm). It reports the same policy for the independent, equally capped unhinted short run. This control starts afresh on fallback, so it is **not** the stronger continuation baseline: before a deployment claim also compare against resuming the same unhinted run and an EarlyEval-style prefix stop at comparable total cost.

Keep development tasks separate from confirmation tasks. Freeze hint construction, cutoffs, eligible tasks, and acceptable false-skip risk before a confirmation run. Do not fit or tune on its original outcomes. A nonzero rate of original passes among hinted failures is a real error, even if the benchmark average appears close. To test model capability via amount of help, later measure multiple predeclared hint strengths across the same tasks and multiple models; this first pilot tests only the skip decision.

Precedents: [Hinted Scaling Laws §2.1](https://arxiv.org/html/2611.02270v1#S2.SS1), [EarlyEval §III](https://arxiv.org/html/2609.02783#S3), [ASAP §3.2](https://arxiv.org/html/2610.19425#S3.SS2).
