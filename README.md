# PreSolve

**Given a task and a target model, estimate how difficult that task is for the model without completing its full inference.**

We study inexpensive capability evaluation: how reliably information available before answering can predict a model's success on new questions, and at what inference cost. Benchmark evaluation is both a direct use and the setting for testing these forecasts. Knowing model capabilities can also support model selection, training-data selection, training-gain forecasting, and routing. Historical outcomes provide factual evidence; hidden states, trained readers and explicit outcome memory are methods under investigation.

## Start here

| If you want to… | Open |
|---|---|
| See what is active or decide what to run next | **[RESEARCH_NOTES.md](RESEARCH_NOTES.md)** — the single current research entry |
| Find the official 1.7B baseline and its matched comparisons | [Complete-task comparison results](experiments/task_information/full_task_history/RESULTS.md) |
| Compare the original knowledge tasks with the added code benchmarks | [Joint-suite comparison](experiments/task_information/benchmark_specific/score_confirmation/joint_suite/RESULTS.md) — matched labels, pooled/independent heads and MoE routing |
| Look up an older result or see why a line of work stopped | [Evidence inventory](research/inventory.md) — one row per collection, with status and finding |
| Find code, protocols, and reproduction files | [Experiment collections](experiments/README.md) |
| Reproduce the midterm 8B baseline | [Midterm predictor](predictor/README.md) — the earlier custom protocol |
| Work on the manuscript | [Final report revision plan](final_report/REVISION_PLAN.md); original submissions in [proposal/](proposal/) and [midterm_report/](midterm_report/) |

An old experiment's “next steps” describe that run, not the current agenda.

## Running experiments

Python 3.11 and an authenticated Modal account are required for the remote runners. Each runner pins its dependencies and mounts its declared volumes.

For a local smoke test of the official comparison code:

```sh
python3 -m unittest discover -s experiments/task_information/full_task_history -p 'test_*.py'
```

For remote reproduction, use the runner linked from the [experiment index](experiments/README.md). Check [current run status](RESEARCH_NOTES.md) before launching; read published results or reuse completed remote stages instead of relaunching them by default.

Raw questions, model outputs, features and weights are stored on Modal; the main volume is `cs467-public-outcomes-20261023`. The repository tracks code, configurations, aggregate evidence, figures and report source/PDFs. It excludes raw data, model binaries, local environments, credentials and temporary document copies.
