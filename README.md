# PreSolve

**Given a task and a target model, estimate how difficult that task is for the model without completing its full inference.**

Task-level success forecasts can support cheaper model evaluation and difficulty-based training-data selection. Historical outcomes provide factual evidence; hidden states, trained readers and explicit outcome memory are methods under investigation.

Start with **[RESEARCH_NOTES.md](RESEARCH_NOTES.md)** for the motivation, established evidence and current experiment. It is the single current research entry. Dated experiment documents describe their own runs; their old “next steps” are not the current agenda.

| Directory | Contents |
|---|---|
| `predictor/` | Reusable midterm 8B baseline and verification |
| `exploration/` | Experiment code, registered configurations, aggregate results and figures |
| `research_review_20261107/inventory.md` | Index of past experiments, including completed and deferred work |
| `proposal/`, `midterm_report/` | Original project motivation, submitted methods and progress |
| `final_report/` | Report source, mathematical formulation and writing checklist |

## Running experiments

Python 3.11 and an authenticated Modal account are required for the remote runners. Each runner pins its dependencies and mounts its declared volumes.

```sh
python3 -m unittest discover -s exploration/general_task_prediction_20261119 -p 'test_*.py'
modal run exploration/general_task_prediction_20261119/runner.py
python3 exploration/general_task_prediction_20261119/build_report.py
```

Check the active-run status in `RESEARCH_NOTES.md` before launching a run. Remote prediction/model locks allow completed stages to be reused.

Raw questions, model outputs, features and weights are stored on Modal; the main volume is `cs467-public-outcomes-20261023`. The repository tracks code, configurations, aggregate evidence, figures and report source/PDFs. It excludes raw data, model binaries, local environments, credentials and temporary document copies.
