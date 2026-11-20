# Archived: BFCL pre-action forecasting

Archived 30 October 2026 at the user’s request. Excluded from active training, method selection and evaluation. Do not reuse this version’s fitted predictors for the current project. Existing artifacts are preserved as historical records.

Current work follows [the fixed-goal plan](../preexecution_eval_20261029/PLAN.md). Historical findings: [RESULTS.md](RESULTS.md).

- [Protocol](PROTOCOL.md): fixed target, grouped splits, initial inputs and comparisons.
- `prepare.json`: data provenance, input checks, group/split counts.
- `extract.json`: Modal H100 feature extraction summary.
- `fit.json`: CPU fitting, development selection and prediction checksums.
- `evaluate.json`: complete aggregate metrics and paired bootstrap intervals.
- `behavior_details.json`: failure timing and manual-development-audit summary.
- `verify.json`: passed integrity and split checks.
- `experiment.py`, `remote_run.py`: runnable Modal stages.
- `build_report.py`: regenerate the report from aggregate results.

Main run: `/runs/cs467-bfcl-prediction-20261030-v1` on Modal volume `cs467-public-outcomes-20261023`. Raw records, vectors, predictions, fitted weights and detailed audit stay there. There were no new agent rollouts.

Run a stage with `/opt/miniconda3/bin/modal run --detach exploration/bfcl_prediction_20261030/remote_run.py --stage STAGE` from the project directory. Completed preparation, extraction and fitting return their saved artifacts. Do not reuse this run directory for revised predictions; use a new run for follow-up experiments.
