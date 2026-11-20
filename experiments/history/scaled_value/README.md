# Scaled, all-cloud Qwen3 value forecasting

Read `DESIGN.md` for the target and mathematical choices; `protocol.json` fixes the run. No base weights, new trajectories, feature arrays or optimizer states are downloaded to the laptop.

```sh
# First validate actual GPU gradients, no-op initialization, frozen solver and adapter checkpoint restoration.
modal run remote_run.py --stage smoke

# Durable cloud controller automatically handles collection, training, prediction-before-test-generation and evaluation.
modal run --detach remote_run.py --stage run

# Read small summaries only. Safe while the controller runs.
modal run remote_run.py --stage status
```

Private run volume: `cs467-scaled-value-20261022`; inside Modal its run directory is `/runs/cs467-scaled-value-qwen3-20261022-v1`.

Important remote artifacts: `status.json`, `manifest.json`, `training/progress.json`, `training/best/adapter/`, `training/best/state.pt`, `training/latest/`, `MODEL_LOCK.json`, `PREDICTIONS_LOCK.json`, `metrics.json`, `REPORT.md`, `completion.json`.

Chunks commit individually. Rerunning the same protocol resumes cached collection and latest training state. A failed run records the error in cloud `status.json`; it does not silently change the solver or test selection. Use a new run id/protocol for scientific changes after observing test outcomes.
