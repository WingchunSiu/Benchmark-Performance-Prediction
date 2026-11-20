# Fixed-goal SWE pilot

Predict whether Qwen3.5-9B will resolve a repository issue before its first action. The solver stays frozen; a small prediction head learns from public repeated success/failure records.

Completed 30 October 2026. Read [RESULTS.md](RESULTS.md). The first last-token heads showed overfitting; a targeted issue-token pooling follow-up reduced the gap and returned performance close to the constant baseline. Repeated labels were stable. The next priority is restoring the Qwen3.5-9B mathematics baseline and testing mathematics-only, SWE-only and joint supervision before deciding the next data expansion.

- [Protocol](PROTOCOL.md): prespecified comparisons and task-disjoint evaluation.
- `label_profile.json`: 50 tasks, 16 attempts per task, 25 Django and 25 Sphinx tasks; matching 4B label summary.
- `label_reliability.json`: agreement between two halves of each task's repeated attempts.
- `experiment.py`, `remote_run.py`: data preparation, Modal feature extraction and nested cross-validation.
- `fit_evaluate.json`, `fit_issue.json`: original and issue-pooling results, including 20/40-task learning curves and repository holdouts.
- `verify.json`: task separation, feature checksums, reloaded prediction equality and metric recomputation.
- `filter_outcomes.json`: explicit exclusion of unscored verifier/infrastructure failures. Cleaned trial files are under the cloud run's `cleaned/` directory: 795 records for 9B and 796 for 4B. The previous 9B training labels already excluded these five trials and remain unchanged.

This round uses SWE labels directly. A future mathematics-only versus mathematics-plus-SWE comparison would collect mathematics outcomes from the same Qwen3.5 solver.

Public source: https://huggingface.co/datasets/ZhuofengLi/Harbor-SWE-Trajectory

Cloud run: `/runs/cs467-swe-prediction-20261030-v1`, volume `cs467-public-outcomes-20261023`. Raw trajectories, prompts, representations and fitted heads stay on Modal. Local files contain code and aggregate summaries.
