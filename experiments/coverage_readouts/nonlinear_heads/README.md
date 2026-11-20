# Nonlinear success-prediction head

**Completed November 7, 2026.** The low-rank bilinear residual, size-matched MLP
and linear residual are trained and evaluated on cached official MMLU-Pro outcomes.
The nonlinear attempt does not improve the four-condition macro result over the
existing linear head: NLL +0.00384, subject-score MAE +0.263 pp. See
[findings](FINDINGS.md) and [complete results](RESULTS.md).

Input: final normalized hidden state at the final prompt position, after the full
official prompt prefill. No generated reasoning hidden states enter the predictor.
Labels: the answering model's already collected official success/failure outcomes.

The run reuses all 1,692 cached question representations per solver from
`official_coverage_20261107`: 600 outcome labels per training recipe, 180 shared
dev questions and 512 held-out biology/physics questions. Both solvers and both
recipes are retained. It is a regression/exploratory study on previously seen test
questions. No new benchmark generation, prompt modification or regrading occurs.

The new branch adds eight products of pairs of learned 64-D projections to the
frozen original linear logit. U, V and a are jointly trained. All source records,
vectors, transforms, model weights and per-question predictions stay on Modal
volume `cs467-public-outcomes-20261023`, run `/runs/cs467-nonlinear-head-20261107-v1`.
The original source run remains unchanged.

## Main artifacts

- `DESIGN.md`, `protocol.json`: fixed architecture, seed rule, training and reporting.
- `models.py`: heads and synthetic implementation checks.
- `research.py`: source-only fitting, projection, dev selection, frozen predictions,
  cached evaluation, paired intervals and artifact checks.
- `remote.py`: CPU-only Modal entry point. At most two fitting workers.
- `prepare.json`, `fits.json`: code/source hashes, full trial metadata and selections.
- `evaluation.json`, `verification.json`: all conditions, seeds and checks.
- `build_report.py`: aggregate-only numerical tables and three scientific figures.

Run from `/Users/michaelx/school`:

```sh
/Library/Frameworks/Python.framework/Versions/3.11/bin/modal run cs467/project/experiments/coverage_readouts/nonlinear_heads/remote.py --stage pipeline
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 cs467/project/experiments/coverage_readouts/nonlinear_heads/build_report.py
```

Completed trials resume from matching cached artifacts; source and code hashes
must match. Do not edit the locked training code and silently reuse the run ID.
New scientific choices belong to a separately recorded experiment.

[Completed Modal run](https://modal.com/apps/michaelxiao1219/main/ap-9wgRDYfbb5EzIOwmY6fBY5).
All workers ended; no GPU was used.
