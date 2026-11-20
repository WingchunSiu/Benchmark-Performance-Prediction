# Generalization evaluation

Completed 28 October 2026. Seventeen fixed predictors, nine evaluation panels, 1,051 audited questions, four answers per question. GPU collection and representation extraction used Modal H100s.

Start with [RESULTS.md](RESULTS.md), then [TABLES.md](TABLES.md) for all methods and panels. [PROTOCOL.md](PROTOCOL.md) defines the evaluation policy. [SUMMARY.json](SUMMARY.json) and [evaluate.json](evaluate.json) contain aggregate metrics. [evaluate_official.json](evaluate_official.json) keeps the original reference-only membership as a sensitivity view.

The main matched-budget comparison is mixed versus word-problem training, 796 questions and two answers per question for each. Mixed training reduces average probability loss by 29.9% overall and 34.7% across the five new-source groups. The full-data final-layer head has the lowest overall loss, 0.305.

## Reproduction

From `/Users/michaelx/school`, use:

```sh
/opt/miniconda3/bin/modal run --detach cs467/project/experiments/controlled_math/generalization/remote_run.py --stage STAGE
```

Stages in dependency order: `prepare`, `fit_extra`, `extract`, `generate`, `audit_manifest`, `eligibility`, `predict`, `grade`, `audit_outcomes`, `audit_compact`, `finalize_audit`, `grade`, `evaluate`, `evaluate_official`, `verification`. Training, extraction and generation can run independently after preparation. The actual run froze eligibility and predictions while generation was running, before grading. Keep the client alive for the four-function generation stage. Completed generation shards are reused.

`audit*` stages print bounded raw review material without saving it locally. Other stages return aggregate metadata. `finalize_audit` preserves the first scoring pass remotely and records the two reference quarantines. `build_report.py` produces local tables and compact summaries from aggregate results.

Raw questions, outputs, vectors, fitted predictors, frozen predictions and audit samples stay on Modal volume `cs467-public-outcomes-20261023`, under `/runs/cs467-generalization-eval-20261028-v1`. Model weights are cached in `cs467-self-success-cache`. `verification.json` records code and prediction checksums and verifies record counts, four answers per question, unchanged predictor files and unchanged predictions. All collection and evaluation jobs are complete.
