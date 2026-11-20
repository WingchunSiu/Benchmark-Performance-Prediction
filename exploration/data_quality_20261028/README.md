# Training data for success prediction

This experiment makes data coverage and label quality the main intervention. The same Qwen3-8B model answers every question with a recorded policy. A small predictor learns its success probability from question-only features.

- `PROTOCOL.md`: fixed collection, comparisons, split and selection rules.
- `experiment.py`: remote collection, reference checking, generation, grading, feature extraction, fitting and evaluation.
- `remote_run.py`: Modal execution. Stages: prepare, generate, extract, grade, audit_sample, fit, evaluate.
- `prepare.json`: source revisions, exact counts, reference exclusions and record checksum.
- `extract.json`: vector extraction metadata.
- `grade.json`, `fit.json`, `evaluate.json`: aggregate results, written as stages complete.

Cloud storage: `cs467-public-outcomes-20261023`, directory `/runs/cs467-data-quality-20261028-v1`. Raw questions, model responses, vectors, audit samples and fitted predictors stay there. GPU work uses Modal H100s. Local outputs contain code and aggregate metrics.

Run from the project folder with `/opt/miniconda3/bin/modal run --detach exploration/data_quality_20261028/remote_run.py --stage STAGE`. Keep the local client alive through multi-function stages. Generation checkpoints each batch and reuses completed batches on restart.

## Completed result

See `RESULTS.md` for the findings and `SUMMARY.json` for compact metrics. At matched training size, mixed data reduces held-out loss by 17.0% overall and 22.1% on excluded counting/probability compared with word problems alone. At a fixed answer budget, more questions answered once reduces loss by 4.7% compared with half as many questions answered twice. The quality audit is in `AUDIT.md`. All collection and training jobs are complete.

## Broader follow-up evaluation

The frozen predictors were subsequently evaluated on nine fresh panels, including SVAMP, ASDiv, AIME, DeepMath and ARC science. See [the broader evaluation results](../generalization_eval_20261028/RESULTS.md). Mixed training reduces probability loss by 29.9% overall and 34.7% across new-source groups at the same training budget. The full-data final-layer predictor achieves the lowest overall loss on this suite.
