# Qwen3 future-confidence pilot

This is an exploratory test of whether training-only post-solution signals improve a question-only success forecast. Original proposal and older experiments are unchanged. Model and dataset revisions, sampling, objectives and selection rules are in `protocol.json`.

The source MMLU-Pro test split supplies questions for a new local **forecasting** dataset. Local forecasting train/validation/test are disjoint. These results must not be described as an official MMLU-Pro benchmark run or evidence that the solver did not see source questions during pretraining.

Local Python environment used here: `../self_success_20261020/.venv/bin/python` (Python3.11; torch2.4 CPU; scikit-learn1.5.2). Modal uses the separately pinned Linux environment in `compute_modal.py`. Model cache is the existing private `cs467-self-success-cache` volume.

```sh
# Independent task scouting (completed chunks cached; do not repeat them).
../self_success_20261020/.venv/bin/python prepare_data.py --stage scout
modal run compute_modal.py --stage prefetch
modal run compute_modal.py --stage scout
../self_success_20261020/.venv/bin/python grade_outputs.py --split scout

# Formal task selection, before collecting any formal outcomes.
../self_success_20261020/.venv/bin/python prepare_mmlu.py
modal run compute_modal.py --stage fit
../self_success_20261020/.venv/bin/python grade_outputs.py --split fit
modal run extract_modal.py --stage fit
../self_success_20261020/.venv/bin/python fit_predictors.py --stage fit

# Exploratory train/validation diagnostics; do not alter locked predictors.
../self_success_20261020/.venv/bin/python fit_diagnostics.py
../self_success_20261020/.venv/bin/python layer_diagnostic.py

# Frozen choices; independent test generations; scores locked before grading.
modal run compute_modal.py --stage test
modal run extract_modal.py --stage test
../self_success_20261020/.venv/bin/python fit_predictors.py --stage predict
../self_success_20261020/.venv/bin/python grade_outputs.py --split test
../self_success_20261020/.venv/bin/python fit_predictors.py --stage evaluate
../self_success_20261020/.venv/bin/python verify_integrity.py
../self_success_20261020/.venv/bin/python make_report.py
../self_success_20261020/.venv/bin/python make_summary.py
```

Student head weights and all sklearn transforms are saved in `predictors.joblib`; they never alter the 8B solver. Question-group out-of-fold teacher predictions are saved separately. Generated text and exact sampled token IDs are cached, allowing feature extraction to be repeated without new reasoning generations.

The first MATH/Omni scout uses eager execution; formal MMLU-Pro uses CUDA graphs for throughput. Scout labels are excluded from formal training and the runtime difference must not be hidden. Report generation/feature compute, offline head fitting and deployment cost separately. Stop ephemeral Modal jobs when finished; no inference endpoint is deployed.

The saved generator now uses CUDA graphs for formal generation. Exact historical scout reproduction from scratch requires setting `enforce_eager=True` in `Solver.setup` and its runtime metadata, then returning both values to `False` for formal runs. Existing committed scout chunks should be reused.

`budget_amendment.json` records the compute-based reduction from the archived original question counts before formal-label inspection. `label_quality_note.json` preserves a manually reviewed equivalent-option ambiguity; all primary reference labels were retained. The layer and training-gap diagnostics are validation-only exploration, not test-selected predictors.
