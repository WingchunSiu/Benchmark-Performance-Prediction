# Two-expert gated readout

Completed November 7, 2026, following the user's explicit request to try MoE.
Main result: retain the original linear head. See [findings](FINDINGS.md) and
[complete tables](RESULTS.md).

The answering model is frozen. The new predictor combines two affine corrections
with an input-dependent softmax gate on the exact existing PCA64 prefill features.
It has 260 parameters. A fixed-uniform-gate control has 130 parameters. All four
solver/recipe cells, both regularization values and all three seeds are reported.

## Reproduction

From the project workspace with access to the existing Modal volume:

```sh
modal run cs467/project/experiments/coverage_readouts/moe/remote.py --stage pipeline
python cs467/project/experiments/coverage_readouts/moe/build_report.py
```

The pipeline reuses a completed trial only when its hashes match. Existing
manifests and prediction locks must match the registered code and source artifacts.
Raw data are not copied locally. No new solver generation or feature extraction.

- Modal volume: `cs467-public-outcomes-20261023`
- Output run: `/runs/cs467-moe-head-20261107-v1`
- Official source: `/runs/cs467-official-coverage-20261107-v1`
- Exact projection and prior heads: `/runs/cs467-nonlinear-head-20261107-v1`
- [Completed Modal application](https://modal.com/apps/michaelxiao1219/main/ap-9uwJZ5PvHkrbhHIbFMp1CP)

`prepare.json` records hashes and the 13 synthetic checks. `fits.json` records
development choices and all 48 trial summaries. `evaluation.json` contains only
aggregate metrics and routing summaries. `verification.json` records 126 checks.
`build_report.py` checks aggregate reductions and produces four PNG/PDF figures.
Arrays, labels, transforms, prediction vectors and model weights stay on Modal.
