# Qwen3-1.7B representation iteration

One bounded comparison of decoder blocks 14,21,28 with the same last-token
prefill position, frozen final RMSNorm, 2048-dimensional input and logistic head.
The user requested hypothesis-driven iteration on 1.7B on November 11, 2026.

Read [the prospective design](DESIGN.md), [protocol](protocol.json), and, after
completion, [results](RESULTS.md) and [findings](FINDINGS.md).

All 2100 training labels, 180 development questions, 600 covered-domain test
questions and 512 cached biology/physics questions come from the completed
sample-size study. These identities and their official scores remain fixed.
Only prefill vectors are extracted again; no answer is generated or regraded.
The same 1000 original unlabeled training identities fit each layer's transform.
Five regularization values are selected on dev, followed by one dev-selected
layer. Report all three layers and the cached final-layer reference.

The experiment uses one A100-80GB for extraction and CPU head fits. Raw records,
vectors and weights live only in Modal volume `cs467-public-outcomes-20261023`,
under `/runs/cs467-layer-readout-20261111-v1`. Parent runs are read-only.

Run from the project root:

```bash
/Library/Frameworks/Python.framework/Versions/3.11/bin/modal run experiments/coverage_readouts/layer_readout/remote.py --stage pipeline
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 experiments/coverage_readouts/layer_readout/build_report.py
```

The remote entrypoint exports aggregate JSON only. Registered code is locked
before feature extraction; report generation is separate. There is no automatic
follow-up sweep or safety/RL experiment.
