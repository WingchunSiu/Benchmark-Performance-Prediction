# Fixed training-sample scaling study

User requested larger training sets and a quantitative sample-size assessment.
The [capacity audit](SIZING.md) and [fixed experiment](DESIGN.md) are complete
at 600,1200,2100 labels, balanced across math/chemistry/engineering.
The 600-label model is the exact previous stored reference, not a new selection.

Pooled macro NLL improves from 0.5959 to 0.5739 to 0.5713. Mean-score MAE point
estimates move from 2.77 to 2.67 to 2.25 pp, with mixed solver-level changes.
At the same 2,100-label budget, domain experts have NLL 0.5813 and score MAE
2.80 pp. See [findings](FINDINGS.md) and [complete tables](RESULTS.md).

The gate, all feature transforms and dev/test identities stay fixed. All success
heads and simple controls receive the same label budget at each size. Regularization
reference grids are normalized by sample count to preserve average-loss penalties.
New data are 1,100 training identities and 2,200 official outcomes, with no new
test rollouts. Raw records, features, answers, predictions and weights stay on Modal.

```sh
modal run cs467/project/experiments/coverage_readouts/training_scale/sizing_remote.py
python cs467/project/experiments/coverage_readouts/training_scale/build_sizing_report.py
modal run cs467/project/experiments/coverage_readouts/training_scale/remote.py --stage pipeline
python cs467/project/experiments/coverage_readouts/training_scale/build_report.py
```

- Sizing output: `/runs/cs467-sample-scale-sizing-20261107-v1`
- Learning curve: `/runs/cs467-sample-scale-20261107-v1`
- Original official data: `/runs/cs467-official-coverage-20261107-v1`
- Prior domain readouts and current test: `/runs/cs467-domain-experts-20261107-v1`
- Volume: `cs467-public-outcomes-20261023`
- Cache: `cs467-self-success-cache`
- [Learning-curve application](https://modal.com/apps/michaelxiao1219/main/ap-kfGRZ0WQxxxdpTC7mxHGvP)
- [Completed CPU sizing audit](https://modal.com/apps/michaelxiao1219/main/ap-5qioAXpj9ZOgToMT1KTmeE)

At most two A100-80GB collectors run concurrently. Head fitting is CPU-only.
Every declared size is reported. The already studied test suite is a regression
evaluation; all official question/prompt/grading artifacts are preserved.

139 primary verification checks, 112 anchor-vector/metric checks, 8 synthetic
capacity/mixture checks and 61 aggregate checks pass. Seven PNG/PDF figure pairs
include the two sizing references and five learning-curve figures. The registered
experiment code and all parent source artifacts remain unchanged.
