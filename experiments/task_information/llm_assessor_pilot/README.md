# Strong prompted assessor pilot

GPT-6.1 Sol, high reasoning effort, predicts the original Qwen3-1.7B official
MMLU-Pro outcomes. Compare direct forecasting with training-history context on
80 deterministically selected questions, ten per subject, from the previously
inspected 660-question suite. This is a retrospective diagnostic pilot.

**Completed:** [findings](FINDINGS.md) and [full results](RESULTS.md).
The strong assessor has higher within-subject ranking point estimates but
substantially overestimates success. Training history improves its probability
forecasts; the original head still has the lowest NLL and score error.
All 160 requests succeeded, with an estimated total API cost of $1.844.

The [fixed design](DESIGN.md) and [protocol](protocol.json) specify the information,
selection, inference budget, fallbacks and evaluation. API access was verified
with a synthetic schema-only request before any benchmark request. The official
[model documentation](https://developers.openai.com/api/docs/models/gpt-6.1-sol)
supports the selected reasoning setting and lists standard input/output rates
of $2/$10 per million tokens, used for conservative uncached estimates.

No GPU or solver rollout is needed. Raw artifacts stay on Modal volume
`cs467-public-outcomes-20261023`, run `/runs/cs467-strong-assessor-20261114-v1`.
The API credential is supplied as an ephemeral Modal secret, never saved in
the source or exported artifacts. Local files contain only code and aggregates.

Run:

```sh
modal run experiments/task_information/llm_assessor_pilot/remote.py
python3 experiments/task_information/llm_assessor_pilot/build_report.py
```

Stages are prepare, infer and evaluate. Fixed inputs and completed responses are
saved for resumability. Registered source files must not change after preparation.
The report builder is outside the registration and exports PNG/PDF/SVG figures.

The two planned figures show paired prediction-loss/score-error comparisons and
each subject's forecast versus its unchanged official score. Small subject
sample counts and retrospective selection status remain explicit.

An initial Modal startup failed because the credential Secret dependency was
declared differently locally and remotely. It was repaired before any benchmark
API request. `runtime_repair.json` records the source hashes and the unchanged
prepared inputs; the original manifest/source are archived on the volume.
The successful resume uses the identical selected questions and request payloads.
