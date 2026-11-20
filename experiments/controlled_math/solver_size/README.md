# Smaller-solver replication

**Protocol classification — November 7:** Archived custom-protocol diagnostic. These runs use benchmark-source questions with custom generative prompts and checkers. Original and post-hoc scores are preserved separately. Formal benchmark comparisons follow the unchanged official evaluation implementation; custom regrading and prompt variants remain diagnostic results.

**November 7 answer-format audit update:** The MMLU scores below use the original strict checker. A separate audit recognizes explicit final-choice formats and recovers many correct 1.7B answers. Old MMLU-math success changes from 50.00% to 74.50%, reducing its bias from 32.53 to 8.03 pp; science changes from 62.25% to 70.00%. This also changes some baseline metric orderings. Read the [latest findings](../instruction_diagnostic/FINDINGS.md) before interpreting these historical results as task-solving failures. Original numerical artifacts and model parameters remain unchanged.

Status: **completed**. See [findings](FINDINGS.md), [full results](RESULTS.md),
[manual review](MANUAL_REVIEW.md), and [completion record](STATUS.md).
The close 8B cross-domain score forecasts do not replicate at 1.7B. Hard-math
prediction retains a gain, while MMLU probabilities are substantially too high.

November 6, 2026. This study tests the existing prediction recipe on Qwen3-1.7B
using the same question identities as the controlled 8B study. It does not transfer
the 8B head or introduce a new predictor architecture. The random-subset baseline
remains deferred. The paused 8,000-question expansion remains paused.

## Research question

Does a solver's question representation still improve outcome and benchmark-score
prediction over its own constant and text-feature baselines when success is less
close to the ceiling? Smaller parameter count alone does not establish the success
range; the experiment measures it. A positive result supports replication across
two solvers in one family. It does not establish a universal predictor or a scaling law.

## Fixed design

| Split | Questions | Answers per question |
|---|---:|---:|
| Training | 2,396 | 2 |
| Familiar development | 200 | 6 |
| Geometry development | 60 | 6 |
| Test: GSM8K / MATH level 5 / MMLU math / MMLU science | 800 (200 each) | 2 |

Total: 3,456 questions and 7,952 outcomes for the new solver. The training pilot
uses 32 questions from each of the three training cohorts. Its 192 outcomes are
reused in the training pool, not collected again.

Question selection is independent of new outcomes. The test questions and families
were already studied for 8B; this is a matched replication, not a new-source test.
Both MMLU groups preserve four subjects with 50 questions each.

The [protocol](protocol.json) fixes non-thinking mode, temperature 0.7, top-p 0.8,
top-k 20 and an 8,192-token output limit. All 3,456 formatted prompts match the
existing 8B prompt strings. Per-question sampling seeds match the original runs.
The [pinned 1.7B config](https://huggingface.co/Qwen/Qwen3-1.7B/blob/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/config.json)
has 28 layers and a 2,048-dimensional hidden state. The
[official model card](https://huggingface.co/Qwen/Qwen3-1.7B) documents non-thinking mode.

## Controls and labels

Both solvers use the same versioned checker, including the independently verified
reference correction and bounded conic/degree comparisons from the preceding audit.
Original source labels and historical trained heads are preserved. The 8B reference
for this study is refit using its cached outcomes and features under this common
label policy, so a label correction is not credited as a solver-size effect.

Each solver has its own outcomes, training-only feature scaler, fitted final-layer
logistic head, training-rate constant, length/count head, and TF-IDF head. No answer
text enters prediction features. We preserve the original C grids and math-only
development selection rule. This replication does not test a new nonlinear method.

Prediction, model, training-label and feature hashes are saved before any 1.7B test
answers are generated. The code fits only on training outcomes and selects only on
development outcomes. Cached 8B test outcomes already exist and that history is disclosed.

## How the result will be judged

Report all four test groups. Compare forecast versus observed mean, NLL, Brier,
AUROC, failure counts and probability quartiles. Compare each head with its solver's
own constant. Raw NLL across solvers is not an equal-difficulty comparison, because
their outcome distributions differ. Question-bootstrap intervals preserve repeated
answers and MMLU subject allocation; they do not cover retraining variation.

If gains hold when success is lower, the recipe has stronger support. If gains
weaken, narrow the claim and use verified development errors to select a focused
refinement. Do not change question membership after observing performance.

## Execution and storage

Only one H100 runs at a time in this pipeline. The project limit remains two GPUs.
All raw questions, generated answers, arrays and fitted heads stay on Modal:
`/runs/cs467-smaller-solver-20261106-v1`, volume `cs467-public-outcomes-20261023`.
Model downloads use the existing `cs467-self-success-cache` volume. Local outputs
contain code, aggregate JSON, audit summaries and figures.

From `/Users/michaelx/school`:

```sh
modal run cs467/project/experiments/controlled_math/solver_size/remote.py --stage prepare
modal run cs467/project/experiments/controlled_math/solver_size/remote.py --stage sanity
modal run cs467/project/experiments/controlled_math/solver_size/remote.py --stage pilot
modal run cs467/project/experiments/controlled_math/solver_size/remote.py --stage pilot_report
modal run cs467/project/experiments/controlled_math/solver_size/remote.py --stage pilot_examples
modal run cs467/project/experiments/controlled_math/solver_size/remote.py --stage pipeline
modal run cs467/project/experiments/controlled_math/solver_size/remote.py --stage status
modal run cs467/project/experiments/controlled_math/solver_size/remote.py --stage error_examples
modal run cs467/project/experiments/controlled_math/solver_size/remote.py --stage posthoc_checks
modal run cs467/project/experiments/controlled_math/solver_size/remote.py --stage reference_diagnostics
```

The pipeline continues from saved question batches after an interruption. It reuses
pilot outcomes. `pilot_examples` and `error_examples` print bounded raw examples for
manual inspection without saving them locally. The main stages export aggregate
JSON for later plots and the report. See `STATUS.md` for actual completion state.

Timing note: the first execution's pre-fit integrity guard repeatedly read the
answer cache while checking question membership. The guard now loads completed IDs
once. This changes I/O overhead only; saved model weights and predictions are
unchanged. Reported fit seconds measure fitting/selection, not the whole pipeline.
The archived remote code snapshot records the implementation actually used.

`posthoc_checks` and `reference_diagnostics` are CPU-only follow-ups. They compare
the already frozen predictions and report separate label sensitivities. They do
not refit heads or overwrite primary results. `analysis_verification.json` records
local report checks after the figures and findings were completed.
