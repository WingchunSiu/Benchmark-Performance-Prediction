# Can a cheap student replace repeated success-rate estimation?

2026-10-20. Controlled phase-2 pilot with actual student training and fresh solver generations. All test choices were locked before new test outcomes existed.

**Measured result:** the validation-selected neural screening policy achieved **1.74×** the uniform policy's mixed-group throughput; the cheap policy achieved **1.23×**. LoRA is worse than the matched frozen MLP in this run. These are results for one fixed solver/workload, not evidence of self-awareness or a completed RL improvement.

## What is being approximated, and why it could help

The original solver performs full step-by-step reasoning. The student sees only the problem and predicts that solver's sampled-answer success probability. A four-answer group is useful for the screening proxy if it contains both correct and incorrect answers. Under independent fixed-policy samples, its probability is `m(p)=1-p^4-(1-p)^4`. This is the binary-reward group-relative-advantage setting used by [DAPO](https://dapo-sia.github.io/); it is not a general definition of all useful training data.

The operational idea is to screen a pool cheaply, then spend full reasoning on promising groups. A successful result reduces the compute required to collect qualifying groups; it does not produce math answers without solving them, and it does not by itself establish better final RL accuracy. This is outcome supervision, not Glimmer's token-logit co-distillation.

## Controlled setup

Teacher: Qwen2.5-Math-1.5B-Instruct, revision `aafeb0fc6f22cbf0eaeed126eff8be45b0360a35`. Every new label uses the same vLLM0.8.5/torch2.6 bf16 runtime, source prompt, temperature0.7/top-p1/top-k−1, 3000-output-token cap, native context4096 and per-question seeds. Input length is bounded to512. Full versions/hashes are in the protocol and generation metadata.

Questions preserve source train/validation/test boundaries; normalized duplicates are forbidden. The new 400-question test excludes all 800 previously inspected pilot questions. Reference answers stay in a separate local Math-Verify0.8/exact-arithmetic grader; they are never predictor input or teacher context. Percent/unit normalization follows the documented first-pilot grading policy. Truncated or missing-box answers count as failures, not dropped examples.

| Split | Questions | New answers | Answer success | Mixed four-answer groups | Length-limited answers |
|---|---:|---:|---:|---:|---:|
| train | 1000 | 4000 | 81.27% | 16.10% | 4 |
| validation | 200 | 1600 | 83.56% | 15.25% | 0 |
| test | 400 | 3200 | 77.25% | 23.62% | 6 |

The student target is a Monte Carlo success estimate: four training answers per question. Validation/test use eight, allowing two disjoint four-answer groups. Finite sampling remains noisy; rollout Brier evaluates individual outcomes without pretending these rates are exact ground truth.

## Models and selection

Frozen mathematical features use layer21 at the final prompt token. A first21-layer backbone with its final norm removed exactly matched the full model's intermediate state in the truncation check (max absolute difference0). Generic features use Qwen2.5-1.5B-Instruct layer28. PCA128/scalers/vocabularies fit training data only. The matched nonlinear head is LayerNorm→128-unit GELU/dropout→scalar logit.

LoRA actually trained **7,124,225 parameters** across adapters plus that head; base weights stayed frozen. Rank8/alpha16 adapters cover attention/MLP projections. The head starts from the trained frozen MLP. Two predefined learning rates each ran3 epochs; validation chose `lora_lr0.0001`. Nonzero learned adapter norms and losses are saved in `student/training_metadata.json`. The original solver remains unchanged. LoRA runtime here is unmerged; merging may reduce its deployment overhead.

A pre-test amendment added direct mixed-group classifiers on the same math/TF-IDF features. They test a useful mathematical distinction: plugging an approximate mean success rate into a nonlinear group-probability formula need not be optimal. Their targets/metrics are kept separate from success prediction. A train-only length regressor and a cost-only baseline check whether gains merely come from shorter generations. Ranking reserves10% uniform exploration.

Validation selected cheap policy `direct_mixed_tfidf/direct` and neural policy `frozen_mlp/cost_aware`. The full prediction table and its SHA256 were locked before test generation. No test-based policy replacement was made.

## Success approximation results

| Model | Validation Brier | Test Brier ↓ | Test success AUROC |
|---|---:|---:|---:|
| Train prior | 0.1379 | 0.1774 | 0.500 |
| Surface counts | 0.1177 | 0.1644 | 0.705 |
| TF-IDF | 0.1226 | 0.1601 | 0.721 |
| TF-IDF + metadata | 0.1111 | 0.1473 | 0.810 |
| Frozen math + linear | 0.0956 | 0.1357 | 0.826 |
| Frozen generic + linear | 0.1070 | 0.1468 | 0.790 |
| Frozen math + MLP | 0.0884 | 0.1303 | 0.832 |
| LoRA + MLP | 0.0889 | 0.1336 | 0.832 |

![Prediction accuracy](figures/prediction_brier.png)

Paired question-bootstrap differences (2000 replicates); negative favors LoRA. These intervals hold the fitted models fixed and do not account for training-seed variation.

| Comparison | Brier difference | Exploratory 95% CI |
|---|---:|---:|
| lora_selected_minus_frozen_mlp | +0.0034 | [+0.0014, +0.0053] |
| lora_selected_minus_math_linear | -0.0020 | [-0.0060, +0.0019] |
| lora_selected_minus_generic_linear | -0.0131 | [-0.0224, -0.0036] |
| lora_selected_minus_tfidf_human | -0.0137 | [-0.0246, -0.0023] |

![Adaptation curve](figures/adaptation_curve.png)

The frozen MLP and LoRA prediction rankings have Spearman correlation **0.9987** on test. Their mean predictions are 82.77% and 84.71%, versus actual success 77.25%. This is consistent with LoRA mostly increasing confidence without improving ordering at this label budget; it does not identify a causal internal mechanism. Calibration bins and validation error examples are saved in `calibration_diagnostics.json`.

## Application test1: held-out token-budget replay

All policies use the same two saved four-answer groups per test question. They order questions without seeing outcomes. The replay charges actual output-token lengths and measured predictor overhead converted using training/validation generation throughput. The single boundary group is linearly interpolated for budget curves. This is an additive token proxy; it is not measured end-to-end GPU runtime and omits direct per-prompt prefill accounting. The live test below addresses that limitation.

| Locked policy | Validation useful groups at half budget | Test useful groups at half budget |
|---|---:|---:|
| constant/uniform | 18.50 | 49.50 |
| direct_mixed_tfidf/direct | 19.50 | 52.00 |
| frozen_mlp/cost_aware | 23.00 | 62.01 |

![Replay](figures/replay_utility.png)

Paired question-resampling intervals and all unselected diagnostic policies are in `test_results.json`. Subject retention and mixed-group counts at half budget are in `coverage.csv`; selection intentionally changes the sampled distribution, and no claim of preserved long-tail learning is made.

Pre-grading G=8 sensitivity check: mixed-group prevalence is 33.50%. At half budget, uniform collects 71.0 groups, locked cheap ranking 77.0, and locked neural mode 85.0. No policies were reselected; success predictors use m8(p), and direct G4 predictors keep their ranking score without a calibrated G8 probability claim. This is a secondary robustness check, not a G16/full-RL experiment.

## Application test2: fresh generation and warm runtime

Three independent sampler seeds per locked policy; candidate pool400, batch16 questions×4 answers, stop after a completed batch reaches24 mixed groups or160 questions. Every generated answer is charged; every mixed group in the final batch counts. Because some runs may hit the cap, compare groups/second rather than treating capped runs as completed time-to-target measurements.

| Policy | Questions generated, all runs | Mixed groups | Charged warm seconds | Mixed groups/second | Target reached |
|---|---:|---:|---:|---:|---:|
| uniform | 336 | 79 | 447.31 | 0.177 | 3/3 |
| cheap | 208 | 74 | 341.19 | 0.217 | 3/3 |
| neural | 176 | 75 | 243.77 | 0.308 | 3/3 |

![Live collection throughput](figures/live_throughput.png)

Dots show individual sampler repetitions. The hatched length-only bar, when present, is the explicitly post-hoc control described below; it did not replace the locked policies.

Generation and local grading are executed live. Predictor scores are precomputed and their full-pool runtime is charged using a separate same-H100 measurement plus local text-feature time. Thus this is a measured-component warm-service benchmark, not a deployed end-to-end serving stack. Model loading, remote RPC and artifact persistence are excluded from warm charged time; RPC including cold start is recorded separately. Three repetitions show sampler variability but are too few for a strong standalone runtime significance claim.

One Modal client connection timed out during collection. The failed app was verified stopped with zero tasks. Completed policy results and cached batches were recovered under their original keys and seeds, with no method changes or repeated committed generation. See `infrastructure_incident.json`; raw timing components remain attached to the batches that produced them.

## Upfront cost and amortization

New training/validation label generation took **556.4s** of recorded H100 generation time. The complete student experiment took **362.0s**, including feature extraction, candidate training/validation and predictor benchmarking; held-out test-label generation took another 338.9s for research evaluation. These are recorded work components, not Modal billing totals; startup/cache/idle intervals can add cost.

Uniform collection cost 5.662s per mixed group; the selected neural policy cost 3.250s. The estimated saving is +2.412s/group in this warm benchmark. Conservative pilot-wide break-even counts are recorded in `amortization.json`: about **150** mixed groups for student work alone, or **381** including fresh fit-label acquisition. A null break-even means there was no measured saving. Do not call labels free unless they genuinely reuse already-required rollouts under the same policy.

The winning model does not require the rejected LoRA runs. Subtracting their timed candidate work leaves an upper bound of **36.7s** for the remaining student job, which still includes both feature-model extraction, head hyperparameter search and other benchmarking. With genuinely reused outcome labels, that bound amortizes after about **15** mixed groups for the selected frozen MLP. This is an upper-bound accounting diagnostic, not an independently timed minimal training recipe. Per-job savings do not mean the research run itself saved total compute; fresh labels and model exploration were paid upfront.

## What the experiment can and cannot establish

The useful claim to assess is an accuracy–compute tradeoff for a fixed stochastic solver, not privileged self-knowledge. The LoRA comparison tests whether updating the student representation helps at this label budget. The operational comparison tests whether even an imperfect approximation can save rollout collection work beyond lexical and cost-only alternatives. Neither requires predicting every individual random answer.

Limitations: one relatively small/older solver family and one MATH workload; only 1000 training questions and one LoRA seed; few samples per question; automated grading is fallible; hand-provided metadata is a diagnostic baseline; live timing is warm and component-based; no actual policy-gradient training has been run. An RL solver changes during training, so a screening model trained on an earlier policy must be refreshed and checked for drift. These results do not establish a novel method or preserved subject/long-tail learning.

## Reproduction and artifacts

See `README.md` for exact command order. Protocol, pre-test amendment, manifest, prediction lock and all raw/graded generations are saved. Selected adapter/head weights are in `student/selected_adapter/`; all candidate weights remain in the private Modal cache. Main machine-readable results: `fit_results.json`, `test_results.json`, `live_benchmark_results.json`, `amortization.json`, `integrity_checks.json`. This folder is separate from the first pilot and the original proposal was not edited.

## Post-hoc runtime control: length prediction without success prediction

A cost-only screen was added after observing long-tail batch latency. It uses the already fitted length regressor, no new fitting and no success signal. Across three sampler seeds it collected 72 mixed groups from 480 questions in 484.81 charged seconds: **0.149 groups/s**, or **0.84× uniform**. It reached the 24-group target in 2/3 runs; capped runs remain in the throughput totals. It is a diagnostic, not a replacement for the original locked cheap policy. Compare against the primary neural throughput 0.308 groups/s. This control challenges attributing all savings to predicting success, rather than merely choosing shorter work.

## Post-hoc adapter/head ablation

Toggle adapters independently of the frozen/updated MLP head, with no retraining or policy selection. Reproducing the original frozen and LoRA predictions also checks saved-checkpoint integrity. These combinations were not used to pick a new test winner.

| Backbone | Head | Test Brier | Mean predicted success |
|---|---|---:|---:|
| Base | Frozen | 0.1303 | 82.77% |
| Base | Updated | 0.1322 | 83.99% |
| LoRA | Frozen | 0.1314 | 83.55% |
| LoRA | Updated | 0.1336 | 84.71% |

Maximum absolute reproduction errors: frozen `3e-07`, LoRA `0`. Full validation/test diagnostics are in `ablation_results.json`.

Both the updated head on the original backbone and the adapters with the original head increase mean confidence and worsen test Brier in this diagnostic. Their joint change further increases confidence while preserving almost the same question ordering. This supports stopping further LoRA tuning under the present label budget; it does not establish that adaptation cannot help with other supervision, data scales or solvers.
