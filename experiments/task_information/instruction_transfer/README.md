# Frozen predictor transfer to instruction following

Completed: 2026-11-18. The existing 2,100-label Qwen3-1.7B pooled linear head is frozen. It was trained on official MMLU-Pro math, chemistry and engineering outcomes. This experiment evaluates all 541 IFEval and 300 IFBench single-turn questions.

## Results

| Benchmark / label | Official score | Head forecast | Absolute error (pp) | Head NLL | Source-rate NLL | Constant-0.5 NLL | AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| ifeval / strict | 69.69% | 83.74% | 14.05 | 0.6994 | 0.7415 | 0.6931 | 0.516 |
| ifeval / loose | 73.38% | 83.74% | 10.35 | 0.6304 | 0.7495 | 0.6931 | 0.531 |
| ifbench / strict | 18.00% | 80.75% | 62.75 | 1.4752 | 0.6298 | 0.6931 | 0.523 |
| ifbench / loose | 22.33% | 80.75% | 58.42 | 1.4023 | 0.6392 | 0.6931 | 0.533 |

The same probability forecast is compared with two different official labels. Strict prompt-level pass is the registered primary target. IFBench reports loose prompt accuracy in its paper; both official modes and instruction-level scores are preserved in [evaluate.json](evaluate.json).

The frozen source head overestimates both benchmarks. Strict AUROC is 0.516 on IFEval and 0.523 on IFBench, close to random ranking. IFEval strict mean-score error improves over the source-rate constant, while its NLL is slightly worse than the fixed 0.5 forecast. IFBench score error and NLL are substantially worse than both fixed constants. The previously trained MMLU-Pro head has weak direct transfer to these instruction-following outcomes.

## Uncertainty

NLL differences below use 2,000 paired question bootstrap samples, conditional on the frozen head, target solver and declared generation policy. The full-benchmark scores above are the actual observed scores; the intervals describe variation under question resampling, not uncertainty about which score was observed.

- ifeval strict: head minus source-constant NLL -0.0421, 95% interval [-0.1195, +0.0365].
- ifeval loose: head minus source-constant NLL -0.1191, 95% interval [-0.1950, -0.0430].
- ifbench strict: head minus source-constant NLL +0.8454, 95% interval [+0.7533, +0.9369].
- ifbench loose: head minus source-constant NLL +0.7631, 95% interval [+0.6707, +0.8609].

## Protocol and reproduction

The original author prompts and strict/loose verifiers are used without edits. The pinned Qwen chat template renders one original user message with no system message and thinking disabled. Greedy generation uses at most 4,096 new tokens and an 8,192-token context. The IFBench author README specifies temperature zero; its current generation configuration defaults to 4,096 tokens. The IFEval author release has no universal token limit; this run declares and fixes the same model-specific limit. Source MMLU-Pro used raw five-shot prompts and a different token budget: this experiment tests their joint transfer with the change of behavior, rather than isolating each shift.

Before target scoring, the wrapper was corrected to preserve the author strict-then-loose call order on the same input objects. This lets the unchanged strict verifier remove null keyword arguments before the unchanged loose verifier consumes them. The original registered source and the exact one-line orchestration correction are recorded on the remote volume; the prompts, frozen predictions, head and generated responses were preserved.

Prediction was locked before any target answer was generated. Eight independent source-vector controls have minimum cosine 0.999891 and maximum logit difference 0.031562. All 34 verification checks pass.

| Benchmark | Generated tokens | Responses reaching token limit |
|---|---:|---:|
| ifeval | 238369 | 22 / 541 |
| ifbench | 190295 | 21 / 300 |

Generation elapsed time: 419.5 seconds on one A100-80GB. No head training or target calibration.

```sh
modal run --detach experiments/task_information/instruction_transfer/remote.py
python3 experiments/task_information/instruction_transfer/build_report.py
```

Raw records, original source, features, logits, weights and responses stay on Modal volume `cs467-public-outcomes-20261023`, run `/runs/cs467-instruction-transfer-20261118-v1`. Local files hold only code, pinned configuration, aggregate metrics and figures. See [protocol.json](protocol.json).

## Figures

![Score forecasts and paired loss comparison](figures/transfer_overview.png)

![Probability calibration](figures/transfer_calibration.png)
