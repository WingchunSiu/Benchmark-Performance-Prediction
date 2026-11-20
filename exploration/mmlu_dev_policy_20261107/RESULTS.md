# Independent MMLU development and answer-policy results

**Protocol classification — November 7:** Archived custom-protocol diagnostic. These runs use benchmark-source questions with custom generative prompts and checkers. Original and post-hoc scores are preserved separately. Formal benchmark comparisons follow the unchanged official evaluation implementation; custom regrading and prompt variants remain diagnostic results.

The pinned Qwen3-1.7B uses 160 new diagnostic questions, 20 per subject. Both output instructions preserve the same question, four choices and choice order. Each has two sampled answers. All existing heads and math-dev calibration parameters remain frozen. Another 160 questions are reserved without predictions or outcomes.

This is diagnostic development evidence from known benchmark subjects, not a new-source test or a final-method confirmation. A common choice-identity checker accepts boxed letters or matched option content; output-format compliance is reported separately.
**The strict boxed-format checker rejects many correct selected options. Read the format audit first; it changes the interpretation of both this study and the previous 1.7B MMLU results.**

## Post-hoc answer-format audit

**Interpret the boxed-checker results together with this audit.** Many outputs select the correct option as a letter plus content, or give an unboxed explicit answer. Those failures must not be described as reasoning failures. The audit identifies a final choice without using the reference, then compares its identity with the fixed official option. Original primary artifacts remain unchanged.

| Dataset | Group / instruction | Original checker | Format-tolerant choice score | Frozen forecast | Audited bias | Remaining unmapped |
|---|---|---:|---:|---:|---:|---:|
| old_qwen17 | mmlu_math/letter | 50.00% | 74.50% | 82.53% | +8.03 pp | 6/400 |
| old_qwen17 | mmlu_science/letter | 62.25% | 70.00% | 90.51% | +20.51 pp | 4/400 |
| old_qwen8 | mmlu_math/letter | 88.75% | 91.00% | 86.95% | -4.05 pp | 1/400 |
| old_qwen8 | mmlu_science/letter | 90.50% | 92.00% | 89.19% | -2.81 pp | 1/400 |
| new_qwen17 | mmlu_math/content | 31.25% | 75.62% | 93.32% | +17.70 pp | 3/160 |
| new_qwen17 | mmlu_math/letter | 54.37% | 79.38% | 82.92% | +3.55 pp | 2/160 |
| new_qwen17 | mmlu_science/content | 20.62% | 64.38% | 97.48% | +33.11 pp | 2/160 |
| new_qwen17 | mmlu_science/letter | 59.38% | 69.38% | 91.93% | +22.55 pp | 3/160 |

![Grading sensitivity](figures/grading_sensitivity.png)

| New group | Actual choice-score shift | 95% interval | Forecast shift | Bias shift | 95% interval for bias shift |
|---|---:|---|---:|---:|---|
| MMLU math | -3.75 pp | [-10.00, +1.88] | +10.40 pp | +14.15 pp | [+8.07, +20.83] |
| MMLU science | -5.00 pp | [-12.50, +2.50] | +5.56 pp | +10.56 pp | [+2.53, +18.28] |

![Policy shifts after format audit](figures/audited_policy_shifts.png)

The actual-success shift intervals include zero; do not call the two policies equivalent. The paired forecast-error shift intervals remain positive. This supports a mismatch for this tested instruction change, not all possible formatting effects.

The format audit is a post-hoc target/scoring sensitivity. Its first exact-text version is retained in `format_audit_initial.json`; the final version adds explicit final-choice prefixes and common wrappers. Sixteen planted cases and a bounded manual review check wrong choices and conflicting letter/content. An explicit final letter can be accepted even when its accompanying explanation is not correct. This audits chosen-option correctness, not every reasoning step.

### Four-group summary with only MMLU rescored

| Solver | Method | Original score MAE | MMLU-format sensitivity MAE | Sensitivity NLL |
|---|---|---:|---:|---:|
| qwen17 | Representation head | 19.17 pp | 11.10 pp | 0.5959 |
| qwen17 | Representation + math calibration | 19.29 pp | 11.23 pp | 0.6201 |
| qwen17 | Length/counts | 17.17 pp | 9.10 pp | 0.6255 |
| qwen17 | Length/counts + math calibration | 14.32 pp | 6.91 pp | 0.6131 |
| qwen17 | TF-IDF | 21.54 pp | 13.48 pp | 0.6502 |
| qwen17 | TF-IDF + math calibration | 19.50 pp | 11.44 pp | 0.6325 |
| qwen17 | Training-rate constant | 22.53 pp | 14.47 pp | 0.6903 |
| qwen17 | Math-dev-rate constant | 18.54 pp | 10.48 pp | 0.6474 |
| qwen8 | Representation head | 2.88 pp | 3.82 pp | 0.3334 |
| qwen8 | Representation + math calibration | 2.50 pp | 3.33 pp | 0.3346 |
| qwen8 | Length/counts | 6.71 pp | 7.30 pp | 0.3964 |
| qwen8 | Length/counts + math calibration | 7.00 pp | 7.94 pp | 0.3926 |
| qwen8 | TF-IDF | 6.92 pp | 5.98 pp | 0.3882 |
| qwen8 | TF-IDF + math calibration | 6.42 pp | 5.71 pp | 0.3830 |
| qwen8 | Training-rate constant | 8.35 pp | 7.50 pp | 0.4209 |
| qwen8 | Math-dev-rate constant | 7.80 pp | 8.74 pp | 0.4054 |

These point summaries change only MMLU scoring and keep every other label and prediction fixed. They are not a full re-audit of open-response mathematics, and their target differs from strict output compliance. No predictor is refitted or selected using them.


## Representation-head forecasts

| Group | Output instruction | Original forecast | Math-calibrated forecast | Observed | Original bias | 95% question interval for bias |
|---|---|---:|---:|---:|---:|---|
| MMLU math | Option letter | 82.92% | 83.64% | 54.37% | +28.55 pp | [+18.92, +38.39] pp |
| MMLU math | Option content | 93.32% | 94.79% | 31.25% | +62.07 pp | [+52.92, +70.70] pp |
| MMLU science | Option letter | 91.93% | 93.51% | 59.38% | +32.55 pp | [+23.92, +41.13] pp |
| MMLU science | Option content | 97.48% | 98.41% | 20.62% | +76.86 pp | [+68.82, +84.35] pp |

![Frozen forecasts across answer policies](figures/forecast_by_policy.png)

## Paired answer-policy effects

| Group | Predictor | Forecast shift | 95% interval | Observed success shift | 95% interval | Bias shift | 95% interval |
|---|---|---:|---|---:|---|---:|---|
| MMLU math | Representation head | +10.40 pp | [+8.70, +12.13] | -23.12 pp | [-34.38, -11.25] | +33.53 pp | [+21.27, +45.52] |
| MMLU math | Representation + math calibration | +11.15 pp | [+9.05, +13.29] | -23.12 pp | [-34.38, -11.25] | +34.27 pp | [+21.97, +46.38] |
| MMLU math | Length/counts | -1.38 pp | [-1.41, -1.35] | -23.12 pp | [-34.38, -11.25] | +21.74 pp | [+9.87, +33.02] |
| MMLU math | TF-IDF | +0.00 pp | [+0.00, +0.00] | -23.12 pp | [-34.38, -11.25] | +23.12 pp | [+11.25, +34.38] |
| MMLU science | Representation head | +5.56 pp | [+4.56, +6.64] | -38.75 pp | [-49.38, -28.12] | +44.31 pp | [+34.16, +55.03] |
| MMLU science | Representation + math calibration | +4.90 pp | [+3.80, +6.13] | -38.75 pp | [-49.38, -28.12] | +43.65 pp | [+33.48, +54.32] |
| MMLU science | Length/counts | -1.45 pp | [-1.49, -1.41] | -38.75 pp | [-49.38, -28.12] | +37.30 pp | [+26.72, +47.93] |
| MMLU science | TF-IDF | +0.00 pp | [+0.00, +0.00] | -38.75 pp | [-49.38, -28.12] | +38.75 pp | [+28.12, +49.38] |

All shifts are option-content instruction minus option-letter instruction. Intervals resample whole questions within subjects, keeping both policies and repeated answers together. They condition on the frozen heads/calibrators and are pointwise.

![Paired probability and success shifts](figures/paired_policy_shifts.png)

## All frozen methods

| Group | Instruction | Method | Forecast | Observed | Bias | NLL | Brier | AUROC |
|---|---|---|---:|---:|---:|---:|---:|---:|
| MMLU math | Option letter | Representation head | 82.92% | 54.37% | +28.55 pp | 1.0653 | 0.3321 | 0.576 |
| MMLU math | Option letter | Representation + math calibration | 83.64% | 54.37% | +29.27 pp | 1.1576 | 0.3401 | 0.576 |
| MMLU math | Option letter | Length/counts | 78.25% | 54.37% | +23.88 pp | 0.8351 | 0.3050 | 0.547 |
| MMLU math | Option letter | Length/counts + math calibration | 75.40% | 54.37% | +21.02 pp | 0.8006 | 0.2929 | 0.547 |
| MMLU math | Option letter | TF-IDF | 82.36% | 54.37% | +27.98 pp | 0.8904 | 0.3190 | 0.602 |
| MMLU math | Option letter | TF-IDF + math calibration | 80.91% | 54.37% | +26.54 pp | 0.8723 | 0.3091 | 0.602 |
| MMLU math | Option letter | Training-rate constant | 82.10% | 54.37% | +27.72 pp | 0.8921 | 0.3249 | 0.500 |
| MMLU math | Option letter | Math-dev-rate constant | 75.96% | 54.37% | +21.59 pp | 0.7999 | 0.2947 | 0.500 |
| MMLU math | Option content | Representation head | 93.32% | 31.25% | +62.07 pp | 2.1238 | 0.5937 | 0.649 |
| MMLU math | Option content | Representation + math calibration | 94.79% | 31.25% | +63.54 pp | 2.3954 | 0.6129 | 0.649 |
| MMLU math | Option content | Length/counts | 76.87% | 31.25% | +45.62 pp | 1.0919 | 0.4210 | 0.581 |
| MMLU math | Option content | Length/counts + math calibration | 73.74% | 31.25% | +42.49 pp | 1.0185 | 0.3936 | 0.581 |
| MMLU math | Option content | TF-IDF | 82.36% | 31.25% | +51.11 pp | 1.2688 | 0.4735 | 0.582 |
| MMLU math | Option content | TF-IDF + math calibration | 80.91% | 31.25% | +49.66 pp | 1.2418 | 0.4596 | 0.582 |
| MMLU math | Option content | Training-rate constant | 82.10% | 31.25% | +50.85 pp | 1.2442 | 0.4734 | 0.500 |
| MMLU math | Option content | Math-dev-rate constant | 75.96% | 31.25% | +44.71 pp | 1.0660 | 0.4148 | 0.500 |
| MMLU science | Option letter | Representation head | 91.93% | 59.38% | +32.55 pp | 1.1763 | 0.3468 | 0.579 |
| MMLU science | Option letter | Representation + math calibration | 93.51% | 59.38% | +34.14 pp | 1.3304 | 0.3584 | 0.579 |
| MMLU science | Option letter | Length/counts | 74.86% | 59.38% | +15.49 pp | 0.7716 | 0.2800 | 0.436 |
| MMLU science | Option letter | Length/counts + math calibration | 71.36% | 59.38% | +11.98 pp | 0.7523 | 0.2740 | 0.436 |
| MMLU science | Option letter | TF-IDF | 82.19% | 59.38% | +22.81 pp | 0.8347 | 0.2972 | 0.450 |
| MMLU science | Option letter | TF-IDF + math calibration | 80.81% | 59.38% | +21.44 pp | 0.8263 | 0.2940 | 0.450 |
| MMLU science | Option letter | Training-rate constant | 82.10% | 59.38% | +22.72 pp | 0.8159 | 0.2928 | 0.500 |
| MMLU science | Option letter | Math-dev-rate constant | 75.96% | 59.38% | +16.59 pp | 0.7424 | 0.2687 | 0.500 |
| MMLU science | Option content | Representation head | 97.48% | 20.62% | +76.86 pp | 3.3192 | 0.7541 | 0.461 |
| MMLU science | Option content | Representation + math calibration | 98.41% | 20.62% | +77.78 pp | 3.6853 | 0.7666 | 0.461 |
| MMLU science | Option content | Length/counts | 73.41% | 20.62% | +52.78 pp | 1.1783 | 0.4630 | 0.299 |
| MMLU science | Option content | Length/counts + math calibration | 69.62% | 20.62% | +48.99 pp | 1.0901 | 0.4292 | 0.299 |
| MMLU science | Option content | TF-IDF | 82.19% | 20.62% | +61.56 pp | 1.4322 | 0.5460 | 0.446 |
| MMLU science | Option content | TF-IDF + math calibration | 80.81% | 20.62% | +60.19 pp | 1.3939 | 0.5320 | 0.446 |
| MMLU science | Option content | Training-rate constant | 82.10% | 20.62% | +61.47 pp | 1.4060 | 0.5416 | 0.500 |
| MMLU science | Option content | Math-dev-rate constant | 75.96% | 20.62% | +55.34 pp | 1.1882 | 0.4699 | 0.500 |

Forecast means use raw probabilities. NLL and Brier use the preceding study's [0.005,0.995] probability bounds. Observed success is the mean over answers, not whether any answer succeeds.

## Grading and output checks

| Group | Instruction | Answers | Unmapped | Truncated | Format compliant | Common minus legacy correct answers | Bias if every unmapped answer is correct |
|---|---|---:|---:|---:|---:|---|---:|
| MMLU math | Option letter | 160 | 49 | 0 | 111 | 0 | -2.08 pp |
| MMLU math | Option content | 160 | 94 | 0 | 12 | not applicable | +3.32 pp |
| MMLU science | Option letter | 160 | 23 | 1 | 137 | 0 | +18.18 pp |
| MMLU science | Option content | 160 | 100 | 1 | 0 | not applicable | +14.36 pp |

The all-unmapped-correct bound concerns only recorded mapping failures, not all possible reference errors. Letter-arm legacy results remain separately reported in the aggregate JSON. No official reference is corrected during this study.

## Execution

Generated 640 answers and 262,016 tokens on NVIDIA A100-SXM4-80GB. Warm generation took 435.0 seconds (602.4 tokens/second), excluding model loading and other pipeline stages.

Use 64 active sequences, an 8,192-token batching budget and 256 outer-batch prompts. The user requested A100 instead of L4 before any L4 inference launched. This is not a hardware-speed comparison.

See [README.md](README.md) for the fixed design, [FINDINGS.md](FINDINGS.md) for interpretation, and [MANUAL_REVIEW.md](MANUAL_REVIEW.md) for the bounded manual audit. Raw questions, reserve identities, arrays, model files and generated responses remain on Modal.
