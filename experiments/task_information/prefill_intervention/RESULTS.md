# Zero-generation prefill intervention: registered regression results

**Decision: stop the fixed-dot suffix as the main measurement.** The same 64 dots placed after the task make the Qwen3.5-9B scout's predictions worse than the equal-length before-task control, on both registered panels. No candidate is selected for prospective confirmation from this run.

## Registered comparison

The 9B scout and original Qwen3-1.7B target read the complete, unchanged official task text. The intervention changes the predictor only: the outcomes are still from the original 1.7B answering policies. We read the frozen final normalized state at matched positions with no decoded tokens, and use the same head family, feature standardization, label pools and source-development selection rule. `post64` is `[task][64 dots]`; `pre64` is `[63 dots][task][1 dot]`. These have the same total length, task and final token, but different task positions and task-to-anchor distances. This measures the prediction effect of the placement, not latent reasoning itself.

| MMLU-only fit, 9B scout | ΔNLL: post64 − pre64 | Paired 95% CI |
|---|---:|---:|
| Three official MMLU-Pro suites | +.01095 | [+.00437, +.01775] |
| IFEval and IFBench | +.21189 | [+.15559, +.27020] |

Positive means worse. Both 9B arms selected the same `C=0.0001`. The prerequisite was improvement of at least .010 on **both** panels; also failed the safeguard against ordinary prefill (+.01810 on MMLU subject shift and +.52620 on IFEval; maximum allowed +.010). The 1.7B suffix comparison is diagnostic only: ΔNLL +.00166 [−.01278, +.01568] on MMLU and +1.71687 [+1.50239, +1.93520] on IF. Unlike the 9B primary comparison, the 1.7B post64 readout chose a larger C than pre64.

## What explains the apparent IFBench win?

On the registered **MMLU-only** fit, the scout suffix substantially lowers score forecasts on both instruction-following sources. It happens to align with the low base rate of IFBench, not the high rate of IFEval.

| Suite (fixed query subset) | Actual strict pass | Scout plain mean p | Scout post64 mean p | Plain → post64 NLL | Plain → post64 AUROC |
|---|---:|---:|---:|---:|---:|
| IFEval (413) | 69.49% | 47.28% | 19.29% | .7182 → 1.2444 | .546 → .547 |
| IFBench (172) | 17.44% | 39.50% | 17.56% | .5797 → .4942 | .538 → .429 |

A more accurate mean can coincide with worse ranking. In particular, a suffix forecast near the IFBench score is not evidence that it identifies which instructions the target follows. The position intervention is not a reliable new difficulty signal under source shift. This does not show that the LM performed no extra computation, nor does it rule out learned readout tokens.

**Separating the reader from the intervention.** The unmodified 9B readout improves IF macro NLL versus the identically refitted cached 1.7B readout by .25818 [−.30937, −.20449 for scout minus cached target], but MMLU changes by +.00244 [−.00319, +.00823]. The IF gain comes from IFBench: IFEval NLL is .7182 versus .6350, and both 9B IF AUROCs are about .54. This is not a cross-behavior replacement. With 128 labels from each IF source, scout plain IF macro NLL is .5591 versus .5543 for matched-data historical full-text TF-IDF. Secondary horizons, fusion and adaptation are all reported, but none overrides the registered decision.

## Scope and reproduction

- [Frozen protocol](protocol.json), [registration](register.json), [fit lock](fit.json), [full metrics and bootstrap contrasts](results.json), [Modal run](https://modal.com/apps/michaelxiao1219/main/ap-kCA4G9y9rhoJt2N9UR9ECT). Six previously viewed query suites (3,157 rows; legacy four-group outcomes reported separately), four unchanged label conditions, 72 locked prediction vectors, 432 cells. This is not a new-source confirmation.
- `python3 report.py --metric nll` (from this directory) verifies source hashes and stage order, no decode, complete reporting, and the decision rule. Use `--metric auroc`, `brier`, `bias_pp`, or `score_mae_pp` for the other metrics. Raw rows, features, and prediction vectors remain in Modal at `/runs/cs467-prefill-intervention-20261119-v1`.
- Extraction completed with **zero generated tokens** on one A100-80GB at a time. The two-forward diagnostic took 1,328.9 s for the scout and 334.6 s for the target; the scout still used the reference causal convolution. These are experimental extraction timings, not end-to-end deployment costs or savings.
