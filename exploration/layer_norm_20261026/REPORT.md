# Layer choice versus vector normalization

Date: 26 October 2026 (America/Los_Angeles). Completed on Modal.

## Answer

The layer-24 advantage survives matched normalization. Removing the final normalization slightly helps layer 36 on unseen subjects, but does not close most of the gap. On familiar-subject test questions the earlier-layer advantage is also clear. On the math subset, neither raw nor normalized comparisons establish a layer-24 probability-loss advantage.

This weakens normalization as the main explanation for the previous result. It supports the narrower interpretation that the selected intermediate representation is more useful to this linear predictor. It does not prove that late layers destroy capability information or that next-token specialization is the causal mechanism.

## Design

The four primary conditions use block-24 and block-36 outputs at the same final prompt position, either raw or divided by their own root mean square magnitude. Both layers use exactly the same normalization formula, epsilon 0.000001, and float32 arithmetic. This formula has no learned per-coordinate gain. The actual final model RMSNorm output is a fifth reference.

All vectors came from the same frozen Qwen3-8B pass (revision b968826d9c46dd6066d109eabc6255188de91218). The newly captured raw layer-24 and actual-final vectors exactly match the preceding experiment. Directly reapplying the model RMSNorm to captured raw layer-36 vectors reproduces the actual-final outputs exactly on the 128-example implementation check.

The same 6,741 training questions, 793 development questions, 3,090 unseen-subject test questions, and 2,439 familiar-subject test questions were used. All feature standardization uses training examples only. A linear logistic predictor is fitted separately for each representation; each primary head has 4,097 parameters. C is chosen on development outcomes from the existing four-value grid. Every vector head chose C=0.0001. A separately saved fixed-C control therefore gives identical results. Evaluation labels were opened only after predictions and comparisons were locked.

## Main results

NLL is negative log likelihood, a probability-prediction loss; lower is better. Loss is averaged equally across subjects. “Raw” means before the extra per-vector normalization; every condition still receives the same training-fitted per-coordinate standardization.

| Representation | Development NLL | Familiar-subject NLL | Unseen-subject NLL | Math NLL |
|---|---:|---:|---:|---:|
| Layer 24, raw | 0.422779 | 0.425325 | 0.456022 | 0.417305 |
| Layer 24, same RMS scaling | 0.423402 | 0.425212 | 0.456409 | 0.418252 |
| Layer 36, raw | 0.451612 | 0.458411 | 0.469265 | 0.415080 |
| Layer 36, same RMS scaling | 0.451017 | 0.457210 | 0.471365 | 0.417389 |
| Layer 36, actual model RMSNorm | 0.451018 | 0.457203 | 0.471352 | 0.417405 |
| Layer 24, log magnitude only | 0.507444 | 0.533818 | 0.530751 | 0.443323 |
| Layer 36, log magnitude only | 0.507122 | 0.526960 | 0.526897 | 0.456223 |
| Layer 24, normalized vector plus log magnitude | 0.423406 | 0.425214 | 0.456410 | 0.418262 |
| Layer 36, normalized vector plus log magnitude | 0.451031 | 0.457199 | 0.471338 | 0.417381 |

On unseen subjects, the previous raw-24 versus actual-final gap was about 0.01533. Comparing both raw vectors leaves a gap of 0.01324; comparing both normalized vectors leaves a gap of 0.01496. Most of the numerical advantage remains under either matched comparison.

## Uncertainty

Negative differences favor the first method. Fixed-subject intervals resample questions within each subject; subject-resampling intervals resample subject means. Fitted models remain fixed. These are descriptive conditional intervals for this follow-up, not independent replication or a guarantee across all models.

| Evaluation | Comparison | Difference | 95% interval, fixed subjects | 95% interval, subject resampling |
|---|---|---:|---|---|
| ood_test | raw24_minus_raw36 | -0.013243 | [-0.021073, -0.005703] | [-0.023271, -0.000785] |
| ood_test | unit24_minus_unit36 | -0.014956 | [-0.022520, -0.007699] | [-0.024963, -0.002956] |
| ood_test | unit36_minus_raw36 | 0.002100 | [0.000854, 0.003298] | [-0.000807, 0.006042] |
| id_test | raw24_minus_raw36 | -0.033086 | [-0.040995, -0.025301] | [-0.040711, -0.025083] |
| id_test | unit24_minus_unit36 | -0.031997 | [-0.039996, -0.024260] | [-0.039705, -0.023745] |
| id_test | unit36_minus_raw36 | -0.001201 | [-0.002278, -0.000034] | [-0.002887, 0.000689] |
| math_test | raw24_minus_raw36 | 0.002224 | [-0.013475, 0.017605] | [-0.016547, 0.028766] |
| math_test | unit24_minus_unit36 | 0.000863 | [-0.013362, 0.014878] | [-0.017444, 0.026290] |
| math_test | unit36_minus_raw36 | 0.002309 | [0.000052, 0.004510] | [0.001339, 0.003696] |

## Does magnitude itself predict success?

Magnitude is computed as sqrt(mean(h squared)+epsilon); the scalar readout uses its logarithm. Scalar-only heads have two parameters and use weak regularization, C=10000. On familiar subjects they have weak ranking signal (AUROC 0.554 at layer 24 and 0.572 at layer 36). On unseen subjects the ranking does not transfer (0.437 and 0.491). A score of 0.5 means chance ranking. This does not support magnitude alone as a robust success predictor.

Appending log magnitude to a normalized vector gives negligible changes for these linear heads. It does not prove magnitude is irrelevant to every readout: reconstructing the raw vector from its normalized direction and magnitude requires multiplication, which a simple additive linear head cannot perform.

The actual final RMSNorm and the common RMS scaling have virtually identical performance. RMSNorm also applies a fixed learned per-coordinate gain. Training-only StandardScaler mathematically cancels any nonzero fixed gain up to sign; an L2-regularized linear head can absorb the sign. The remaining small numerical differences can arise from BF16 rounding and optimizer tolerance. All learned gains are nonzero in this checkpoint.

## Interpretation and next research question

Keep the raw layer-24 readout as the established baseline from the previous study; this experiment provides no reason to replace it. The proposed normalization explanation was worth checking but accounts for little of the observed gap. The remaining possibilities include differences in how easily success-related signals can be read linearly, and how later computation emphasizes the language-generation objective. A predictive comparison alone cannot distinguish those mechanisms.

The similar findings and their limits are recorded in [RELATED_WORK.md](RELATED_WORK.md). Particularly relevant precedents concern intermediate-layer code-correctness prediction, text embeddings, and whole-protein versus residue-level prediction. Their existence means that intermediate-layer probing itself is not a new claim; the project should focus on reliable new-task prediction and the causes of its remaining failures.

## Scope and reproducibility

This is a controlled follow-up on previously studied historical MMLU data, not a fresh benchmark. Math remains 411 multiple-choice questions from three excluded subjects. There is one historical outcome per question; no new solutions were generated and no pass@K validation is claimed.

Raw data, features and fitted models remain on Modal at /runs/cs467-layer-norm-20261026-v1. One H100 performed feature extraction in approximately 92 seconds after model loading; CPU workers fitted heads. No solver weights were changed.

Files: protocol.json, experiment.py, remote_run.py, extract.json, fit.json, lock.json, evaluate.json. Checks covered prompt and ID alignment, exact previous-vector reproduction, exact RMSNorm reconstruction on a subset, optimizer convergence, training-only standardization, and locked prediction hashes.
