# Matched source-dev NLL selection: logistic and domain MoE

Qwen3-1.7B, November 30, 2026. The core objective is source-outcome-based, inference-efficient capability estimation on related task sets. This CPU-only control reuses frozen aligned features and previously trained candidate weights. No source/query labels, weights, solver prompts or official scores are changed.

**Evidence scope:** both target sets have already been inspected. This is a query-informed mechanism control, not a new independent confirmation. All choices use source dev only, with equal-subject NLL for every method. The downstream metric remains score MAE.

## Main comparison

| Target batch | Source labels | Logistic, score choice | Logistic, NLL choice | MoE, score choice | MoE, NLL choice |
|---|---:|---:|---:|---:|---:|
| old637 | 128 | 13.543 | 7.592 | 12.833 | 7.049 |
| old637 | 2183 | 7.494 | 4.170 | 5.808 | 5.772 |
| fresh396 | 128 | 9.236 | 5.418 | 11.187 | 7.504 |
| fresh396 | 2183 | 5.848 | 1.022 | 6.168 | 2.977 |

All values are percentage points. Each primary is the equal-weight average of GPQA and its batch-specific MMLU-near whole-subset score errors. The old near set has physics/biology/computer science; the later near set is44 physics questions. These units are reported separately, and errors are averaged over fits rather than averaging their predictions.

## Saved predictions and interpretation

Moderate confidence that matched macro-NLL selection lowers full-budget MoE primary MAE from6.17 on the396-item regression set. A reduction of roughly1-3pp is a working forecast, not a fitted confidence interval; exact size is uncertain. Do not expect stable superiority to the1.02pp logistic-NLL result.

Expect NLL selection to reduce the128-label MoE GPQA overestimate and primary error, without assuming the precision of the2183-label setting.

With identical NLL-selected experts, learned subject routing is unlikely to improve all target suites relative to equal weights; anticipate a domain tradeoff.

**Observed versus predicted:** on fresh396, full-budget MoE primary MAE falls from6.168 to2.977 pp (−3.191; conditional95% interval[−4.382,+1.271]). The direction matches the prediction and the point reduction is slightly larger than the rough1–3pp working range. All three fresh subsets improve versus MoE-score: GPQA8.462→5.703, physics3.873→0.252, broad2.601→0.611. The remaining gap to logistic-NLL is1.955 pp on the primary; MoE is more accurate on physics and broad, while GPQA accounts for its aggregate disadvantage.

On old637, full-budget primary MAE is5.808→5.772, essentially unchanged. GPQA improves8.259→4.964, but near MMLU worsens3.357→6.580 and broad worsens 9.568→13.180. The negligible old-batch improvement gives little evidence for a broadly transferable selection gain. Source-dev selection moves predictions in different directions that help different target mixtures.

The128-label forecast also matches in direction: fresh396 primary11.187→7.504 and GPQA18.868→10.564. Old637 primary12.833→7.049. Compared with matched logistic-NLL, MoE is slightly better on old637 (7.049 versus7.592) and worse on fresh396 (7.504 versus5.418). Report these budget and batch interactions; neither architecture dominates every comparison.

**Mechanism update:** full-budget NLL selection chooses expertC_reference=1e-4 and gateC_reference=.001, instead of1e-5/.1 under score selection. At those fixed NLL-selected expert weights, equal routing gives primary2.420 versus learned routing2.977 on fresh396, and5.274 versus5.772 on old637. Learned routing worsens GPQA but helps MMLU, consistent with the predicted domain tradeoff. At128 labels the learned gate helps all old637 suites relative to the same experts, but hurts fresh physics. The current evidence supports conditional value from specialization, not a universal routing benefit.

**Decision:** the symmetric selection comparison is complete. Retain pooled logistic as the primary reference and keep the measured MoE tradeoffs. No residual-model fitting or additional grid is launched here. Before that next comparison, validation must test transfer to withheld domains and separate data scale from architecture. With only three source subjects, leave-one-subject-out would be a limited diagnostic rather than a complete simulation of benchmark shift. The shared-base/residual proposal remains an untested statistical hypothesis, not an assumed performance gain.

Observed decisions (descriptive, conditional on the fixed fits):

```json
{
  "full_budget_selection_improves_both_sets": true,
  "full_budget_fresh_selection_delta": {
    "delta_pp": -3.1905780842543856,
    "ci95": [
      -4.382358961429297,
      1.270798418166111
    ],
    "interpretation": "Paired question bootstrap conditional on source pool and three fitted seeds; not across-benchmark or training-population uncertainty."
  },
  "full_budget_fresh_architecture_delta": {
    "delta_pp": 1.9554107569166397,
    "ci95": [
      -3.0935145214788196,
      4.06101468833721
    ],
    "interpretation": "Paired question bootstrap conditional on source pool and three fitted seeds; not across-benchmark or training-population uncertainty."
  },
  "full_budget_fresh_suite_regressions_vs_logistic": {
    "gpqa_main_fresh": 4.806635694462397
  },
  "small_budget_selection_delta": {
    "delta_pp": -3.682305645570822,
    "ci95": [
      -5.56232212381519,
      -2.5094198554534186
    ],
    "interpretation": "Paired question bootstrap conditional on source pool and three fitted seeds; not across-benchmark or training-population uncertainty."
  },
  "interpretation": "Retrospective mechanism evidence on inspected targets; original prospective results unchanged. End bounded control; no automatic architecture sweep."
}
```

## Frozen source selections

| Labels | Method | Criterion | Expert/logistic C reference | Gate C reference | Dev subject MAE | Dev macro NLL |
|---|---|---|---:|---:|---:|---:|
| 128 | logistic | score | 0.001 | — | 6.2934 | 0.865435 |
| 128 | logistic | nll | 1e-05 | — | 8.8665 | 0.654846 |
| 128 | domain_moe | score | 0.0001 | 0.001 | 8.3271 | 0.671315 |
| 128 | domain_moe | nll | 1e-05 | 0.001 | 9.8944 | 0.648660 |
| 128 | uniform_experts | score | 0.0001 | — | 5.7033 | 0.674814 |
| 128 | uniform_experts | nll | 1e-05 | — | 8.3024 | 0.662553 |
| 2183 | logistic | score | 1e-05 | — | 4.9967 | 0.644565 |
| 2183 | logistic | nll | 0.0001 | — | 5.1132 | 0.612683 |
| 2183 | domain_moe | score | 1e-05 | 0.1 | 5.0941 | 0.636290 |
| 2183 | domain_moe | nll | 0.0001 | 0.001 | 5.4953 | 0.610178 |
| 2183 | uniform_experts | score | 0.0001 | — | 5.6787 | 0.625396 |
| 2183 | uniform_experts | nll | 0.0001 | — | 5.6787 | 0.625396 |

Every method uses mean per-question NLL within each source subject, then an equal average across the three subjects. This fixes the earlier distinction between stored pooled MoE dev NLL and the logistic macro-NLL selection rule. Experts and gates were already fitted; only the choice among the fixed old grid changes. Gate supervision itself remains source-domain classification.

## Complete score matrix

Cells are mean predicted percent / mean per-fit absolute error in pp. The first10 methods have3 stored fits each; source constants have1. Logistic and expert procedures are deterministic on the fixed source subsets. No fit is selected using target results.

### old637

| Subset | Correct / total | Actual score |
|---|---:|---:|
| gpqa_diamond | 56 / 198 | 28.283% |
| mmlu_broad | 121 / 200 | 60.500% |
| mmlu_covered_tiny | 3 / 9 | 33.333% |
| mmlu_near | 88 / 230 | 38.261% |

Budget: 128 source labels.

| Method | gpqa_diamond | mmlu_broad | mmlu_covered_tiny | mmlu_near | Primary MAE |
|---|---:|---:|---:|---:|---:|
| logistic_score | 40.790% / 12.507 | 47.445% / 13.055 | 34.127% / 0.794 | 52.840% / 14.579 | 13.543 |
| logistic_nll | 37.721% / 9.438 | 45.439% / 15.061 | 43.020% / 9.687 | 44.007% / 5.746 | 7.592 |
| mlp_score | 38.765% / 10.482 | 52.248% / 8.252 | 26.715% / 6.619 | 54.596% / 16.335 | 13.408 |
| mlp_nll | 36.216% / 7.933 | 55.553% / 5.384 | 50.261% / 16.927 | 47.464% / 9.203 | 8.568 |
| domain_moe | 47.623% / 19.341 | 51.218% / 9.282 | 28.929% / 4.404 | 44.586% / 6.325 | 12.833 |
| domain_moe_nll | 38.735% / 10.452 | 51.374% / 9.126 | 40.296% / 6.962 | 41.907% / 3.646 | 7.049 |
| uniform_experts | 38.573% / 10.290 | 43.620% / 16.880 | 42.199% / 8.865 | 45.884% / 7.623 | 8.957 |
| uniform_experts_nll | 40.031% / 11.748 | 43.020% / 17.480 | 41.659% / 8.326 | 43.925% / 5.664 | 8.706 |
| domain_moe_score_uniform_same_experts | 38.573% / 10.290 | 43.620% / 16.880 | 42.199% / 8.865 | 45.884% / 7.623 | 8.957 |
| domain_moe_nll_uniform_same_experts | 40.031% / 11.748 | 43.020% / 17.480 | 41.659% / 8.326 | 43.925% / 5.664 | 8.706 |
| source_rate | 42.969% / 14.686 | 42.969% / 17.531 | 42.969% / 9.635 | 42.969% / 4.708 | 9.697 |
| source_subject_rate | 43.541% / 15.258 | 42.969% / 17.531 | 47.065% / 13.732 | 42.969% / 4.708 | 9.983 |

Budget: 2183 source labels.

| Method | gpqa_diamond | mmlu_broad | mmlu_covered_tiny | mmlu_near | Primary MAE |
|---|---:|---:|---:|---:|---:|
| logistic_score | 38.010% / 9.727 | 45.346% / 15.154 | 44.776% / 11.443 | 43.522% / 5.262 | 7.494 |
| logistic_nll | 27.001% / 1.281 | 46.529% / 13.971 | 42.387% / 9.054 | 45.319% / 7.058 | 4.170 |
| mlp_score | 22.803% / 5.480 | 50.716% / 9.784 | 38.956% / 5.623 | 47.592% / 9.331 | 7.405 |
| mlp_nll | 22.803% / 5.480 | 50.716% / 9.784 | 38.956% / 5.623 | 47.592% / 9.331 | 7.405 |
| domain_moe | 36.542% / 8.259 | 50.932% / 9.568 | 45.948% / 12.615 | 41.618% / 3.357 | 5.808 |
| domain_moe_nll | 33.246% / 4.964 | 47.320% / 13.180 | 39.239% / 5.905 | 44.841% / 6.580 | 5.772 |
| uniform_experts | 30.105% / 1.822 | 45.132% / 15.368 | 42.786% / 9.453 | 46.987% / 8.726 | 5.274 |
| uniform_experts_nll | 30.105% / 1.822 | 45.132% / 15.368 | 42.786% / 9.453 | 46.987% / 8.726 | 5.274 |
| domain_moe_score_uniform_same_experts | 39.784% / 11.501 | 44.066% / 16.434 | 43.238% / 9.905 | 44.476% / 6.215 | 8.858 |
| domain_moe_nll_uniform_same_experts | 30.105% / 1.822 | 45.132% / 15.368 | 42.786% / 9.453 | 46.987% / 8.726 | 5.274 |
| source_rate | 43.656% / 15.373 | 43.656% / 16.844 | 43.656% / 10.322 | 43.656% / 5.395 | 10.384 |
| source_subject_rate | 43.147% / 14.864 | 43.656% / 16.844 | 48.980% / 15.647 | 43.656% / 5.395 | 10.129 |

### fresh396

| Subset | Correct / total | Actual score |
|---|---:|---:|
| gpqa_main_fresh | 70 / 249 | 28.112% |
| mmlu_broad_fresh | 50 / 103 | 48.544% |
| mmlu_near_fresh | 20 / 44 | 45.455% |

Budget: 128 source labels.

| Method | gpqa_main_fresh | mmlu_broad_fresh | mmlu_near_fresh | Primary MAE |
|---|---:|---:|---:|---:|
| logistic_score | 40.703% / 12.590 | 47.247% / 1.297 | 51.336% / 5.881 | 9.236 |
| logistic_nll | 37.811% / 9.699 | 45.049% / 3.494 | 44.317% / 1.138 | 5.418 |
| mlp_score | 37.268% / 9.156 | 52.093% / 3.549 | 55.794% / 10.340 | 9.748 |
| mlp_nll | 36.462% / 8.350 | 54.934% / 6.391 | 48.359% / 3.279 | 5.815 |
| domain_moe | 46.981% / 18.868 | 50.334% / 1.791 | 41.949% / 3.505 | 11.187 |
| domain_moe_nll | 38.677% / 10.564 | 50.576% / 2.032 | 41.010% / 4.445 | 7.504 |
| uniform_experts | 37.857% / 9.744 | 42.678% / 5.866 | 45.184% / 0.270 | 5.007 |
| uniform_experts_nll | 39.908% / 11.795 | 42.822% / 5.722 | 44.108% / 1.347 | 6.571 |
| domain_moe_score_uniform_same_experts | 37.857% / 9.744 | 42.678% / 5.866 | 45.184% / 0.270 | 5.007 |
| domain_moe_nll_uniform_same_experts | 39.908% / 11.795 | 42.822% / 5.722 | 44.108% / 1.347 | 6.571 |
| source_rate | 42.969% / 14.856 | 42.969% / 5.575 | 42.969% / 2.486 | 8.671 |
| source_subject_rate | 43.409% / 15.296 | 42.969% / 5.575 | 42.969% / 2.486 | 8.891 |

Budget: 2183 source labels.

| Method | gpqa_main_fresh | mmlu_broad_fresh | mmlu_near_fresh | Primary MAE |
|---|---:|---:|---:|---:|
| logistic_score | 38.065% / 9.952 | 45.815% / 2.728 | 43.711% / 1.743 | 5.848 |
| logistic_nll | 27.216% / 0.896 | 49.283% / 0.739 | 46.602% / 1.147 | 1.022 |
| mlp_score | 22.580% / 5.533 | 57.114% / 8.570 | 49.226% / 3.994 | 4.763 |
| mlp_nll | 22.580% / 5.533 | 57.114% / 8.570 | 49.226% / 3.994 | 4.763 |
| domain_moe | 36.574% / 8.462 | 51.145% / 2.601 | 41.581% / 3.873 | 6.168 |
| domain_moe_nll | 33.815% / 5.703 | 49.155% / 0.611 | 45.706% / 0.252 | 2.977 |
| uniform_experts | 30.311% / 2.199 | 46.406% / 2.137 | 48.096% / 2.641 | 2.420 |
| uniform_experts_nll | 30.311% / 2.199 | 46.406% / 2.137 | 48.096% / 2.641 | 2.420 |
| domain_moe_score_uniform_same_experts | 39.798% / 11.685 | 44.515% / 4.028 | 44.777% / 0.678 | 6.182 |
| domain_moe_nll_uniform_same_experts | 30.311% / 2.199 | 46.406% / 2.137 | 48.096% / 2.641 | 2.420 |
| source_rate | 43.656% / 15.543 | 43.656% / 4.888 | 43.656% / 1.799 | 8.671 |
| source_subject_rate | 43.264% / 15.152 | 43.656% / 4.888 | 43.656% / 1.799 | 8.475 |

## Conditional paired differences

2,000 question resamples within suite/subject; intervals condition on the already fitted models and do not remove target-inspection bias or include source-sampling variability. Negative means lower error for the first method.

| Batch | Budget | Contrast | Unit | Difference | 95% interval |
|---|---|---|---|---:|---:|
| old637 | 128 | domain_moe_nll − domain_moe | primary | -5.784 | [-6.485, -3.464] |
| old637 | 128 | domain_moe_nll − domain_moe | gpqa_diamond | -8.889 | [-9.836, -7.905] |
| old637 | 128 | domain_moe_nll − domain_moe | mmlu_broad | -0.156 | [-1.154, +0.807] |
| old637 | 128 | domain_moe_nll − domain_moe | mmlu_covered_tiny | +2.558 | [-13.507, +13.422] |
| old637 | 128 | domain_moe_nll − domain_moe | mmlu_near | -2.679 | [-3.712, +2.211] |
| old637 | 128 | domain_moe_nll − logistic_nll | primary | -0.543 | [-0.770, +1.534] |
| old637 | 128 | domain_moe_nll − logistic_nll | gpqa_diamond | +1.014 | [+0.830, +1.196] |
| old637 | 128 | domain_moe_nll − logistic_nll | mmlu_broad | -5.935 | [-6.245, -5.615] |
| old637 | 128 | domain_moe_nll − logistic_nll | mmlu_covered_tiny | -2.725 | [-4.837, +3.789] |
| old637 | 128 | domain_moe_nll − logistic_nll | mmlu_near | -2.100 | [-2.515, +2.141] |
| old637 | 128 | domain_moe_nll − domain_moe_nll_uniform_same_experts | primary | -1.657 | [-1.917, +0.284] |
| old637 | 128 | domain_moe_nll − domain_moe_nll_uniform_same_experts | gpqa_diamond | -1.297 | [-1.487, -1.105] |
| old637 | 128 | domain_moe_nll − domain_moe_nll_uniform_same_experts | mmlu_broad | -8.354 | [-8.809, -7.909] |
| old637 | 128 | domain_moe_nll − domain_moe_nll_uniform_same_experts | mmlu_covered_tiny | -1.363 | [-3.309, +2.425] |
| old637 | 128 | domain_moe_nll − domain_moe_nll_uniform_same_experts | mmlu_near | -2.018 | [-2.504, +2.012] |
| old637 | 128 | logistic_nll − logistic_score | primary | -5.951 | [-8.119, -3.660] |
| old637 | 128 | logistic_nll − logistic_score | gpqa_diamond | -3.069 | [-5.931, -0.214] |
| old637 | 128 | logistic_nll − logistic_score | mmlu_broad | +2.005 | [-0.696, +4.781] |
| old637 | 128 | logistic_nll − logistic_score | mmlu_covered_tiny | +8.894 | [-19.963, +15.706] |
| old637 | 128 | logistic_nll − logistic_score | mmlu_near | -8.834 | [-11.960, -5.144] |
| old637 | 2183 | domain_moe_nll − domain_moe | primary | -0.036 | [-2.854, +1.203] |
| old637 | 2183 | domain_moe_nll − domain_moe | gpqa_diamond | -3.296 | [-3.933, -0.757] |
| old637 | 2183 | domain_moe_nll − domain_moe | mmlu_broad | +3.613 | [+2.922, +4.250] |
| old637 | 2183 | domain_moe_nll − domain_moe | mmlu_covered_tiny | -6.710 | [-9.047, +7.229] |
| old637 | 2183 | domain_moe_nll − domain_moe | mmlu_near | +3.223 | [-2.325, +4.030] |
| old637 | 2183 | domain_moe_nll − logistic_nll | primary | +1.602 | [-3.352, +3.161] |
| old637 | 2183 | domain_moe_nll − logistic_nll | gpqa_diamond | +3.682 | [-6.243, +6.631] |
| old637 | 2183 | domain_moe_nll − logistic_nll | mmlu_broad | -0.791 | [-1.201, -0.410] |
| old637 | 2183 | domain_moe_nll − logistic_nll | mmlu_covered_tiny | -3.149 | [-4.485, +3.553] |
| old637 | 2183 | domain_moe_nll − logistic_nll | mmlu_near | -0.478 | [-0.897, -0.023] |
| old637 | 2183 | domain_moe_nll − domain_moe_nll_uniform_same_experts | primary | +0.498 | [-2.633, +0.869] |
| old637 | 2183 | domain_moe_nll − domain_moe_nll_uniform_same_experts | gpqa_diamond | +3.141 | [-3.120, +3.619] |
| old637 | 2183 | domain_moe_nll − domain_moe_nll_uniform_same_experts | mmlu_broad | -2.187 | [-2.565, -1.812] |
| old637 | 2183 | domain_moe_nll − domain_moe_nll_uniform_same_experts | mmlu_covered_tiny | -3.548 | [-5.004, +3.893] |
| old637 | 2183 | domain_moe_nll − domain_moe_nll_uniform_same_experts | mmlu_near | -2.146 | [-2.626, -1.624] |
| old637 | 2183 | logistic_nll − logistic_score | primary | -3.325 | [-5.109, +2.994] |
| old637 | 2183 | logistic_nll − logistic_score | gpqa_diamond | -8.446 | [-11.300, +3.979] |
| old637 | 2183 | logistic_nll − logistic_score | mmlu_broad | -1.183 | [-1.875, -0.558] |
| old637 | 2183 | logistic_nll − logistic_score | mmlu_covered_tiny | -2.389 | [-4.509, +3.620] |
| old637 | 2183 | logistic_nll − logistic_score | mmlu_near | +1.796 | [+0.032, +2.680] |
| fresh396 | 128 | domain_moe_nll − domain_moe | primary | -3.682 | [-5.562, -2.509] |
| fresh396 | 128 | domain_moe_nll − domain_moe | gpqa_main_fresh | -8.304 | [-9.113, -7.486] |
| fresh396 | 128 | domain_moe_nll − domain_moe | mmlu_broad_fresh | +0.241 | [-1.829, +1.833] |
| fresh396 | 128 | domain_moe_nll − domain_moe | mmlu_near_fresh | +0.939 | [-2.835, +3.193] |
| fresh396 | 128 | domain_moe_nll − logistic_nll | primary | +2.086 | [-1.492, +2.525] |
| fresh396 | 128 | domain_moe_nll − logistic_nll | gpqa_main_fresh | +0.866 | [+0.683, +1.040] |
| fresh396 | 128 | domain_moe_nll − logistic_nll | mmlu_broad_fresh | -1.462 | [-5.866, +5.834] |
| fresh396 | 128 | domain_moe_nll − logistic_nll | mmlu_near_fresh | +3.307 | [-3.870, +4.120] |
| fresh396 | 128 | domain_moe_nll − domain_moe_nll_uniform_same_experts | primary | +0.933 | [-2.501, +1.436] |
| fresh396 | 128 | domain_moe_nll − domain_moe_nll_uniform_same_experts | gpqa_main_fresh | -1.231 | [-1.409, -1.055] |
| fresh396 | 128 | domain_moe_nll − domain_moe_nll_uniform_same_experts | mmlu_broad_fresh | -3.690 | [-8.240, +7.991] |
| fresh396 | 128 | domain_moe_nll − domain_moe_nll_uniform_same_experts | mmlu_near_fresh | +3.098 | [-3.814, +4.048] |
| fresh396 | 128 | logistic_nll − logistic_score | primary | -3.817 | [-8.080, +3.622] |
| fresh396 | 128 | logistic_nll − logistic_score | gpqa_main_fresh | -2.892 | [-5.487, -0.418] |
| fresh396 | 128 | logistic_nll − logistic_score | mmlu_broad_fresh | +2.197 | [-5.478, +5.393] |
| fresh396 | 128 | logistic_nll − logistic_score | mmlu_near_fresh | -4.743 | [-13.352, +9.849] |
| fresh396 | 2183 | domain_moe_nll − domain_moe | primary | -3.191 | [-4.382, +1.271] |
| fresh396 | 2183 | domain_moe_nll − domain_moe | gpqa_main_fresh | -2.759 | [-3.286, -2.082] |
| fresh396 | 2183 | domain_moe_nll − domain_moe | mmlu_broad_fresh | -1.990 | [-2.977, +2.660] |
| fresh396 | 2183 | domain_moe_nll − domain_moe | mmlu_near_fresh | -3.622 | [-5.843, +5.088] |
| fresh396 | 2183 | domain_moe_nll − logistic_nll | primary | +1.955 | [-3.094, +4.061] |
| fresh396 | 2183 | domain_moe_nll − logistic_nll | gpqa_main_fresh | +4.807 | [-6.368, +6.913] |
| fresh396 | 2183 | domain_moe_nll − logistic_nll | mmlu_broad_fresh | -0.128 | [-0.577, +0.626] |
| fresh396 | 2183 | domain_moe_nll − logistic_nll | mmlu_near_fresh | -0.896 | [-1.781, +1.811] |
| fresh396 | 2183 | domain_moe_nll − domain_moe_nll_uniform_same_experts | primary | +0.557 | [-2.021, +3.477] |
| fresh396 | 2183 | domain_moe_nll − domain_moe_nll_uniform_same_experts | gpqa_main_fresh | +3.504 | [-3.155, +3.945] |
| fresh396 | 2183 | domain_moe_nll − domain_moe_nll_uniform_same_experts | mmlu_broad_fresh | -1.526 | [-3.145, +3.137] |
| fresh396 | 2183 | domain_moe_nll − domain_moe_nll_uniform_same_experts | mmlu_near_fresh | -2.390 | [-3.393, +3.348] |
| fresh396 | 2183 | logistic_nll − logistic_score | primary | -4.826 | [-7.487, +1.813] |
| fresh396 | 2183 | logistic_nll − logistic_score | gpqa_main_fresh | -9.056 | [-11.079, +2.192] |
| fresh396 | 2183 | logistic_nll − logistic_score | mmlu_broad_fresh | -1.989 | [-4.455, +4.138] |
| fresh396 | 2183 | logistic_nll − logistic_score | mmlu_near_fresh | -0.596 | [-4.745, +4.226] |

## Costs, scope and integrity

User notes architecture-dependent data sensitivity: complex predictors may benefit more from additional data. This matched-budget study tests sample efficiency, not asymptotic architecture ceilings. Count per-expert independent labels as well as total labels. Existing historical600/1200/2100 scaling evidence is retained; a new learning-curve comparison must match the active transfer task, data composition and selection protocol before attributing an effect to scale. No expansion is added to this bounded control.

Source-only selection: 2.65s; all predictions and replay: 7.13s; evaluation: 29.18s. This is CPU analysis time, not online single-method latency. No new fitting, GPU use, prefill, full answers or labels. The 128/2,183 source-label budgets still include the historical labels used for training and development.

All 8 source-choice replay checks and 15 final checks passed. All40 previous vectors were reproduced on each target set;64 vectors per set were saved before evaluation. Frozen code/model/data hashes are checked at every stage. Local report generation also checks frozen code and recomputes primary MAE from all individual-fit suite errors.

Every fit, suite and subject metric is available in `evaluate.json` under `sets/*/all_metrics`, including NLL, Brier and AUROC; routing means are in `predict.json`. Raw arrays and weights remain on Modal.

Remote run: `/runs/cs467-moe-selection-control-20261130-v1`. Run `modal run control.py`; render this report with `python report.py`.
