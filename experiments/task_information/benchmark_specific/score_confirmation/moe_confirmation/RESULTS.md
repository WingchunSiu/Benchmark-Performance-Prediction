# Independent new-item confirmation of aligned-reader MoE

Frozen Qwen3-1.7B; November 29, 2026. The reader format, weights, scalers and source-dev choices are reused unchanged. No new training or parameter selection. All 40 prediction vectors were locked before any of the 396 new official solver answers were generated.

## Main result

Full-budget primary score MAE: logistic **5.85 pp**, MLP **4.76 pp**, MoE **6.17 pp**. MoE minus logistic: **+0.32 pp**, paired 95% interval **[-2.12, +0.74]**.

**The registered overall MoE improvement did not reproduce.** GPQA absolute error improves from 9.95 to 8.46 pp, while physics error rises from 1.74 to 3.87 pp; broad error moves from 2.73 to 2.60 pp. The physics point regression exceeds the registered 1-pp margin, although its paired interval crosses zero. The original aligned reader remains in use; the dedicated-format/token branch stays stopped.

The already frozen **NLL-selected logistic control** is most accurate among the registered full-budget methods: primary MAE **1.02 pp**, with GPQA/physics/broad errors **0.90/1.15/0.74 pp**. Uniform experts attain **2.42 pp**. These controls were included before new outcomes, with no new selection or fitting. The main evaluation criterion remains score error; NLL describes how that logistic configuration was previously selected on source development data.

Primary MAE is the equal-weight mean of GPQA and MMLU-physics whole-subset absolute score errors, computed separately for each stored fit and then averaged. MMLU-broad is a separately reported safeguard. These are subset scores under the fixed official answering/grading protocols, not full benchmark leaderboard scores.

| New subset | Official correct / total | Actual score |
|---|---:|---:|
| GPQA Main fresh subset (249) | 70 / 249 | 28.11% |
| MMLU physics (44) | 20 / 44 | 45.45% |
| MMLU business/economics/psychology (103) | 50 / 103 | 48.54% |

## Prediction versus observation and belief update

The saved prediction was a low-to-moderate-confidence 0–2 pp primary reduction from MoE. The observed change is +0.32 pp, with a conditional paired interval [−2.12,+0.74]. Its GPQA advantage reproduces, but the combined gain and MMLU safeguards do not. New MMLU-near contains only 44 physics questions, and broad is business-heavy; the earlier mixed-subject units and these fresh subsets are not interchangeable.

The NLL-selected logistic control was also better on the earlier aligned queries (primary 4.17 versus score-selected logistic 7.49 and MoE 5.81). Its new-item result strengthens the case for retaining this existing simple predictor. For full-budget logistic, source score selection chose C=1e-5 with dev subject MAE 5.00; NLL selection chose C=1e-4 with MAE 5.11 and lower dev NLL (0.613 versus 0.645). Thus a 0.12-pp source-dev score advantage chose the configuration with worse target score estimation. Sensitivity of aggregate source-dev selection to limited groups is a plausible explanation to test, not a demonstrated cause or a general claim that NLL always selects better.

At 128 source labels, MoE primary MAE is 11.19 versus logistic-score 9.24, MLP-score 9.75, NLL-selected logistic 5.42, and uniform experts 5.01. MoE still overestimates GPQA (46.98% predicted versus 28.11% actual). The full-budget result should not be described as the same few-label performance.

The next discriminating question is whether the selection rule stays reliable across independently drawn source/development samples, with the same architecture and fixed target evaluation. This is a proposal, not an initiated sweep. No new configuration is fitted or target-tuned after this confirmation.

Registered decisions:

```json
{
  "primary_point_improvement": false,
  "primary_conditional_confirmation": false,
  "mmlu_no_material_point_regression": false,
  "mmlu_one_pp_noninferiority_confirmed": {
    "mmlu_near_fresh": false,
    "mmlu_broad_fresh": false
  }
}
```

A negative primary difference with its interval entirely below zero supports the registered conditional confirmation. MMLU point regressions above 1 pp and confidence bounds for 1-pp noninferiority are reported separately. These intervals condition on the already fitted predictors; they do not include new source-sample training variability or establish generalization to new benchmark families/checkpoints.

## All frozen methods and budgets

Source budgets include both train and development labels: 128 = 96 + 32; 2,183 = 2,015 + 168. Table cells show mean predicted score / mean per-run absolute error. The means of predictions are descriptive, not an evaluated ensemble. Logistic and expert procedures give identical results across the retained seed labels because their inputs and fitting are deterministic. MLP full-budget primary errors are 7.98, 1.41 and 4.90 pp; all three enter the reported 4.76 pp. The source samples are fixed, so these are not three independent source draws.


### Source labels: 128

| Method | GPQA predicted / AE | Physics predicted / AE | Broad predicted / AE | Primary MAE |
|---|---:|---:|---:|---:|
| logistic_score | 40.70% / 12.59 | 51.34% / 5.88 | 47.25% / 1.30 | 9.24 |
| logistic_nll | 37.81% / 9.70 | 44.32% / 1.14 | 45.05% / 3.49 | 5.42 |
| mlp_score | 37.27% / 9.16 | 55.79% / 10.34 | 52.09% / 3.55 | 9.75 |
| mlp_nll | 36.46% / 8.35 | 48.36% / 3.28 | 54.93% / 6.39 | 5.81 |
| domain_moe | 46.98% / 18.87 | 41.95% / 3.51 | 50.33% / 1.79 | 11.19 |
| uniform_experts | 37.86% / 9.74 | 45.18% / 0.27 | 42.68% / 5.87 | 5.01 |
| source_rate | 42.97% / 14.86 | 42.97% / 2.49 | 42.97% / 5.57 | 8.67 |
| source_subject_rate | 43.41% / 15.30 | 42.97% / 2.49 | 42.97% / 5.57 | 8.89 |

### Source labels: 2183

| Method | GPQA predicted / AE | Physics predicted / AE | Broad predicted / AE | Primary MAE |
|---|---:|---:|---:|---:|
| logistic_score | 38.06% / 9.95 | 43.71% / 1.74 | 45.82% / 2.73 | 5.85 |
| logistic_nll | 27.22% / 0.90 | 46.60% / 1.15 | 49.28% / 0.74 | 1.02 |
| mlp_score | 22.58% / 5.53 | 49.23% / 3.99 | 57.11% / 8.57 | 4.76 |
| mlp_nll | 22.58% / 5.53 | 49.23% / 3.99 | 57.11% / 8.57 | 4.76 |
| domain_moe | 36.57% / 8.46 | 41.58% / 3.87 | 51.14% / 2.60 | 6.17 |
| uniform_experts | 30.31% / 2.20 | 48.10% / 2.64 | 46.41% / 2.14 | 2.42 |
| source_rate | 43.66% / 15.54 | 43.66% / 1.80 | 43.66% / 4.89 | 8.67 |
| source_subject_rate | 43.26% / 15.15 | 43.66% / 1.80 | 43.66% / 4.89 | 8.48 |

The MoE and uniform-expert procedures retain their separately source-selected expert regularization; the contrast does not isolate the gate while holding expert weights identical. Source-subject rate uses available subject metadata, unlike the learned predictors and gate, whose inputs contain no target category labels.

## Paired comparisons

| Budget | MoE minus baseline | Unit | AE difference | Paired 95% interval |
|---|---|---|---:|---:|
| 128 | logistic_score | primary | +1.951 | [-3.964, +9.132] |
| 128 | logistic_score | mmlu_near_fresh | -2.376 | [-13.965, +11.568] |
| 128 | logistic_score | mmlu_broad_fresh | +0.493 | [-5.278, +4.767] |
| 128 | logistic_score | gpqa_main_fresh | +6.278 | [+4.173, +8.291] |
| 128 | mlp_score | primary | +1.439 | [-4.705, +11.936] |
| 128 | mlp_score | mmlu_near_fresh | -6.834 | [-19.185, +13.667] |
| 128 | mlp_score | mmlu_broad_fresh | -1.758 | [-4.805, +2.649] |
| 128 | mlp_score | gpqa_main_fresh | +9.712 | [+7.566, +11.634] |
| 128 | uniform_experts | primary | +6.180 | [+2.090, +7.427] |
| 128 | uniform_experts | mmlu_near_fresh | +3.235 | [-4.915, +5.441] |
| 128 | uniform_experts | mmlu_broad_fresh | -4.075 | [-8.490, +8.262] |
| 128 | uniform_experts | gpqa_main_fresh | +9.124 | [+8.512, +9.739] |
| 128 | logistic_nll | primary | +5.768 | [+2.411, +7.114] |
| 128 | logistic_nll | mmlu_near_fresh | +2.368 | [-4.351, +4.985] |
| 128 | logistic_nll | mmlu_broad_fresh | -1.704 | [-6.583, +6.827] |
| 128 | logistic_nll | gpqa_main_fresh | +9.169 | [+8.323, +10.053] |
| 2183 | logistic_score | primary | +0.320 | [-2.119, +0.738] |
| 2183 | logistic_score | mmlu_near_fresh | +2.130 | [-2.735, +2.971] |
| 2183 | logistic_score | mmlu_broad_fresh | -0.127 | [-5.639, +5.690] |
| 2183 | logistic_score | gpqa_main_fresh | -1.490 | [-1.583, -1.391] |
| 2183 | mlp_score | primary | +1.404 | [-6.927, +8.814] |
| 2183 | mlp_score | mmlu_near_fresh | -0.121 | [-10.542, +10.431] |
| 2183 | mlp_score | mmlu_broad_fresh | -5.969 | [-7.849, +4.226] |
| 2183 | mlp_score | gpqa_main_fresh | +2.929 | [-8.388, +11.226] |
| 2183 | uniform_experts | primary | +3.748 | [-2.129, +7.317] |
| 2183 | uniform_experts | mmlu_near_fresh | +1.232 | [-7.731, +8.408] |
| 2183 | uniform_experts | mmlu_broad_fresh | +0.464 | [-5.204, +5.425] |
| 2183 | uniform_experts | gpqa_main_fresh | +6.263 | [-0.533, +6.529] |
| 2183 | logistic_nll | primary | +5.146 | [-2.961, +7.922] |
| 2183 | logistic_nll | mmlu_near_fresh | +2.726 | [-6.256, +7.079] |
| 2183 | logistic_nll | mmlu_broad_fresh | +1.862 | [-2.464, +2.835] |
| 2183 | logistic_nll | gpqa_main_fresh | +7.566 | [-3.676, +9.613] |

## Individual fits and secondary diagnostics

| Fit | Subset | Predicted (%) | AE (pp) | Subject MAE (pp) | NLL | Brier | AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| 128__logistic_score__s467 | mmlu_near_fresh | 51.336 | 5.881 | 5.881 | 0.80758 | 0.28701 | 0.5854 |
| 128__logistic_score__s467 | mmlu_broad_fresh | 47.247 | 1.297 | 31.441 | 0.81994 | 0.29043 | 0.5698 |
| 128__logistic_score__s467 | gpqa_main_fresh | 40.703 | 12.590 | 15.345 | 0.81448 | 0.28610 | 0.4935 |
| 128__logistic_score__s468 | mmlu_near_fresh | 51.336 | 5.881 | 5.881 | 0.80758 | 0.28701 | 0.5854 |
| 128__logistic_score__s468 | mmlu_broad_fresh | 47.247 | 1.297 | 31.441 | 0.81994 | 0.29043 | 0.5698 |
| 128__logistic_score__s468 | gpqa_main_fresh | 40.703 | 12.590 | 15.345 | 0.81448 | 0.28610 | 0.4935 |
| 128__logistic_score__s469 | mmlu_near_fresh | 51.336 | 5.881 | 5.881 | 0.80758 | 0.28701 | 0.5854 |
| 128__logistic_score__s469 | mmlu_broad_fresh | 47.247 | 1.297 | 31.441 | 0.81994 | 0.29043 | 0.5698 |
| 128__logistic_score__s469 | gpqa_main_fresh | 40.703 | 12.590 | 15.345 | 0.81448 | 0.28610 | 0.4935 |
| 128__logistic_nll__s467 | mmlu_near_fresh | 44.317 | 1.138 | 1.138 | 0.68055 | 0.24374 | 0.5521 |
| 128__logistic_nll__s467 | mmlu_broad_fresh | 45.049 | 3.494 | 21.984 | 0.68192 | 0.24434 | 0.6060 |
| 128__logistic_nll__s467 | gpqa_main_fresh | 37.811 | 9.699 | 9.172 | 0.61658 | 0.21240 | 0.5069 |
| 128__logistic_nll__s468 | mmlu_near_fresh | 44.317 | 1.138 | 1.138 | 0.68055 | 0.24374 | 0.5521 |
| 128__logistic_nll__s468 | mmlu_broad_fresh | 45.049 | 3.494 | 21.984 | 0.68192 | 0.24434 | 0.6060 |
| 128__logistic_nll__s468 | gpqa_main_fresh | 37.811 | 9.699 | 9.172 | 0.61658 | 0.21240 | 0.5069 |
| 128__logistic_nll__s469 | mmlu_near_fresh | 44.317 | 1.138 | 1.138 | 0.68055 | 0.24374 | 0.5521 |
| 128__logistic_nll__s469 | mmlu_broad_fresh | 45.049 | 3.494 | 21.984 | 0.68192 | 0.24434 | 0.6060 |
| 128__logistic_nll__s469 | gpqa_main_fresh | 37.811 | 9.699 | 9.172 | 0.61658 | 0.21240 | 0.5069 |
| 128__mlp_score__s467 | mmlu_near_fresh | 56.868 | 11.413 | 11.413 | 0.98015 | 0.32155 | 0.5667 |
| 128__mlp_score__s467 | mmlu_broad_fresh | 53.429 | 4.885 | 35.679 | 0.96151 | 0.31979 | 0.5672 |
| 128__mlp_score__s467 | gpqa_main_fresh | 39.185 | 11.073 | 12.472 | 0.82029 | 0.28208 | 0.5081 |
| 128__mlp_score__s468 | mmlu_near_fresh | 56.919 | 11.465 | 11.465 | 0.98660 | 0.32497 | 0.5583 |
| 128__mlp_score__s468 | mmlu_broad_fresh | 52.966 | 4.423 | 37.157 | 0.91302 | 0.31418 | 0.5577 |
| 128__mlp_score__s468 | gpqa_main_fresh | 32.757 | 4.645 | 12.083 | 0.80035 | 0.27121 | 0.4939 |
| 128__mlp_score__s469 | mmlu_near_fresh | 53.595 | 8.140 | 8.140 | 0.96879 | 0.32342 | 0.5708 |
| 128__mlp_score__s469 | mmlu_broad_fresh | 49.883 | 1.339 | 27.890 | 0.93282 | 0.31715 | 0.5626 |
| 128__mlp_score__s469 | gpqa_main_fresh | 39.862 | 11.749 | 13.957 | 0.78953 | 0.27917 | 0.4892 |
| 128__mlp_nll__s467 | mmlu_near_fresh | 47.074 | 1.620 | 1.620 | 0.69741 | 0.25258 | 0.5396 |
| 128__mlp_nll__s467 | mmlu_broad_fresh | 55.834 | 7.291 | 24.587 | 0.68580 | 0.24640 | 0.6306 |
| 128__mlp_nll__s467 | gpqa_main_fresh | 37.503 | 9.391 | 9.001 | 0.61721 | 0.21290 | 0.5610 |
| 128__mlp_nll__s468 | mmlu_near_fresh | 53.111 | 7.656 | 7.656 | 0.71458 | 0.26123 | 0.5042 |
| 128__mlp_nll__s468 | mmlu_broad_fresh | 58.698 | 10.154 | 26.884 | 0.68591 | 0.24726 | 0.6494 |
| 128__mlp_nll__s468 | gpqa_main_fresh | 33.512 | 5.399 | 6.903 | 0.60970 | 0.20882 | 0.5387 |
| 128__mlp_nll__s469 | mmlu_near_fresh | 44.892 | 0.563 | 0.563 | 0.70765 | 0.25738 | 0.4958 |
| 128__mlp_nll__s469 | mmlu_broad_fresh | 50.272 | 1.728 | 18.382 | 0.68781 | 0.24695 | 0.5864 |
| 128__mlp_nll__s469 | gpqa_main_fresh | 38.372 | 10.260 | 9.867 | 0.62781 | 0.21798 | 0.4980 |
| 128__domain_moe__s467 | mmlu_near_fresh | 41.949 | 3.505 | 3.505 | 0.70101 | 0.25389 | 0.5437 |
| 128__domain_moe__s467 | mmlu_broad_fresh | 50.334 | 1.791 | 26.754 | 0.70698 | 0.25556 | 0.5668 |
| 128__domain_moe__s467 | gpqa_main_fresh | 46.981 | 18.868 | 18.750 | 0.68110 | 0.24412 | 0.5302 |
| 128__uniform_experts__s467 | mmlu_near_fresh | 45.184 | 0.270 | 0.270 | 0.67857 | 0.24277 | 0.5938 |
| 128__uniform_experts__s467 | mmlu_broad_fresh | 42.678 | 5.866 | 25.101 | 0.69895 | 0.25188 | 0.5589 |
| 128__uniform_experts__s467 | gpqa_main_fresh | 37.857 | 9.744 | 9.430 | 0.63479 | 0.22154 | 0.4828 |
| 128__domain_moe__s468 | mmlu_near_fresh | 41.949 | 3.505 | 3.505 | 0.70101 | 0.25389 | 0.5437 |
| 128__domain_moe__s468 | mmlu_broad_fresh | 50.334 | 1.791 | 26.754 | 0.70698 | 0.25556 | 0.5668 |
| 128__domain_moe__s468 | gpqa_main_fresh | 46.981 | 18.868 | 18.750 | 0.68110 | 0.24412 | 0.5302 |
| 128__uniform_experts__s468 | mmlu_near_fresh | 45.184 | 0.270 | 0.270 | 0.67857 | 0.24277 | 0.5938 |
| 128__uniform_experts__s468 | mmlu_broad_fresh | 42.678 | 5.866 | 25.101 | 0.69895 | 0.25188 | 0.5589 |
| 128__uniform_experts__s468 | gpqa_main_fresh | 37.857 | 9.744 | 9.430 | 0.63479 | 0.22154 | 0.4828 |
| 128__domain_moe__s469 | mmlu_near_fresh | 41.949 | 3.505 | 3.505 | 0.70101 | 0.25389 | 0.5437 |
| 128__domain_moe__s469 | mmlu_broad_fresh | 50.334 | 1.791 | 26.754 | 0.70698 | 0.25556 | 0.5668 |
| 128__domain_moe__s469 | gpqa_main_fresh | 46.981 | 18.868 | 18.750 | 0.68110 | 0.24412 | 0.5302 |
| 128__uniform_experts__s469 | mmlu_near_fresh | 45.184 | 0.270 | 0.270 | 0.67857 | 0.24277 | 0.5938 |
| 128__uniform_experts__s469 | mmlu_broad_fresh | 42.678 | 5.866 | 25.101 | 0.69895 | 0.25188 | 0.5589 |
| 128__uniform_experts__s469 | gpqa_main_fresh | 37.857 | 9.744 | 9.430 | 0.63479 | 0.22154 | 0.4828 |
| 128__source_rate | mmlu_near_fresh | 42.969 | 2.486 | 2.486 | 0.69026 | 0.24855 | 0.5000 |
| 128__source_rate | mmlu_broad_fresh | 42.969 | 5.575 | 21.920 | 0.69901 | 0.25290 | 0.5000 |
| 128__source_rate | gpqa_main_fresh | 42.969 | 14.856 | 14.104 | 0.64116 | 0.22416 | 0.5000 |
| 128__source_subject_rate | mmlu_near_fresh | 42.969 | 2.486 | 2.486 | 0.69026 | 0.24855 | 0.5000 |
| 128__source_subject_rate | mmlu_broad_fresh | 42.969 | 5.575 | 21.920 | 0.69901 | 0.25290 | 0.5000 |
| 128__source_subject_rate | gpqa_main_fresh | 43.409 | 15.296 | 14.510 | 0.64538 | 0.22624 | 0.4275 |
| 2183__logistic_score__s467 | mmlu_near_fresh | 43.711 | 1.743 | 1.743 | 0.68595 | 0.24640 | 0.5146 |
| 2183__logistic_score__s467 | mmlu_broad_fresh | 45.815 | 2.728 | 20.553 | 0.68453 | 0.24571 | 0.6581 |
| 2183__logistic_score__s467 | gpqa_main_fresh | 38.065 | 9.952 | 9.335 | 0.61613 | 0.21211 | 0.5154 |
| 2183__logistic_score__s468 | mmlu_near_fresh | 43.711 | 1.743 | 1.743 | 0.68595 | 0.24640 | 0.5146 |
| 2183__logistic_score__s468 | mmlu_broad_fresh | 45.815 | 2.728 | 20.553 | 0.68453 | 0.24571 | 0.6581 |
| 2183__logistic_score__s468 | gpqa_main_fresh | 38.065 | 9.952 | 9.335 | 0.61613 | 0.21211 | 0.5154 |
| 2183__logistic_score__s469 | mmlu_near_fresh | 43.711 | 1.743 | 1.743 | 0.68595 | 0.24640 | 0.5146 |
| 2183__logistic_score__s469 | mmlu_broad_fresh | 45.815 | 2.728 | 20.553 | 0.68453 | 0.24571 | 0.6581 |
| 2183__logistic_score__s469 | gpqa_main_fresh | 38.065 | 9.952 | 9.335 | 0.61613 | 0.21211 | 0.5154 |
| 2183__logistic_nll__s467 | mmlu_near_fresh | 46.602 | 1.147 | 1.147 | 0.65837 | 0.23303 | 0.6271 |
| 2183__logistic_nll__s467 | mmlu_broad_fresh | 49.283 | 0.739 | 20.813 | 0.66313 | 0.23515 | 0.6630 |
| 2183__logistic_nll__s467 | gpqa_main_fresh | 27.216 | 0.896 | 6.453 | 0.60044 | 0.20446 | 0.4912 |
| 2183__logistic_nll__s468 | mmlu_near_fresh | 46.602 | 1.147 | 1.147 | 0.65837 | 0.23303 | 0.6271 |
| 2183__logistic_nll__s468 | mmlu_broad_fresh | 49.283 | 0.739 | 20.813 | 0.66313 | 0.23515 | 0.6630 |
| 2183__logistic_nll__s468 | gpqa_main_fresh | 27.216 | 0.896 | 6.453 | 0.60044 | 0.20446 | 0.4912 |
| 2183__logistic_nll__s469 | mmlu_near_fresh | 46.602 | 1.147 | 1.147 | 0.65837 | 0.23303 | 0.6271 |
| 2183__logistic_nll__s469 | mmlu_broad_fresh | 49.283 | 0.739 | 20.813 | 0.66313 | 0.23515 | 0.6630 |
| 2183__logistic_nll__s469 | gpqa_main_fresh | 27.216 | 0.896 | 6.453 | 0.60044 | 0.20446 | 0.4912 |
| 2183__mlp_score__s467 | mmlu_near_fresh | 51.801 | 6.347 | 6.347 | 0.72445 | 0.26082 | 0.5896 |
| 2183__mlp_score__s467 | mmlu_broad_fresh | 60.727 | 12.183 | 21.979 | 0.70015 | 0.25048 | 0.6347 |
| 2183__mlp_score__s467 | gpqa_main_fresh | 18.495 | 9.617 | 10.200 | 0.66212 | 0.22202 | 0.4690 |
| 2183__mlp_score__s468 | mmlu_near_fresh | 45.121 | 0.333 | 0.333 | 0.62449 | 0.21794 | 0.6813 |
| 2183__mlp_score__s468 | mmlu_broad_fresh | 53.966 | 5.422 | 30.254 | 0.66874 | 0.23848 | 0.6336 |
| 2183__mlp_score__s468 | gpqa_main_fresh | 25.631 | 2.481 | 6.677 | 0.61955 | 0.21006 | 0.5027 |
| 2183__mlp_score__s469 | mmlu_near_fresh | 50.756 | 5.302 | 5.302 | 0.65894 | 0.23633 | 0.6271 |
| 2183__mlp_score__s469 | mmlu_broad_fresh | 56.649 | 8.105 | 22.577 | 0.70011 | 0.25188 | 0.5985 |
| 2183__mlp_score__s469 | gpqa_main_fresh | 23.612 | 4.501 | 9.566 | 0.64292 | 0.21874 | 0.4057 |
| 2183__mlp_nll__s467 | mmlu_near_fresh | 51.801 | 6.347 | 6.347 | 0.72445 | 0.26082 | 0.5896 |
| 2183__mlp_nll__s467 | mmlu_broad_fresh | 60.727 | 12.183 | 21.979 | 0.70015 | 0.25048 | 0.6347 |
| 2183__mlp_nll__s467 | gpqa_main_fresh | 18.495 | 9.617 | 10.200 | 0.66212 | 0.22202 | 0.4690 |
| 2183__mlp_nll__s468 | mmlu_near_fresh | 45.121 | 0.333 | 0.333 | 0.62449 | 0.21794 | 0.6813 |
| 2183__mlp_nll__s468 | mmlu_broad_fresh | 53.966 | 5.422 | 30.254 | 0.66874 | 0.23848 | 0.6336 |
| 2183__mlp_nll__s468 | gpqa_main_fresh | 25.631 | 2.481 | 6.677 | 0.61955 | 0.21006 | 0.5027 |
| 2183__mlp_nll__s469 | mmlu_near_fresh | 50.756 | 5.302 | 5.302 | 0.65894 | 0.23633 | 0.6271 |
| 2183__mlp_nll__s469 | mmlu_broad_fresh | 56.649 | 8.105 | 22.577 | 0.70011 | 0.25188 | 0.5985 |
| 2183__mlp_nll__s469 | gpqa_main_fresh | 23.612 | 4.501 | 9.566 | 0.64292 | 0.21874 | 0.4057 |
| 2183__domain_moe__s467 | mmlu_near_fresh | 41.581 | 3.873 | 3.873 | 0.69746 | 0.25214 | 0.5312 |
| 2183__domain_moe__s467 | mmlu_broad_fresh | 51.145 | 2.601 | 21.664 | 0.68335 | 0.24511 | 0.6079 |
| 2183__domain_moe__s467 | gpqa_main_fresh | 36.574 | 8.462 | 7.786 | 0.60884 | 0.20870 | 0.5445 |
| 2183__uniform_experts__s467 | mmlu_near_fresh | 48.096 | 2.641 | 2.641 | 0.65655 | 0.23197 | 0.6625 |
| 2183__uniform_experts__s467 | mmlu_broad_fresh | 46.406 | 2.137 | 20.409 | 0.66570 | 0.23636 | 0.6694 |
| 2183__uniform_experts__s467 | gpqa_main_fresh | 30.311 | 2.199 | 5.463 | 0.59805 | 0.20379 | 0.4986 |
| 2183__domain_moe__s468 | mmlu_near_fresh | 41.581 | 3.873 | 3.873 | 0.69746 | 0.25214 | 0.5312 |
| 2183__domain_moe__s468 | mmlu_broad_fresh | 51.145 | 2.601 | 21.664 | 0.68335 | 0.24511 | 0.6079 |
| 2183__domain_moe__s468 | gpqa_main_fresh | 36.574 | 8.462 | 7.786 | 0.60884 | 0.20870 | 0.5445 |
| 2183__uniform_experts__s468 | mmlu_near_fresh | 48.096 | 2.641 | 2.641 | 0.65655 | 0.23197 | 0.6625 |
| 2183__uniform_experts__s468 | mmlu_broad_fresh | 46.406 | 2.137 | 20.409 | 0.66570 | 0.23636 | 0.6694 |
| 2183__uniform_experts__s468 | gpqa_main_fresh | 30.311 | 2.199 | 5.463 | 0.59805 | 0.20379 | 0.4986 |
| 2183__domain_moe__s469 | mmlu_near_fresh | 41.581 | 3.873 | 3.873 | 0.69746 | 0.25214 | 0.5312 |
| 2183__domain_moe__s469 | mmlu_broad_fresh | 51.145 | 2.601 | 21.664 | 0.68335 | 0.24511 | 0.6079 |
| 2183__domain_moe__s469 | gpqa_main_fresh | 36.574 | 8.462 | 7.786 | 0.60884 | 0.20870 | 0.5445 |
| 2183__uniform_experts__s469 | mmlu_near_fresh | 48.096 | 2.641 | 2.641 | 0.65655 | 0.23197 | 0.6625 |
| 2183__uniform_experts__s469 | mmlu_broad_fresh | 46.406 | 2.137 | 20.409 | 0.66570 | 0.23636 | 0.6694 |
| 2183__uniform_experts__s469 | gpqa_main_fresh | 30.311 | 2.199 | 5.463 | 0.59805 | 0.20379 | 0.4986 |
| 2183__source_rate | mmlu_near_fresh | 43.656 | 1.799 | 1.799 | 0.68967 | 0.24826 | 0.5000 |
| 2183__source_rate | mmlu_broad_fresh | 43.656 | 4.888 | 21.691 | 0.69755 | 0.25218 | 0.5000 |
| 2183__source_rate | gpqa_main_fresh | 43.656 | 15.543 | 14.791 | 0.64542 | 0.22625 | 0.5000 |
| 2183__source_subject_rate | mmlu_near_fresh | 43.656 | 1.799 | 1.799 | 0.68967 | 0.24826 | 0.5000 |
| 2183__source_subject_rate | mmlu_broad_fresh | 43.656 | 4.888 | 21.691 | 0.69755 | 0.25218 | 0.5000 |
| 2183__source_subject_rate | gpqa_main_fresh | 43.264 | 15.152 | 14.430 | 0.64173 | 0.22444 | 0.5725 |

Per-subject outcomes and errors for every fit are retained in `evaluate.json` under `all_metrics`. Frozen method selections are in `prepare.json`. Gate weights/expert forecast aggregates are in `predict.json`.

## Direct target sampling and measured costs

Direct sampling purchases target outcomes; it is a different label budget from source-only transfer. Estimates below use 5,000 uniform draws without replacement from each fixed subset, without selecting questions using the predictor.

| Subset | Target labels | MAE (pp) | RMSE (pp) |
|---|---:|---:|---:|
| mmlu_near_fresh | 16 | 8.103 | 10.091 |
| mmlu_near_fresh | 32 | 3.761 | 4.607 |
| mmlu_broad_fresh | 16 | 9.205 | 11.525 |
| mmlu_broad_fresh | 32 | 5.969 | 7.401 |
| mmlu_broad_fresh | 64 | 3.070 | 3.865 |
| gpqa_main_fresh | 16 | 8.835 | 10.881 |
| gpqa_main_fresh | 32 | 5.909 | 7.479 |
| gpqa_main_fresh | 64 | 3.899 | 4.894 |
| gpqa_main_fresh | 128 | 2.167 | 2.746 |

Prefill extraction stage: 13.00 s, including model loading; frozen-head prediction/replay: 4.27 s. MMLU generation: 45.84 s; GPQA generation: 39.37 s. Generation timers exclude model startup. Stage timers are not a matched deployment latency benchmark. Source label acquisition and historical fitting are prior costs that can be amortized over these new subsets.

| Subset | Reader prefill seconds | Reader prompt tokens |
|---|---:|---:|
| mmlu_near_fresh | 1.439 | 54830 |
| mmlu_broad_fresh | 2.951 | 114725 |
| gpqa_main_fresh | 1.745 | 62736 |

## Membership, implementation and integrity

Fresh subsets of existing benchmark families, not a fresh benchmark family or model checkpoint. GPQA Main excludes old Diamond and one high-lexical-overlap item; MMLU near is now physics-only and broad is business-heavy. Report subset scores, not full Main/Diamond/MMLU-Pro benchmark scores. Semantic nonoverlap and absence from solver pretraining are not established.

Identity screening started from the earlier globally audited MMLU pool and a new scan of project records/reservations and protected identity hashes. GPQA excludes all 198 previous Diamond Record IDs; one further GPQA and one remaining MMLU item were excluded by the predeclared lexical rule before outcomes. Every retained item was evaluated; no post-generation filtering or regrading.

The unavailable simple-evals Main CSV URL was replaced by the author archive at `56686c06f5e19865c153de0fdb11be3890014df7`, while retaining the unchanged simple-evals constructor, prompt and scorer at `652c89d0ca9df547706735883097e9537d40dc47`. Option permutations were generated on the complete 448-row Main list before restricting evaluation to the fixed fresh subset. MMLU uses author implementation `f418b116db00b065c2aea046518d8fcf74d39872` and the original exemplar-backoff, generation and returned second-save scoring, including random fallback.

All 27 recorded integrity checks passed. Parent forecast replay, frozen source/model/code hashes, input content, official token matching and score replay are checked. Preparation failures and fixes, all before new predictor features or answers, are described in `preparation_issues.json`.

Run `modal run confirm.py`; regenerate this aggregate-only report with `python report.py`. Raw data and model artifacts stay on Modal `/runs/cs467-moe-confirmation-20261129-v1`. The original protocol and source snapshots are retained there under `code`.


## Mechanism audit: hold expert weights fixed (November 30)

This is a post-hoc calculation from saved aggregate expert forecasts, not a new fit or prospective test. The uniform forecast for exactly the selected MoE experts is the mean of their three saved mean forecasts. Unlike the separately selected uniform-experts method, this comparison changes only routing.

| Source labels | Subset | Same experts, uniform AE | Learned gate AE |
|---|---|---:|---:|
| 128 | gpqa_main_fresh | 9.744 | 18.868 |
| 128 | mmlu_broad_fresh | 5.866 | 1.791 |
| 128 | mmlu_near_fresh | 0.270 | 3.505 |
| 128 | primary | 5.007 | 11.187 |
| 2183 | gpqa_main_fresh | 11.685 | 8.462 |
| 2183 | mmlu_broad_fresh | 4.028 | 2.601 |
| 2183 | mmlu_near_fresh | 0.678 | 3.873 |
| 2183 | primary | 6.182 | 6.168 |

For fixed expert weights, write b = mean(uniform forecast − outcome), and delta = mean(MoE forecast − uniform forecast). Then the exact squared score-error change is 2*b*delta + delta². Absolute score error improves under precisely the same sign condition. Full-budget routing lowers the GPQA estimate by 3.22 pp and the physics estimate by 3.20 pp. The former corrects overestimation; the latter increases underestimation. Primary AE is consequently 6.182 versus 6.168 pp. At 128 labels routing increases primary AE from 5.007 to 11.187 pp.

The learned gate is supervised to predict source subject (math/chemistry/engineering), not expert outcome-prediction reliability. Each expert is fitted on its subject only. A domain mixture is justified when the target task is covered by stable expert conditionals and routing probabilities transfer. New subjects and benchmark shifts make those assumptions substantive. These facts support examining partitioning and selection rather than inferring a capacity ceiling from the observed result.

The saved full-budget pooled dev-NLL minimum uses expert C_reference=1e-4 and gate C_reference=.001 (NLL .60859, dev subject MAE 5.495), while score selection uses 1e-5/.1 (NLL .63415, MAE 5.094). Logistic used equal-subject macro NLL; therefore this pooled-NLL minimum is not yet a matched selection control. No target results for a newly NLL-selected MoE are computed here.

**Predictions, not measured results:** with moderate confidence, symmetric source-dev NLL selection will improve the currently score-selected MoE, but stable superiority to the strongest pooled logistic across fresh domain mixtures is less likely. A shared pooled predictor with strongly regularized expert residuals should be more reliable than independent per-subject fits, especially at 128 labels. These hypotheses require matched selection and domain-held-out evaluation; no training or sweep has been launched.

Whole-subset accuracy of the NLL-selected logistic is real under the registered metric, but the GPQA subject biases are −6.77 pp (biology), +7.55 (chemistry), and −5.04 (physics). Their weighted cancellation contributes to the 0.90-pp whole-subset error. Different subject mixtures can therefore change its ranking.

Mechanism references: [Jacobs et al., adaptive mixtures of local experts](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf); [Ben-David et al., domain adaptation assumptions](https://link.springer.com/article/10.1007/s10994-009-5152-4). The score-bias identities above are direct algebra for our estimator, not claims that either reference proves these experimental conclusions.
