# Non-agentic code capability prediction

Frozen Qwen3-1.7B, November30,2026. Two success mechanisms are evaluated: predicting a short program’s output, and generating a function that passes the original MBPP+ tests. Agentic work is deferred.

**Main finding:** with the identical256 code-label budget, a single pooled logistic head has6.04pp primary score MAE, separate benchmark heads6.57, and a two-expert MoE6.53. Learned routing selects the appropriate suite expert on every audited input and assigns it about99.7% mean weight. The MoE therefore closely reproduces separate heads rather than adding a large gain. The per-suite support-rate estimate is more accurate for the primary score objective, at3.73pp.

**Prediction update:** knowledge-only transfer loses calibration as expected: full-budget LR-score/LR-NLL primary MAE9.38/16.23 and MoE-score/MoE-NLL 8.80/15.16, versus source-rate6.81. Thus source NLL selection is not universally better under a larger mechanism/policy shift. Code-supervised separate heads improve by9.65pp relative to the previously strongest knowledge LR-NLL, and the1-pp-or-smaller predicted MoE/separate gap is borne out (−0.042pp). The pooled head improves by0.53pp over separate heads on this fixed support. Its remaining score bias, especially on MBPP+, is the relevant downstream limitation.

The code-trained pooled head has query AUROC .749/.665 on CRUXEval/MBPP+, versus .619/.493 for knowledge LR-NLL. Its probability estimates now discriminate outcomes, while score MAE2.56/9.53 still exceeds the support-rate errors .78/6.69. This separates useful item-level signal from reliable aggregate calibration; it motivates estimator/calibration work before further architecture complexity. No additional sweep is run.

## Official scores and prediction populations

| Benchmark | Full correct / total | Full official score | Query correct / total | Query score |
|---|---:|---:|---:|---:|
| cruxeval_output | 276 / 800 | 34.500% | 231 / 672 | 34.375% |
| mbpp_plus | 190 / 378 | 50.265% | 120 / 250 | 48.000% |

All1178 original tasks were generated and scored with their fixed author protocols. Before features or outcomes, each benchmark was assigned96 training and32 development items; the remaining672 CRUXEval and250 MBPP+ items form the prediction queries. There were no exact or registered high-lexical matches to tracked historical tasks. Full official scores and held-out predictor errors use different populations and are kept explicit.

## Zero code labels: frozen knowledge-trained predictors

These predictors use prior math/chemistry/engineering outcomes:128=96+32 or2183=2015+168 source labels. All64 previous vectors were replayed, and new source-only forecasts were locked before generation. All original MLP fits are retained; reported errors average fits, not their forecasts. Cells show mean predicted percent / mean AE in percentage points.

Budget: 128 source labels.

| Method | CRUXEval predicted / AE | MBPP+ predicted / AE | Primary MAE |
|---|---:|---:|---:|
| logistic_score | 98.336% / 63.961 | 53.258% / 5.258 | 34.609 |
| logistic_nll | 49.836% / 15.461 | 38.724% / 9.276 | 12.369 |
| mlp_score | 99.736% / 65.361 | 46.964% / 10.614 | 37.987 |
| mlp_nll | 70.546% / 36.171 | 37.517% / 13.700 | 24.936 |
| domain_moe | 67.990% / 33.615 | 45.498% / 2.502 | 18.058 |
| domain_moe_nll | 47.803% / 13.428 | 40.244% / 7.756 | 10.592 |
| uniform_experts | 69.933% / 35.558 | 39.441% / 8.559 | 22.058 |
| uniform_experts_nll | 49.716% / 15.341 | 39.889% / 8.111 | 11.726 |
| domain_moe_score_uniform_same_experts | 69.933% / 35.558 | 39.441% / 8.559 | 22.058 |
| domain_moe_nll_uniform_same_experts | 49.716% / 15.341 | 39.889% / 8.111 | 11.726 |
| source_rate | 42.969% / 8.594 | 42.969% / 5.031 | 6.812 |
| source_subject_rate | 42.969% / 8.594 | 42.969% / 5.031 | 6.812 |

Budget: 2183 source labels.

| Method | CRUXEval predicted / AE | MBPP+ predicted / AE | Primary MAE |
|---|---:|---:|---:|
| logistic_score | 43.634% / 9.259 | 38.505% / 9.495 | 9.377 |
| logistic_nll | 46.732% / 12.357 | 27.899% / 20.101 | 16.229 |
| mlp_score | 56.911% / 22.536 | 20.046% / 27.954 | 25.245 |
| mlp_nll | 56.911% / 22.536 | 20.046% / 27.954 | 25.245 |
| domain_moe | 40.189% / 5.814 | 36.223% / 11.777 | 8.796 |
| domain_moe_nll | 52.046% / 17.671 | 35.357% / 12.643 | 15.157 |
| uniform_experts | 48.185% / 13.810 | 30.674% / 17.326 | 15.568 |
| uniform_experts_nll | 48.185% / 13.810 | 30.674% / 17.326 | 15.568 |
| domain_moe_score_uniform_same_experts | 44.598% / 10.223 | 39.603% / 8.397 | 9.310 |
| domain_moe_nll_uniform_same_experts | 48.185% / 13.810 | 30.674% / 17.326 | 15.568 |
| source_rate | 43.656% / 9.281 | 43.656% / 4.344 | 6.812 |
| source_subject_rate | 43.656% / 9.281 | 43.656% / 4.344 | 6.812 |

## Same code labels: independent heads or shared model?

All methods have the identical256 code outcomes:128 per benchmark. The train-only scaler is shared and fitted on192 training vectors. Regularization is selected using64 source-dev outcomes and NLL; the remaining922 labels are not read for fitting or selection.

Separate logistic dispatches to the head for the known benchmark. Pooled logistic uses one head. MoE fits two per-suite logistic experts and a feature-only gate, jointly selecting the expert/gate penalties using equal-suite dev NLL. The same-expert uniform control changes only the routing of those selected expert weights. Domain supervision is source suite identity; target suite identity is not fed into the gate.

| Method | CRUXEval predicted / AE | MBPP+ predicted / AE | Primary MAE |
|---|---:|---:|---:|
| separate_logistic | 36.821% / 2.446 | 58.702% / 10.702 | 6.574 |
| pooled_logistic | 36.933% / 2.558 | 57.532% / 9.532 | 6.045 |
| domain_moe | 36.874% / 2.499 | 58.565% / 10.565 | 6.532 |
| uniform_same_experts | 45.639% / 11.264 | 35.146% / 12.854 | 12.059 |
| support_rate | 35.156% / 0.781 | 54.688% / 6.688 | 3.734 |
| pooled_support_rate | 44.922% / 10.547 | 44.922% / 3.078 | 6.812 |

Primary MAE is the equal-suite mean of whole-query score errors. The knowledge-only and code-label arms have different supervision budgets; only the latter architecture-sharing comparison matches all code labels. Code fitting is deterministic with one fixed support split.

### Source-dev choices and diagnostics

```json
{
  "pooled": {
    "c": 0.0001,
    "dev_nll": 0.61697446878477,
    "dev_score_mae": 5.015479098778256
  },
  "separate": {
    "cruxeval_output": {
      "c": 0.0001,
      "dev_nll": 0.5350099693118981,
      "dev_score_mae": 2.7963991163591215
    },
    "mbpp_plus": {
      "c": 0.0001,
      "dev_nll": 0.6810121997868377,
      "dev_score_mae": 9.336249134741637
    }
  },
  "moe": {
    "c": 0.0001,
    "gate_c": 0.001,
    "dev_nll": 0.6078985332335403,
    "dev_score_mae": 6.013060867741274
  }
}
```

Gate diagnostics (mean weights and routing accuracy; predictions do not use the query labels):

```json
{
  "cruxeval_output": {
    "mean_gate": [
      0.9972425371545838,
      0.002757462845416239
    ],
    "route_accuracy": 1.0,
    "mean_expert_forecasts": [
      0.366666067117057,
      0.5427315893414839
    ]
  },
  "mbpp_plus": {
    "mean_gate": [
      0.002952699267355502,
      0.9970473007326445
    ],
    "route_accuracy": 1.0,
    "mean_expert_forecasts": [
      0.11631160362706466,
      0.5813289645706737
    ]
  }
}
```

Train/dev probability and score metrics for all code arms are retained in `fit_code.json`; individual fit/query suite metrics, secondary full-suite source-only forecasts, NLL/Brier/AUROC are retained in `evaluate.json`.

## Paired differences

2,000 paired question resamples within suite, conditional on the fixed support and fitted models. Every CRUX code family is unique in this audited population. Negative favors the first method. Intervals do not include variability across alternative source support draws.

| Contrast | Unit | AE difference | 95% interval |
|---|---|---:|---:|
| moe_minus_separate | primary | -0.042 | [-0.096, -0.038] |
| moe_minus_separate | cruxeval_output | +0.053 | [-0.054, +0.059] |
| moe_minus_separate | mbpp_plus | -0.137 | [-0.141, -0.133] |
| pooled_minus_separate | primary | -0.529 | [-0.840, -0.225] |
| pooled_minus_separate | cruxeval_output | +0.112 | [-0.278, +0.490] |
| pooled_minus_separate | mbpp_plus | -1.170 | [-1.626, -0.706] |
| moe_minus_uniform_same | primary | -5.527 | [-11.446, +0.574] |
| moe_minus_uniform_same | cruxeval_output | -8.765 | [-9.384, -7.053] |
| moe_minus_uniform_same | mbpp_plus | -2.290 | [-14.138, +9.661] |
| separate_minus_support_rate | primary | +2.840 | [+0.766, +3.532] |
| separate_minus_support_rate | cruxeval_output | +1.665 | [-2.284, +2.640] |
| separate_minus_support_rate | mbpp_plus | +4.015 | [+2.729, +5.088] |
| separate_minus_source_lr | primary | -9.655 | [-15.610, -3.530] |
| separate_minus_source_lr | cruxeval_output | -9.911 | [-11.140, -8.050] |
| separate_minus_source_lr | mbpp_plus | -9.399 | [-21.473, +2.775] |

## Prediction versus observation

Saved transfer prediction: Moderate confidence zero-code-label predictions will show larger calibration/score errors than on the recent knowledge batch; magnitude and sign are uncertain. Do not predict a nonlinear win from shift alone.

Saved adaptation prediction: Moderate confidence128 labels per code suite will improve average score error over knowledge-only transfer. A code support-rate constant may capture much of the gain; compare it explicitly.

Saved sharing prediction: Low confidence that learned two-expert routing improves by more than1pp primary MAE over separately fitted logistic heads; expect approximate parity when the gate is accurate. A pooled logistic can win if success cues are shared. Record adverse suites and seed variability.

Measured contrast summary:

```json
{
  "moe_minus_separate": {
    "delta_pp": -0.04214323396870867,
    "ci95": [
      -0.09604932759041485,
      -0.03819827051236235
    ],
    "interpretation": "Paired question bootstrap conditional on source pool and three fitted seeds; not across-benchmark or training-population uncertainty."
  },
  "pooled_minus_separate": {
    "delta_pp": -0.5292593833060799,
    "ci95": [
      -0.8404890525917439,
      -0.22461945459974003
    ],
    "interpretation": "Paired question bootstrap conditional on source pool and three fitted seeds; not across-benchmark or training-population uncertainty."
  },
  "adaptation_minus_transfer": {
    "delta_pp": -9.654952829324774,
    "ci95": [
      -15.609960918050017,
      -3.5299310462319453
    ],
    "interpretation": "Paired question bootstrap conditional on source pool and three fitted seeds; not across-benchmark or training-population uncertainty."
  }
}
```

## Direct target sampling and costs

Direct sampling purchases target-query outcomes in addition to any source labels; this comparator uses5000 uniform draws without replacement.

| Suite | Target labels | MAE (pp) | RMSE (pp) |
|---|---:|---:|---:|
| cruxeval_output | 16 | 9.411 | 11.615 |
| cruxeval_output | 32 | 6.494 | 8.180 |
| cruxeval_output | 64 | 4.463 | 5.648 |
| cruxeval_output | 128 | 3.018 | 3.782 |
| mbpp_plus | 16 | 9.822 | 12.184 |
| mbpp_plus | 32 | 6.707 | 8.327 |
| mbpp_plus | 64 | 4.316 | 5.407 |
| mbpp_plus | 128 | 2.484 | 3.083 |

Feature extraction stage 11.47s, frozen prediction/replay 7.99s, generation 46.64s, official grading not recorded: the post-grading schema exception interrupted the timer, new head fitting/prediction 1.23s. Extraction includes model startup; generation timers exclude startup. These component measurements do not constitute a matched end-to-end deployment speed ratio. The256 code support labels and historical knowledge labels remain offline acquisition costs.

## Official implementations and integrity

[CRUXEval](https://github.com/facebookresearch/cruxeval/tree/190faf16d175b5847b0af05d937872b1fb395942): unchanged direct output prompt, total context+generation cap2048, greedy one sample, original stop/parser and3sec execution scorer. [EvalPlus0.3.1](https://github.com/evalplus/evalplus/tree/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2): MBPP+v0.2.0, original instruction/assistant prefix,768 new tokens, greedy, Qwen non-thinking chat, original stop/sanitize and full base+plus tests. Dataset/code revisions and hashes were fixed before outcomes.

The reader retains complete task content and assistant prefix using the previously established aligned suffix; native solver controls are kept in the solver input. Actual per-item generation budgets enter the existing policy covariates. This tests the existing frozen predictor outside its knowledge-source policy conditions.

All12 recorded final checks pass. Code/model/data hashes, source anchors, full prompt/token matching, old64-vector replay, pre-generation source forecast lock and support-only adaptation are checked. Program execution exposes only the new work volume. No post-outcome task removal, prompt change or regrading is used.

Preparation issues before registration are retained in `preparation_issues.json`. The post-grading EvalPlus0.3.1 aggregation schema correction is recorded in `implementation_amendment.json` and `resume_code.py`; all original scores are retained and neither grader is rerun. Frozen code snapshots, raw tasks, programs, features, labels and model files remain on Modal volume `cs467-nonagentic-code-20261130` at `/work/nonagentic_code`. The original stages are in `run_code.py`; finish their retained grading results with `modal run resume_code.py`. render this aggregate-only report with `python report.py`.
