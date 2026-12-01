# Fresh 1.7B score-transfer confirmation

Completed November 28, 2026. [Registered protocol](protocol.json), [preflight](preflight.json), [locked aggregate results](results.json).

The original prospective results below are preserved. The subsequent authorized [unified-reader repair](#unified-predictor-readout-repair-regression) has its own before/after comparisons and unchanged official outcomes.

## Findings and belief update

At 2,183 source labels, score-selected logistic improves primary score MAE from 21.70 to 13.45 pp versus its matched NLL-selected head (difference −8.25 pp, conditional 95% interval [−8.77, −7.34]). The two selection rules choose the same full-budget MLP, with 26.90 pp MAE. MLP therefore increases primary error by 13.45 pp relative to score-selected logistic ([11.93, 14.76]); the registered MLP improvement did not replicate.

Source-rate transfer has 10.38 pp primary MAE at the full budget. On MMLU near, its error is 5.39 pp versus 5.26 for score-selected logistic and 9.33 for MLP. On GPQA, the official score is 28.28%; logistic predicts 49.92% and MLP 72.75%. The 128-label score-selected heads predict roughly 99.5–99.9% on GPQA. On the registered secondary broad MMLU suite, MLP reduces error to 9.78 pp versus logistic 15.15 and source rate 16.84. Preserve this heterogeneous pattern rather than selecting target suites after the result.

The experiment supports evaluating by score error: score-based selection can improve it even when source-dev NLL worsens. It also shows that source-only score selection is not consistently transferable: at 128 labels it worsens primary error for both heads. The low-confidence forecast of a 1 pp MLP benefit is revised downward; few source labels did not provide precise cross-benchmark scores with these heads. Keep source-label reuse as the research question, and treat target-suite transfer as the property to establish.

A subsequent, unrun method-selection change would use held-out source subjects to model the intended transfer at development time, while reserving a new untouched target for confirmation. These evaluated questions are now observed evidence and cannot be reused as a fresh confirmation. No new head, prompt change, target calibration or parameter sweep was used to rescue the result.

## Question and registered comparison

Can outcomes from one fixed checkpoint on source mathematics, chemistry and engineering support score estimates on related, unmeasured tasks? The unchanged Qwen3-1.7B solver supplies its last-token, final-normalized prefill state. Only a logistic or 256-unit MLP head is fitted. Source labels include development labels; target outcomes are used only for final evaluation. All predictions were locked before any fresh full answer was generated.

The primary metric is the equal mean of whole-suite absolute score errors on MMLU near and GPQA-Diamond, averaged over three fits. It is not subject MAE or the error of an ensemble. The primary budget is 2,183 source outcomes; 128 outcomes is the registered few-label comparison. Both selection rules use the same BCE training trajectories and source-only development data. Score selection minimizes equal-source-subject MAE; NLL selection minimizes macro NLL.

The pre-run prediction was a low-confidence improvement of roughly 1 pp for score-selected MLP over score-selected logistic at the full budget. GPQA and the 128-label setting were explicitly uncertain.

## Whole-suite score errors

All error columns are percentage points; lower is better. All registered methods and suites are shown.

| Source labels | Method / selection | Primary MAE | MMLU near | GPQA Diamond | MMLU broad | Covered 9 |
|---:|---|---:|---:|---:|---:|---:|
| 128 | source_rate | 9.697 | 4.708 | 14.686 | 17.531 | 9.635 |
| 128 | source_subject_rate | 9.983 | 4.708 | 15.258 | 17.531 | 13.732 |
| 128 | logistic_nll | 18.853 | 5.746 | 31.960 | 15.061 | 9.687 |
| 128 | logistic_score | 42.921 | 14.579 | 71.262 | 13.055 | 0.794 |
| 128 | mlp_nll | 30.174 | 9.203 | 51.146 | 5.384 | 16.927 |
| 128 | mlp_score | 43.985 | 16.335 | 71.635 | 8.252 | 6.619 |
| 2183 | source_rate | 10.384 | 5.395 | 15.373 | 16.844 | 10.322 |
| 2183 | source_subject_rate | 10.129 | 5.395 | 14.864 | 16.844 | 15.647 |
| 2183 | logistic_nll | 21.702 | 7.058 | 36.345 | 13.971 | 9.054 |
| 2183 | logistic_score | 13.450 | 5.262 | 21.638 | 15.154 | 11.443 |
| 2183 | mlp_nll | 26.899 | 9.331 | 44.467 | 9.784 | 5.623 |
| 2183 | mlp_score | 26.899 | 9.331 | 44.467 | 9.784 | 5.623 |

## Actual and predicted scores

Predicted scores below are means across the three fitted heads, for readability. The error table above averages each fit’s error separately.

| Suite | Questions | Actual % | 128 logistic % | 128 MLP % | 2183 logistic % | 2183 MLP % |
|---|---:|---:|---:|---:|---:|---:|
| mmlu_near | 230 | 38.261 | 52.840 | 54.596 | 43.522 | 47.592 |
| gpqa_diamond | 198 | 28.283 | 99.545 | 99.918 | 49.920 | 72.750 |
| mmlu_broad | 200 | 60.500 | 47.445 | 52.248 | 45.346 | 50.716 |
| mmlu_covered_tiny | 9 | 33.333 | 34.127 | 26.715 | 44.776 | 38.956 |

## Paired comparisons and fitting variability

Differences are first minus second in primary MAE. Intervals resample questions within each fixed suite and subject, conditional on the fixed source set and fitted models. They do not measure variation across unseen benchmarks or newly sampled source sets.

| Source labels | Contrast | Difference pp | Conditional 95% interval |
|---:|---|---:|---|
| 128 | mlp_score − logistic_score | +1.064 | [+0.465, +1.640] |
| 128 | mlp_score − mlp_nll | +13.811 | [+12.150, +15.386] |
| 128 | logistic_score − logistic_nll | +24.068 | [+22.313, +25.682] |
| 128 | mlp_score − source_rate | +34.288 | [+31.943, +36.234] |
| 128 | logistic_score − source_rate | +33.224 | [+31.109, +35.021] |
| 2183 | mlp_score − logistic_score | +13.449 | [+11.928, +14.759] |
| 2183 | mlp_score − mlp_nll | +0.000 | [+0.000, +0.000] |
| 2183 | logistic_score − logistic_nll | -8.252 | [-8.775, -7.340] |
| 2183 | mlp_score − source_rate | +16.515 | [+14.820, +17.978] |
| 2183 | logistic_score − source_rate | +3.066 | [+2.882, +3.248] |

| Source labels | Method | Primary errors by fitting seed (pp) |
|---:|---|---|
| 128 | logistic_nll | 18.853, 18.853, 18.853 |
| 128 | logistic_score | 42.921, 42.921, 42.921 |
| 128 | mlp_nll | 31.768, 33.671, 25.085 |
| 128 | mlp_score | 44.592, 44.534, 42.828 |
| 2183 | logistic_nll | 21.702, 21.702, 21.702 |
| 2183 | logistic_score | 13.450, 13.450, 13.450 |
| 2183 | mlp_nll | 25.993, 25.405, 29.298 |
| 2183 | mlp_score | 25.993, 25.405, 29.298 |

Logistic is deterministic here: its repeated entries are the same fitted head, not three independent fits. MLP uses three initialization/data-order seeds on identical source identities. Source-subset sampling variability is not estimated in this run.

## Source-only selection

| Source labels | Head | Rule | C reference / weight decay | Epoch | Dev subject MAE pp | Dev macro NLL |
|---:|---|---|---:|---:|---:|---:|
| 128 | logistic | score | 0.001 | — | 6.293 | 0.86544 |
| 128 | logistic | nll | 1e-05 | — | 8.866 | 0.65485 |
| 128 | mlp | score | 0.1 | 8 | 7.781 | 0.96020 |
| 128 | mlp | nll | 0.1 | 1 | 10.295 | 0.68782 |
| 2183 | logistic | score | 1e-05 | — | 4.997 | 0.64456 |
| 2183 | logistic | nll | 0.0001 | — | 5.113 | 0.61268 |
| 2183 | mlp | score | 0.1 | 1 | 6.972 | 0.64497 |
| 2183 | mlp | nll | 0.1 | 1 | 6.972 | 0.64497 |

Full budget: 2,015 train + 168 dev. Few-label budget: 96 train + 32 dev. The source empirical-rate comparator uses all paid train and dev outcomes. The subject-rate comparator additionally uses subject identity where a matching source subject exists, and otherwise uses the source overall rate. Neural/logistic heads receive no subject ID.

## Subject-score and probability diagnostics

| Source labels | Method | Suite | Subject MAE pp | NLL | Brier |
|---:|---|---|---:|---:|---:|
| 128 | source_rate | mmlu_near | 11.847 | 0.66990 | 0.23844 |
| 128 | source_rate | gpqa_diamond | 15.130 | 0.64165 | 0.22440 |
| 128 | source_rate | mmlu_broad | 21.253 | 0.73286 | 0.26971 |
| 128 | source_rate | mmlu_covered_tiny | 30.990 | 0.65595 | 0.23151 |
| 128 | source_subject_rate | mmlu_near | 11.847 | 0.66990 | 0.23844 |
| 128 | source_subject_rate | gpqa_diamond | 15.535 | 0.64578 | 0.22644 |
| 128 | source_subject_rate | mmlu_broad | 21.253 | 0.73286 | 0.26971 |
| 128 | source_subject_rate | mmlu_covered_tiny | 26.375 | 0.61518 | 0.21229 |
| 128 | logistic_nll | mmlu_near | 10.052 | 0.64788 | 0.22760 |
| 128 | logistic_nll | gpqa_diamond | 32.682 | 0.80795 | 0.30628 |
| 128 | logistic_nll | mmlu_broad | 18.678 | 0.70182 | 0.25433 |
| 128 | logistic_nll | mmlu_covered_tiny | 25.017 | 0.61874 | 0.21415 |
| 128 | logistic_score | mmlu_near | 8.043 | 0.79020 | 0.26603 |
| 128 | logistic_score | gpqa_diamond | 71.773 | 4.31028 | 0.71053 |
| 128 | logistic_score | mmlu_broad | 16.179 | 0.76738 | 0.27589 |
| 128 | logistic_score | mmlu_covered_tiny | 11.988 | 0.77950 | 0.28448 |
| 128 | mlp_nll | mmlu_near | 11.314 | 0.65830 | 0.23307 |
| 128 | mlp_nll | gpqa_diamond | 52.391 | 1.24637 | 0.47072 |
| 128 | mlp_nll | mmlu_broad | 11.595 | 0.65850 | 0.23316 |
| 128 | mlp_nll | mmlu_covered_tiny | 24.896 | 0.64593 | 0.23050 |
| 128 | mlp_score | mmlu_near | 10.562 | 0.90926 | 0.28832 |
| 128 | mlp_score | gpqa_diamond | 72.086 | 5.76908 | 0.71596 |
| 128 | mlp_score | mmlu_broad | 15.925 | 0.77814 | 0.27628 |
| 128 | mlp_score | mmlu_covered_tiny | 12.657 | 0.91310 | 0.31040 |
| 2183 | source_rate | mmlu_near | 12.076 | 0.67131 | 0.23913 |
| 2183 | source_rate | gpqa_diamond | 15.816 | 0.64585 | 0.22647 |
| 2183 | source_rate | mmlu_broad | 20.567 | 0.72805 | 0.26735 |
| 2183 | source_rate | mmlu_covered_tiny | 31.219 | 0.65874 | 0.23288 |
| 2183 | source_subject_rate | mmlu_near | 12.076 | 0.67131 | 0.23913 |
| 2183 | source_subject_rate | gpqa_diamond | 15.455 | 0.64226 | 0.22471 |
| 2183 | source_subject_rate | mmlu_broad | 20.567 | 0.72805 | 0.26735 |
| 2183 | source_subject_rate | mmlu_covered_tiny | 27.427 | 0.62243 | 0.21551 |
| 2183 | logistic_nll | mmlu_near | 10.107 | 0.63424 | 0.22132 |
| 2183 | logistic_nll | gpqa_diamond | 36.153 | 0.87680 | 0.33714 |
| 2183 | logistic_nll | mmlu_broad | 19.304 | 0.69251 | 0.24995 |
| 2183 | logistic_nll | mmlu_covered_tiny | 20.961 | 0.55850 | 0.18563 |
| 2183 | logistic_score | mmlu_near | 11.180 | 0.65791 | 0.23254 |
| 2183 | logistic_score | gpqa_diamond | 22.066 | 0.69279 | 0.24982 |
| 2183 | logistic_score | mmlu_broad | 19.192 | 0.70924 | 0.25803 |
| 2183 | logistic_score | mmlu_covered_tiny | 26.819 | 0.62483 | 0.21640 |
| 2183 | mlp_nll | mmlu_near | 7.391 | 0.66494 | 0.23336 |
| 2183 | mlp_nll | gpqa_diamond | 44.037 | 1.11909 | 0.42049 |
| 2183 | mlp_nll | mmlu_broad | 22.851 | 0.68415 | 0.24745 |
| 2183 | mlp_nll | mmlu_covered_tiny | 16.127 | 0.50124 | 0.16327 |
| 2183 | mlp_score | mmlu_near | 7.391 | 0.66494 | 0.23336 |
| 2183 | mlp_score | gpqa_diamond | 44.037 | 1.11909 | 0.42049 |
| 2183 | mlp_score | mmlu_broad | 22.851 | 0.68415 | 0.24745 |
| 2183 | mlp_score | mmlu_covered_tiny | 16.127 | 0.50124 | 0.16327 |

Per-subject counts, actual scores, predicted scores and seed-specific metrics are preserved in `results.json → all_metrics`.

## Direct target sampling

This is a separate strategy that buys target labels, with zero source labels. Each entry is 5,000 uniform draws without replacement from the fixed evaluated suite. It measures error against that finite suite’s recorded score, not uncertainty for a wider population. The predictor instead purchases source labels once and uses zero target outcomes.

| Target suite | Target labels | Sampling MAE pp | Sampling RMSE pp |
|---|---:|---:|---:|
| gpqa_diamond | 16 | 8.856 | 10.936 |
| gpqa_diamond | 32 | 5.785 | 7.321 |
| gpqa_diamond | 64 | 3.732 | 4.678 |
| gpqa_diamond | 128 | 1.914 | 2.395 |
| mmlu_broad | 16 | 9.434 | 11.715 |
| mmlu_broad | 32 | 6.484 | 8.062 |
| mmlu_broad | 64 | 4.028 | 5.017 |
| mmlu_broad | 128 | 2.112 | 2.622 |
| mmlu_near | 16 | 9.323 | 11.712 |
| mmlu_near | 32 | 6.380 | 7.945 |
| mmlu_near | 64 | 4.134 | 5.177 |
| mmlu_near | 128 | 2.287 | 2.868 |

## Measured computation

All candidate fitting across both budgets took 22.37 s on one A100-80GB, using cached source features. Source answer acquisition and feature extraction are reused historical costs, not included in that fit timer.

| Target suite | Questions | HF prefill + feature export seconds | Prompt tokens |
|---|---:|---:|---:|
| gpqa_diamond | 198 | 1.782 | 53628 |
| mmlu_broad | 200 | 5.791 | 228335 |
| mmlu_covered_tiny | 9 | 0.467 | 15255 |
| mmlu_near | 230 | 7.477 | 295667 |

HF extraction stage including model loading: 22.16 s. CPU prediction stage including loading all heads and producing all 28 vectors: 13.14 s. That is not a per-head latency benchmark.

vLLM full MMLU generation: 91.07 s, 124,160 generated tokens for 439 answers. GPQA: 38.89 s and 142,111 generated tokens for 198 answers. GPQA reference-evaluator replay took 4.27 s including dataset loading. Generation timers exclude model startup. HF and vLLM use different batching/runtime paths; these measured components do not establish a matched end-to-end speedup. Head training and source labeling can be amortized over additional target suites; a new checkpoint requires accounting for its own source outcomes.

## Post-result feature audit

The separate [read-only audit](transfer_diagnostic.json) recomputes the selected logistic predictions exactly and verifies that final prediction and outcome hashes are unchanged. Three cached/live source anchors have cosine similarities above 0.99990. These checks found no feature-index or head-computation mismatch.

Using the full-budget train-only scaler, the RMS of the target mean feature vector is 0.075 for source dev, 0.380 for MMLU near and 3.498 for GPQA, in per-coordinate source standard-deviation units. GPQA has 514 of 2,048 coordinates whose mean lies more than three source standard deviations from the source mean. At 128 labels, all three score-selected MLPs give every GPQA question a probability above 95%. This describes a large representation and forecast shift; it does not isolate the contributions of prompt format, question difficulty and domain. Semantic relatedness alone did not ensure transfer of this readout.

This audit was specified after seeing the result and changed no fitted model or official score. Its first CPU worker failed to import the runner; adding the mounted code path resolved initialization, and the retry completed. The frozen experimental code was unchanged.

## Protocol and integrity

MMLU uses the unchanged author 5-shot CoT prompt, exemplar backoff, greedy generation, 2,048 new-token budget, 4,096 context and `Question:` stop. The author’s returned second-save score, including seeded random fallback, is retained and replayed exactly. These are sampled MMLU subset scores, not full MMLU-Pro benchmark scores.

GPQA uses the full 198-item Diamond reference CSV and unchanged simple-evals prompt, option permutations and regex scorer at pinned revision `652c89d0ca9df547706735883097e9537d40dc47`. The declared sampler is native Qwen non-thinking user chat, no added system message, greedy generation, 2,048 new tokens and 8,192 context, with one repeat. It is not a claim of equivalence to published stochastic or multi-repeat model scores.

All 637 question identities are unused in tracked project experiments after exact and predeclared lexical screening. The full Diamond set was preserved. No target outcomes changed selection, membership, prompts or grading. Covered-domain freshness leaves nine questions, so that column is descriptive. MMLU near has 200 physics, 21 biology and 9 computer-science questions; its whole-suite score is physics-heavy. GPQA adds a benchmark, prompt and difficulty shift to subject transfer.

All 17 recorded integrity checks passed. The four local unit tests cover score/NLL selection, error versus ensembling, suite versus subject error, and source subset identity rules.

Raw examples, answers, features, weights and prediction vectors remain in Modal `/runs/cs467-score-confirmation-20261128-v1`. Only code, configuration, hashes and aggregates are local. This is a fixed-checkpoint transfer study; checkpoint-ranking validation is a separate experiment.

Reproduce the frozen pipeline with `modal run runner.py`; regenerate this document from the exported aggregates with `python build_report.py`.

## Why GPQA is overestimated: targeted diagnosis

This follow-up was requested after the score results were discussed. [Diagnostic protocol](debug_protocol.json), [geometry and head analysis](debug_geometry.json), [paired format probes](debug_format_probe.json). No model was fitted, no new answer was generated, and the original forecast/outcome arrays and official scores were unchanged.

**Finding:** the user’s proposed familiar-success-neighborhood explanation is not supported by the measured distances and neighbor outcomes. A concrete sensitivity mechanism is supported: the same source text, moved from the raw completion prompt to the GPQA-style Qwen chat template, changes the 128-label MLP mean forecast from 43.77% to 96.73%. Appending the source answer prefix after that chat template brings it to 47.60%. The corresponding logistic values are 43.71%, 95.75%, and 45.80%. No question, option, or example answer changes in this pair.

On the full GPQA set, the full-budget MLP produces 72.75% with the original chat input, 36.95% after adding the source answer prefix to that chat input, and 22.80% on raw official user text followed by the prefix. Full-budget logistic gives 49.92%, 43.43%, and 38.01%, respectively. These outputs establish strong wrapper/endpoint sensitivity while preserving question content; they are not fresh method-selection or official-score gains.

**Belief update:** the format-sensitivity prediction was borne out, with particularly large effects for the 128-label heads. Treating final-token states from these different prompt structures as directly interchangeable is a weak assumption in the current design. The few-label fit also overfits source outcomes and extrapolates strongly along its learned success direction. Changing the endpoint does not establish accurate transfer by itself: demonstrations, instructions, difficulty and domain still differ. The next discriminating repair is a consistent predictor readout/input treatment across formats, with original solver evaluation untouched and confirmation on unobserved tasks. That repair has not been trained or validated here.

### Are these close to successful training cases?

Nearest neighbors are measured against the corresponding training subset, never dev or query labels. Standardized Euclidean distances below are divided by sqrt(2048); raw cosine distance is 1 minus cosine similarity. Distances should be compared within a metric.

| Source labels | Queries | Mean closest cosine distance | Mean closest standardized distance | Success fraction in closest 20, cosine | Success fraction in closest 20, standardized |
|---:|---|---:|---:|---:|---:|
| 128 | source_dev | 0.0358 | 1.0053 | 32.66% | 30.16% |
| 128 | mmlu_near | 0.0563 | 1.2073 | 25.57% | 23.37% |
| 128 | gpqa_diamond | 1.0481 | 3.9830 | 29.90% | 38.66% |
| 2183 | source_dev | 0.0207 | 0.7065 | 39.82% | 38.81% |
| 2183 | mmlu_near | 0.0417 | 1.0091 | 36.48% | 33.89% |
| 2183 | gpqa_diamond | 1.0405 | 3.6874 | 27.98% | 40.68% |

Source training success rates are 43.75% (96 training examples) and 44.07% (2,015). GPQA is much farther from source examples under both metrics, and its neighbors are not enriched for successful cases relative to those rates. Its mean vector is slightly closer to the successful than the failed class centroid, but both distances are large. The evidence favors extrapolation far outside the source cloud over a familiar success neighborhood.

### What does the learned head do there?

| Source labels | Head, score-selected | Train AUROC | Dev AUROC | GPQA AUROC | GPQA prediction on correct answers | GPQA prediction on wrong answers |
|---:|---|---:|---:|---:|---:|---:|
| 128 | logistic_score | 1.000 | 0.615 | 0.477 | 99.58% | 99.53% |
| 128 | mlp_score | 1.000 | 0.606 | 0.474 | 99.92% | 99.92% |
| 2183 | logistic_score | 0.685 | 0.703 | 0.503 | 49.94% | 49.91% |
| 2183 | mlp_score | 0.799 | 0.694 | 0.482 | 72.22% | 72.96% |

At 128 labels, score-selected heads separate all 96 training outcomes, but their GPQA scores do not discriminate successful from failed answers. The logistic weight norm is 0.600 under score selection versus 0.0445 under NLL selection. Its GPQA mean-logit decomposition is −0.411 at the source mean plus +6.403 from the GPQA mean feature shift, yielding +5.992. This exactly describes a large displacement along the learned success direction; it does not require proximity to any successful training example.

The smallest-source-scale quartile contributes −1.333 to that +6.403 shift; the largest-scale quartile contributes +4.831. Thus a simple account in which tiny source standard deviations alone inflate positive logits is not supported by this decomposition. At full budget, stronger selected regularization gives a much smaller logistic shift: −0.241 + 0.237 = −0.003, corresponding to forecasts near 50%.

### Same question content, changed wrapper or readout suffix

All 198 GPQA inputs and 96 fixed source training inputs are paired within their respective families. The source sample is the original outcome-blind 96-example training subset. `answer_prefix` appends `Answer: Let's think step by step.` after a newline. Source original prompts already end in this text. Chat wrappers use the same Qwen non-thinking template as the original GPQA run. Body text, options and demonstrations are preserved within each family.

**These columns are frozen-head outputs under custom prefill interventions, not improved official benchmark scores.** Answers under the changed prompts were not generated.

| Source labels | Input variant | Logistic, score selection % | Logistic, NLL selection % | MLP, score selection % | MLP, NLL selection % |
|---:|---|---:|---:|---:|---:|
| 128 | gpqa_original_chat | 99.55 | 60.24 | 99.92 | 79.43 |
| 128 | gpqa_raw_user_text | 67.59 | 44.77 | 59.15 | 46.10 |
| 128 | gpqa_raw_plus_answer_prefix | 40.79 | 37.72 | 38.76 | 36.22 |
| 128 | gpqa_chat_plus_answer_prefix | 66.57 | 47.55 | 74.08 | 53.56 |
| 128 | source_original_raw | 43.71 | 43.74 | 43.77 | 48.32 |
| 128 | source_chat_wrapped | 95.75 | 55.34 | 96.73 | 62.26 |
| 128 | source_chat_plus_answer_prefix | 45.80 | 46.36 | 47.60 | 47.47 |
| 2183 | gpqa_original_chat | 49.92 | 64.63 | 72.75 | 72.75 |
| 2183 | gpqa_raw_user_text | 45.37 | 48.44 | 60.26 | 60.26 |
| 2183 | gpqa_raw_plus_answer_prefix | 38.01 | 27.00 | 22.80 | 22.80 |
| 2183 | gpqa_chat_plus_answer_prefix | 43.43 | 42.71 | 36.95 | 36.95 |
| 2183 | source_original_raw | 44.16 | 44.69 | 45.85 | 45.85 |
| 2183 | source_chat_wrapped | 47.34 | 58.82 | 54.30 | 54.30 |
| 2183 | source_chat_plus_answer_prefix | 43.57 | 49.40 | 42.62 | 42.62 |

### Mean-shift sensitivity and outcome audit

A second custom probe removes each target suite’s mean standardized feature vector while keeping its per-question residuals. This uses unlabeled target features, and is reported as a sensitivity analysis, without selecting or validating a new estimator.

| Source labels | Head, score-selected | Original GPQA prediction % | Mean-shift removed % |
|---:|---|---:|---:|
| 128 | logistic_score | 99.55 | 41.73 |
| 128 | mlp_score | 99.92 | 46.79 |
| 2183 | logistic_score | 49.92 | 44.02 |
| 2183 | mlp_score | 72.75 | 46.32 |

Of 198 original GPQA responses, the unchanged official regex extracts an answer for 182: 56 correct and 126 wrong. Sixteen are unparsed, including 11 that reach the generation limit. Their original official zeros are retained. The large gap therefore also exists among responses with a successfully extracted answer; no alternative scoring was applied.

All saved heads’ predictions were recomputed. Live extraction of unchanged source/GPQA prompts agrees with their cached representations; exact per-anchor similarity checks and all per-seed paired forecast changes are in the aggregate JSON. The prefill diagnostic took 32.67 s including loading and head evaluation, on one A100-80GB. New arrays remain under the original Modal run’s `overestimation_debug` directory.

## Unified predictor readout: repair regression

[Fixed repair protocol](aligned_readout_protocol.json), [implementation](alignment_core.py), [aggregate results](alignment_results.json). The user authorized a common predictor format while retaining the solver’s official answering protocol. This follow-up uses already observed questions and a diagnosis-informed repair; it is regression evidence, not a new independent confirmation.

**Observed outcome:** at the full source budget, GPQA’s official score remains 28.28%. The score-selected logistic forecast changes from 49.92% to 38.01%, reducing its absolute score error from 21.64 to 9.73 pp. The score-selected MLP changes from 72.75% to 22.80%, reducing error from 44.47 to 5.48 pp and changing overestimation into underestimation. All 439 MMLU per-question forecasts, for every method and seed, remain exactly unchanged.

The equal-suite primary error on MMLU near and GPQA falls from 13.45 to 7.49 pp for logistic and 26.90 to 7.41 for MLP. MLP-minus-logistic is −0.09 pp with a conditional paired interval [−4.86, +6.25]; this comparison does not separate the two heads clearly. The unchanged source-rate comparator has 10.38 pp primary error. At 128 source labels, GPQA forecasts drop from roughly 100% to 40.79% (logistic) and 38.76% (MLP), but primary errors remain 13.54 and 13.41 pp versus 9.70 for source rate.

### What is normalized, and what is retained?

For raw completion input, retain the complete prompt text. For the supported single-user chat input, retain its exact content without native chat control tokens. Append `Answer: Let's think step by step.` after a newline only when that fixed ending is absent. All question text, options, instructions and official demonstrations are preserved. Multi-message or non-text inputs are rejected explicitly rather than silently dropping their conditions. Every supported input ends at the same token ID 13.

This is a predictor-only auxiliary prefill. It does not alter GPQA’s solver chat input, MMLU’s solver completion input, generation settings, option order, grader or saved outcomes. All 2,183 source prompts already satisfy the normalization and remain byte-identical, so the existing source-fitted scaler, heads, hyperparameters and checkpoints are reused. The 439 MMLU inputs also remain byte-identical. GPQA canonical features from the diagnostic are reused after verifying their extraction definition and artifact hashes. No new fit, GPU forward or answer generation was needed for this regression.

### All budgets and selection rules

Errors are averaged across individual fits, not measured on an ensemble. Score-selected heads remain the primary comparison. NLL-selected controls were fixed before the original test and are retained without selecting a new winner on GPQA.

| Source labels | Head / source-dev selection | GPQA predicted %, before → after | GPQA AE pp, before → after | Primary MAE pp, before → after |
|---:|---|---:|---:|---:|
| 128 | logistic_score | 99.55 → 40.79 | 71.26 → 12.51 | 42.92 → 13.54 |
| 128 | logistic_nll | 60.24 → 37.72 | 31.96 → 9.44 | 18.85 → 7.59 |
| 128 | mlp_score | 99.92 → 38.76 | 71.63 → 10.48 | 43.98 → 13.41 |
| 128 | mlp_nll | 79.43 → 36.22 | 51.15 → 7.93 | 30.17 → 8.57 |
| 128 | source_rate | 42.97 → 42.97 | 14.69 → 14.69 | 9.70 → 9.70 |
| 128 | source_subject_rate | 43.54 → 43.54 | 15.26 → 15.26 | 9.98 → 9.98 |
| 2183 | logistic_score | 49.92 → 38.01 | 21.64 → 9.73 | 13.45 → 7.49 |
| 2183 | logistic_nll | 64.63 → 27.00 | 36.35 → 1.28 | 21.70 → 4.17 |
| 2183 | mlp_score | 72.75 → 22.80 | 44.47 → 5.48 | 26.90 → 7.41 |
| 2183 | mlp_nll | 72.75 → 22.80 | 44.47 → 5.48 | 26.90 → 7.41 |
| 2183 | source_rate | 43.66 → 43.66 | 15.37 → 15.37 | 10.38 → 10.38 |
| 2183 | source_subject_rate | 43.15 → 43.15 | 14.86 → 14.86 | 10.13 → 10.13 |

The full-budget NLL-selected logistic control estimates GPQA at 27.00% (1.28 pp error) and has 4.17 pp primary error after alignment. This is reported as an already fixed control; the experiment does not reselect the tuning rule from this target result.

| Source labels | Aligned method | Suite | Actual % | Predicted % | Score AE pp | Subject MAE pp | NLL | AUROC |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 128 | logistic_score | gpqa_diamond | 28.28 | 40.79 | 12.51 | 17.53 | 0.8071 | 0.521 |
| 128 | logistic_score | mmlu_near | 38.26 | 52.84 | 14.58 | 8.04 | 0.7902 | 0.667 |
| 128 | logistic_score | mmlu_broad | 60.50 | 47.44 | 13.06 | 16.18 | 0.7674 | 0.592 |
| 128 | logistic_score | mmlu_covered_tiny | 33.33 | 34.13 | 0.79 | 11.99 | 0.7795 | 0.611 |
| 128 | logistic_nll | gpqa_diamond | 28.28 | 37.72 | 9.44 | 10.29 | 0.6168 | 0.507 |
| 128 | logistic_nll | mmlu_near | 38.26 | 44.01 | 5.75 | 10.05 | 0.6479 | 0.667 |
| 128 | logistic_nll | mmlu_broad | 60.50 | 45.44 | 15.06 | 18.68 | 0.7018 | 0.655 |
| 128 | logistic_nll | mmlu_covered_tiny | 33.33 | 43.02 | 9.69 | 25.02 | 0.6187 | 0.722 |
| 128 | mlp_score | gpqa_diamond | 28.28 | 38.76 | 10.48 | 16.20 | 0.8249 | 0.514 |
| 128 | mlp_score | mmlu_near | 38.26 | 54.60 | 16.33 | 10.56 | 0.9093 | 0.660 |
| 128 | mlp_score | mmlu_broad | 60.50 | 52.25 | 8.25 | 15.93 | 0.7781 | 0.586 |
| 128 | mlp_score | mmlu_covered_tiny | 33.33 | 26.71 | 6.62 | 12.66 | 0.9131 | 0.574 |
| 128 | mlp_nll | gpqa_diamond | 28.28 | 36.22 | 7.93 | 10.85 | 0.6229 | 0.507 |
| 128 | mlp_nll | mmlu_near | 38.26 | 47.46 | 9.20 | 11.31 | 0.6583 | 0.638 |
| 128 | mlp_nll | mmlu_broad | 60.50 | 55.55 | 5.38 | 11.59 | 0.6585 | 0.621 |
| 128 | mlp_nll | mmlu_covered_tiny | 33.33 | 50.26 | 16.93 | 24.90 | 0.6459 | 0.648 |
| 128 | source_rate | gpqa_diamond | 28.28 | 42.97 | 14.69 | 15.13 | 0.6416 | 0.500 |
| 128 | source_rate | mmlu_near | 38.26 | 42.97 | 4.71 | 11.85 | 0.6699 | 0.500 |
| 128 | source_rate | mmlu_broad | 60.50 | 42.97 | 17.53 | 21.25 | 0.7329 | 0.500 |
| 128 | source_rate | mmlu_covered_tiny | 33.33 | 42.97 | 9.64 | 30.99 | 0.6559 | 0.500 |
| 128 | source_subject_rate | gpqa_diamond | 28.28 | 43.54 | 15.26 | 15.54 | 0.6458 | 0.471 |
| 128 | source_subject_rate | mmlu_near | 38.26 | 42.97 | 4.71 | 11.85 | 0.6699 | 0.500 |
| 128 | source_subject_rate | mmlu_broad | 60.50 | 42.97 | 17.53 | 21.25 | 0.7329 | 0.500 |
| 128 | source_subject_rate | mmlu_covered_tiny | 33.33 | 47.07 | 13.73 | 26.38 | 0.6152 | 0.750 |
| 2183 | logistic_score | gpqa_diamond | 28.28 | 38.01 | 9.73 | 10.36 | 0.6172 | 0.489 |
| 2183 | logistic_score | mmlu_near | 38.26 | 43.52 | 5.26 | 11.18 | 0.6579 | 0.663 |
| 2183 | logistic_score | mmlu_broad | 60.50 | 45.35 | 15.15 | 19.19 | 0.7092 | 0.606 |
| 2183 | logistic_score | mmlu_covered_tiny | 33.33 | 44.78 | 11.44 | 26.82 | 0.6248 | 0.667 |
| 2183 | logistic_nll | gpqa_diamond | 28.28 | 27.00 | 1.28 | 3.24 | 0.6023 | 0.475 |
| 2183 | logistic_nll | mmlu_near | 38.26 | 45.32 | 7.06 | 10.11 | 0.6342 | 0.674 |
| 2183 | logistic_nll | mmlu_broad | 60.50 | 46.53 | 13.97 | 19.30 | 0.6925 | 0.592 |
| 2183 | logistic_nll | mmlu_covered_tiny | 33.33 | 42.39 | 9.05 | 20.96 | 0.5585 | 0.778 |
| 2183 | mlp_score | gpqa_diamond | 28.28 | 22.80 | 5.48 | 6.31 | 0.6309 | 0.493 |
| 2183 | mlp_score | mmlu_near | 38.26 | 47.59 | 9.33 | 7.39 | 0.6649 | 0.659 |
| 2183 | mlp_score | mmlu_broad | 60.50 | 50.72 | 9.78 | 22.85 | 0.6841 | 0.583 |
| 2183 | mlp_score | mmlu_covered_tiny | 33.33 | 38.96 | 5.62 | 16.13 | 0.5012 | 0.815 |
| 2183 | mlp_nll | gpqa_diamond | 28.28 | 22.80 | 5.48 | 6.31 | 0.6309 | 0.493 |
| 2183 | mlp_nll | mmlu_near | 38.26 | 47.59 | 9.33 | 7.39 | 0.6649 | 0.659 |
| 2183 | mlp_nll | mmlu_broad | 60.50 | 50.72 | 9.78 | 22.85 | 0.6841 | 0.583 |
| 2183 | mlp_nll | mmlu_covered_tiny | 33.33 | 38.96 | 5.62 | 16.13 | 0.5012 | 0.815 |
| 2183 | source_rate | gpqa_diamond | 28.28 | 43.66 | 15.37 | 15.82 | 0.6459 | 0.500 |
| 2183 | source_rate | mmlu_near | 38.26 | 43.66 | 5.39 | 12.08 | 0.6713 | 0.500 |
| 2183 | source_rate | mmlu_broad | 60.50 | 43.66 | 16.84 | 20.57 | 0.7281 | 0.500 |
| 2183 | source_rate | mmlu_covered_tiny | 33.33 | 43.66 | 10.32 | 31.22 | 0.6587 | 0.500 |
| 2183 | source_subject_rate | gpqa_diamond | 28.28 | 43.15 | 14.86 | 15.46 | 0.6423 | 0.529 |
| 2183 | source_subject_rate | mmlu_near | 38.26 | 43.66 | 5.39 | 12.08 | 0.6713 | 0.500 |
| 2183 | source_subject_rate | mmlu_broad | 60.50 | 43.66 | 16.84 | 20.57 | 0.7281 | 0.500 |
| 2183 | source_subject_rate | mmlu_covered_tiny | 33.33 | 48.98 | 15.65 | 27.43 | 0.6224 | 0.750 |

### Paired uncertainty and seed variation

These intervals resample paired questions within each fixed suite/subject, conditional on the saved heads and the chosen repair. They do not correct for previous inspection of GPQA or quantify generalization to a new benchmark.

| Source labels | Comparison | Scope | AE difference pp | Conditional 95% interval pp |
|---:|---|---|---:|---|
| 128 | aligned_minus_original/logistic_score | primary | -29.378 | [-31.004, -27.751] |
| 128 | aligned_minus_original/logistic_score | gpqa | -58.755 | [-61.955, -55.545] |
| 128 | aligned_minus_original/logistic_nll | primary | -11.261 | [-11.427, -11.091] |
| 128 | aligned_minus_original/logistic_nll | gpqa | -22.522 | [-22.856, -22.178] |
| 128 | aligned_minus_original/mlp_score | primary | -30.577 | [-32.214, -28.861] |
| 128 | aligned_minus_original/mlp_score | gpqa | -61.153 | [-64.389, -57.822] |
| 128 | aligned_minus_original/mlp_nll | primary | -21.606 | [-21.976, -20.908] |
| 128 | aligned_minus_original/mlp_nll | gpqa | -43.212 | [-43.974, -41.901] |
| 128 | aligned/mlp_score__minus__logistic_score | primary | -0.135 | [-0.875, +0.659] |
| 128 | aligned/logistic_score__minus__source_rate | primary | +3.846 | [+0.990, +6.278] |
| 128 | aligned/mlp_score__minus__source_rate | primary | +3.711 | [+0.757, +6.414] |
| 2183 | aligned_minus_original/logistic_score | primary | -5.955 | [-6.045, -5.867] |
| 2183 | aligned_minus_original/logistic_score | gpqa | -11.910 | [-12.086, -11.728] |
| 2183 | aligned_minus_original/logistic_nll | primary | -17.532 | [-19.039, -11.300] |
| 2183 | aligned_minus_original/logistic_nll | gpqa | -35.064 | [-38.061, -22.536] |
| 2183 | aligned_minus_original/mlp_score | primary | -19.494 | [-23.918, -13.007] |
| 2183 | aligned_minus_original/mlp_score | gpqa | -38.987 | [-48.268, -26.484] |
| 2183 | aligned_minus_original/mlp_nll | primary | -19.494 | [-23.918, -13.007] |
| 2183 | aligned_minus_original/mlp_nll | gpqa | -38.987 | [-48.268, -26.484] |
| 2183 | aligned/mlp_score__minus__logistic_score | primary | -0.089 | [-4.861, +6.247] |
| 2183 | aligned/logistic_score__minus__source_rate | primary | -2.889 | [-3.070, -2.710] |
| 2183 | aligned/mlp_score__minus__source_rate | primary | -2.979 | [-7.805, +3.515] |

| Source labels | Aligned method | Primary MAE by saved seed pp |
|---:|---|---|
| 128 | logistic_score | 13.543, 13.543, 13.543 |
| 128 | logistic_nll | 7.592, 7.592, 7.592 |
| 128 | mlp_score | 14.929, 11.639, 13.656 |
| 128 | mlp_nll | 9.159, 9.216, 7.330 |
| 2183 | logistic_score | 7.494, 7.494, 7.494 |
| 2183 | logistic_nll | 4.170, 4.170, 4.170 |
| 2183 | mlp_score | 10.412, 4.978, 6.826 |
| 2183 | mlp_nll | 10.412, 4.978, 6.826 |

### Integrity, costs and belief update

All 9 remote checks passed; four local reader-contract tests passed. Existing official outcomes, original prediction vectors, fit artifacts and the original results JSON retain their hashes. The pipeline recomputes normalized predictions and checks the identical-input MMLU values to within 2e-6 before reusing the exact original cached MMLU outputs. This is numerical reuse of the same computation, not target-based calibration.

The CPU normalization/prediction stage took 8.44 s including verification and loading all heads. There were zero new fits, forwards or answers. The reused canonical GPQA prefill cost was 1.766 s for 198 questions / 53,184 prompt tokens on one A100-80GB, excluding model startup. That extraction cost still applies when deploying the reader on new questions. Raw normalized prompts, arrays and predictions remain in the existing Modal run’s `aligned_readout` directory.

The expected reduction in GPQA bias and preservation of MMLU predictions are observed. Retain this explicit reader normalization as the candidate repair. Its measured improvement is principally a score-level bias reduction: GPQA AUROC remains near chance, 0.489 for full-budget score-selected logistic and 0.493 for MLP. Better mean estimates therefore do not establish improved identification of which GPQA questions will be solved. MMLU near retains AUROC about 0.66, showing that the prior reader did carry some within-format question information. New-task confirmation remains unrun.

### Review of previously tested nonlinear heads

The following are historical **subject-score MAE** comparisons, not the new equal-suite primary metric. Source counts refer to training labels; those experiments also had their own development labels. None tested the canonical GPQA reader implemented here.

| Historical method | Relevant observed comparison | Meaning for this follow-up |
|---|---|---|
| [Two-expert residual MoE](../../../coverage_readouts/moe/RESULTS.md) | 1.7B mixed-source, 600 train: linear 9.98 pp versus MoE 10.02 pp on biology/physics (fixed primary seed). | A 260-parameter gate plus affine corrections on PCA64; it did not add a deeper task representation. Overall results did not show a stable improvement. |
| [Domain experts, 600 train](../../../coverage_readouts/domain_experts/FINDINGS.md) | 1.7B biology/physics: 9.98 → 8.33 pp; covered subjects: 1.50 → 2.48 pp. | Full-vector experts have a positive transfer point estimate with a same-domain tradeoff. |
| [Domain experts, 2,100 train](../../../coverage_readouts/training_scale/FINDINGS.md) | 1.7B biology/physics: 8.09 → 5.54 pp; covered subjects: 2.21 → 2.75 pp. Shift NLL is .6591 → .6588. At 8B, shift MAE is 4.75 → 4.96 pp. | The 1.7B score-error gain is meaningful historical evidence to revisit; NLL alone barely changes. It is not a demonstrated GPQA or universal MoE gain. |
| [Bilinear interactions](../../../coverage_readouts/nonlinear_heads/FINDINGS.md) | 1.7B mixed source: 9.98 → 10.00 pp. | Low-rank nonlinear corrections did not improve this comparison. |
| [LightGBM and R-Drop](../RESULTS.md) | Three old MMLU suites: logistic 6.17, MLP 6.16, LightGBM 6.97, R-Drop MLP 6.68 pp. | Nonlinearity alone did not consistently improve score transfer; all were source-dev selected under their historical protocols. |

A domain-expert comparison has more specific positive historical support than restarting the small residual-MoE architecture. The relevant next test would match the cleaned source labels, canonical reader, development selection and target suites. No MoE was fitted or selected in the current two-head repair. Greater head complexity remains an empirical hypothesis, while the current format correction addresses a directly measured failure.


## Dedicated predictor protocol, learned readout tokens, and domain MoE

**Outcome: retain the aligned reader as the reference.** At 2,183 source labels, logistic primary score MAE is 7.49 pp with the aligned answer suffix, 13.87 with the fixed dedicated protocol, and 13.02 after learning its four readout tokens. GPQA’s actual score is 28.28%; those three forecasts are 38.01%, 1.01%, and 3.00%. The dedicated wrapper changes the error from overestimation to severe underestimation. Learning improves its matched logistic control by 0.86 pp (paired 95% interval −1.76 to −0.21), within the tentative 0–2 pp prediction, but the wrapper itself adds a much larger transfer error. MMLU-broad AE also increases 1.37 pp when training the tokens, above the registered 1-pp materiality threshold.

**The useful MoE comparison is on the original aligned representation.** Its primary MAE is 5.81 pp versus logistic 7.49 and MLP 7.41. GPQA AE falls from 9.73 to 8.26 pp, MMLU-near from 5.26 to 3.36, and MMLU-broad from 15.15 to 9.57. The primary MoE-minus-logistic interval is [−1.87, +0.23] pp; MMLU-near’s upper error-difference bound is +1.94 pp, so the observed improvements do not establish the registered 1-pp noninferiority claim. Covered-nine AE increases 1.17 pp. This is a candidate for prospective confirmation, not a new best-method confirmation.

Uniform experts on the aligned representation have primary MAE 5.27 pp and GPQA AE 1.82 pp, but MMLU-near AE rises to 8.73 pp. Learned routing therefore does not beat equal weighting on the primary average; it has a different MMLU tradeoff. The earlier frozen NLL-selected aligned logistic control remains at 4.17 pp primary MAE (see the preceding repair section). The new MoE result does not supersede that historical target result or justify reselecting a configuration on these queries.

**Source gains and transfer gains separate.** Joint token/head training lowers source-dev subject-score MAE from 3.65 to 2.20 pp, yet the selected joint readout has target primary MAE 13.51 pp. Refitting matched heads on learned representations gives logistic 13.02, MLP 17.65 and MoE 8.07 pp. MoE improves greatly over its fixed-protocol control (30.72 pp), but remains worse than aligned MoE (5.81 pp). A clear prediction instruction and source-only learning therefore do not, in this configuration, deliver the intended score-transfer stability.

Training variability is material: learned-protocol MLP predicts GPQA at 41.63%, 2.49%, and 51.88% across the three runs. Their mean prediction of 32.00% looks close to 28.28%, while their mean absolute error is 20.91 pp. Fixed-protocol MoE predictions are 43.53%, 91.55%, and 95.57%. Report per-run errors rather than interpreting an unregistered average of predictions as a stable model.

At 128 labels, source-dev selects epoch zero: learned and fixed features are identical. Dedicated-protocol logistic improves the primary average from 13.54 to 6.43 pp, but MMLU-broad AE increases from 13.06 to 37.03 pp. Aligned MoE gives primary MAE 12.83 pp versus the source-rate control’s 9.70. Neither budget establishes a general replacement for the aligned reader under the MMLU safeguard.

**Belief update and next discriminating question.** The fixed-wrapper result weakens the hypothesis that a dedicated instruction alone stabilizes cross-benchmark forecasts. The matched trained-token comparison supports a smaller, configuration-dependent learning benefit. This wrapper jointly changes instruction, policy serialization and readout location, so it does not isolate which component causes the transfer shift. Retain aligned features; treat aligned MoE as a regression-supported candidate. A future token study should isolate suffix learning from prefix rewriting before another architecture or learning-rate search. No further experiment was launched.

This registered follow-up compares a dedicated prediction instruction with the aligned answer-prefix representation. The complete official solver input, including any answer prefix, is quoted inside `<solver_input>`; actual answering conditions are in `<solver_policy>`. Prediction is read after a separate `<success_prediction>` marker and four virtual tokens. The solver, vocabulary embeddings, official answers and scores are unchanged. All 637 evaluation questions had been inspected in earlier experiments; this is regression evidence, not a new prospective confirmation.

The fixed and trained protocol controls start from the same four embeddings for each seed. Only 8,192 soft-token parameters and a 2,052-parameter linear head are updated during reader training. Both budgets reuse the original source train/dev identities. Reader learning rate and epoch, then each downstream head, are selected using source-dev mean subject-score absolute error averaged across three seeds. Query labels are excluded from training and selection. Epoch zero is an eligible reader checkpoint.

This learned suffix is closely related to the frozen-backbone variant in [IntroLM §4.1](https://aclanthology.org/2026.findings-acl.598.pdf), rather than a new special-token mechanism. Our explicit prediction wrapper changes the textual prefix, so these runs use an auxiliary predictor prefill; they do not reuse the official solver’s generation cache.

Domain MoE fits three outcome experts on the source math/chemistry/engineering groups and a source-domain gate on hidden states. Query subject names are not routing inputs. Uniform experts use the same expert family with equal weights and their own source-dev regularization choice. Their contrast measures the complete selected routing procedure; it does not hold the selected expert regularization fixed.

### Score estimates and errors

Estimates and absolute errors below average the three individual runs. Primary MAE is the equal-weight mean of MMLU-near and GPQA whole-suite absolute errors, computed per run before averaging. The covered MMLU subset has nine questions and is descriptive.

#### Source outcome budget: 128

| Representation / head | GPQA estimate / AE | MMLU-near estimate / AE | MMLU-broad estimate / AE | Covered estimate / AE | Primary MAE |
|---|---:|---:|---:|---:|---:|
| aligned_existing/logistic | 40.79% / 12.51 | 52.84% / 14.58 | 47.44% / 13.06 | 34.13% / 0.79 | 13.54 |
| aligned_existing/mlp | 38.76% / 10.48 | 54.60% / 16.33 | 52.25% / 8.25 | 26.71% / 6.62 | 13.41 |
| aligned_existing/domain_moe | 47.62% / 19.34 | 44.59% / 6.32 | 51.22% / 9.28 | 28.93% / 4.40 | 12.83 |
| aligned_existing/uniform_experts | 38.57% / 10.29 | 45.88% / 7.62 | 43.62% / 16.88 | 42.20% / 8.87 | 8.96 |
| fixed_protocol/logistic | 16.28% / 12.00 | 38.37% / 0.87 | 23.47% / 37.03 | 44.80% / 11.46 | 6.43 |
| fixed_protocol/mlp | 23.83% / 9.82 | 48.65% / 10.39 | 23.12% / 37.38 | 37.82% / 4.48 | 10.11 |
| fixed_protocol/domain_moe | 44.06% / 15.78 | 36.78% / 1.48 | 30.65% / 29.85 | 48.05% / 14.72 | 8.63 |
| fixed_protocol/uniform_experts | 36.04% / 7.76 | 44.27% / 6.01 | 30.69% / 29.81 | 37.00% / 3.67 | 6.88 |
| trained_protocol/logistic | 16.28% / 12.00 | 38.37% / 0.87 | 23.47% / 37.03 | 44.80% / 11.46 | 6.43 |
| trained_protocol/mlp | 23.83% / 9.82 | 48.65% / 10.39 | 23.12% / 37.38 | 37.82% / 4.48 | 10.11 |
| trained_protocol/domain_moe | 44.06% / 15.78 | 36.78% / 1.48 | 30.65% / 29.85 | 48.05% / 14.72 | 8.63 |
| trained_protocol/uniform_experts | 36.04% / 7.76 | 44.27% / 6.01 | 30.69% / 29.81 | 37.00% / 3.67 | 6.88 |
| trained_protocol/joint_readout | 16.28% / 12.00 | 38.37% / 0.87 | 23.47% / 37.03 | 44.80% / 11.46 | 6.43 |
| source_rate | 42.97% / 14.69 | 42.97% / 4.71 | 42.97% / 17.53 | 42.97% / 9.64 | 9.70 |
| source_subject_rate | 43.54% / 15.26 | 42.97% / 4.71 | 42.97% / 17.53 | 47.07% / 13.73 | 9.98 |

Actual scores: gpqa_diamond 28.28%; mmlu_near 38.26%; mmlu_broad 60.50%; mmlu_covered_tiny 33.33%.

#### Source outcome budget: 2183

| Representation / head | GPQA estimate / AE | MMLU-near estimate / AE | MMLU-broad estimate / AE | Covered estimate / AE | Primary MAE |
|---|---:|---:|---:|---:|---:|
| aligned_existing/logistic | 38.01% / 9.73 | 43.52% / 5.26 | 45.35% / 15.15 | 44.78% / 11.44 | 7.49 |
| aligned_existing/mlp | 22.80% / 5.48 | 47.59% / 9.33 | 50.72% / 9.78 | 38.96% / 5.62 | 7.41 |
| aligned_existing/domain_moe | 36.54% / 8.26 | 41.62% / 3.36 | 50.93% / 9.57 | 45.95% / 12.61 | 5.81 |
| aligned_existing/uniform_experts | 30.10% / 1.82 | 46.99% / 8.73 | 45.13% / 15.37 | 42.79% / 9.45 | 5.27 |
| fixed_protocol/logistic | 1.01% / 27.27 | 37.78% / 0.48 | 35.95% / 24.55 | 36.76% / 3.43 | 13.87 |
| fixed_protocol/mlp | 36.65% / 18.95 | 21.24% / 17.02 | 40.08% / 20.42 | 18.92% / 14.41 | 17.99 |
| fixed_protocol/domain_moe | 76.88% / 48.60 | 25.41% / 12.85 | 29.12% / 31.38 | 29.05% / 4.29 | 30.72 |
| fixed_protocol/uniform_experts | 29.09% / 7.54 | 21.26% / 17.00 | 32.84% / 27.66 | 28.35% / 4.99 | 12.27 |
| trained_protocol/logistic | 3.00% / 25.28 | 38.73% / 0.76 | 34.59% / 25.91 | 34.98% / 1.65 | 13.02 |
| trained_protocol/mlp | 32.00% / 20.91 | 41.98% / 14.38 | 66.11% / 8.89 | 28.59% / 8.10 | 17.65 |
| trained_protocol/domain_moe | 22.49% / 13.64 | 37.61% / 2.50 | 45.26% / 15.24 | 34.72% / 1.39 | 8.07 |
| trained_protocol/uniform_experts | 20.42% / 7.86 | 44.40% / 6.14 | 45.62% / 14.88 | 43.26% / 9.92 | 7.00 |
| trained_protocol/joint_readout | 5.24% / 23.05 | 34.28% / 3.98 | 42.02% / 18.48 | 35.61% / 2.28 | 13.51 |
| source_rate | 43.66% / 15.37 | 43.66% / 5.39 | 43.66% / 16.84 | 43.66% / 10.32 | 10.38 |
| source_subject_rate | 43.15% / 14.86 | 43.66% / 5.39 | 43.66% / 16.84 | 48.98% / 15.65 | 10.13 |

Actual scores: gpqa_diamond 28.28%; mmlu_near 38.26%; mmlu_broad 60.50%; mmlu_covered_tiny 33.33%.

### Reader selection and training process

| Budget | Train / dev labels | Initial head C reference | Selected token LR / epoch | Dev subject MAE before → selected | Token RMS displacement, each seed | Time (s) |
|---|---:|---:|---:|---:|---|---:|
| 128 | 96 / 32 | 0.0001 | 0.001 / 0 | 8.638 → 8.638 | 0.00000, 0.00000, 0.00000 | 65.7 |
| 2183 | 2015 / 168 | 0.001 | 0.001 / 4 | 3.648 → 2.196 | 0.01689, 0.01763, 0.01719 | 1326.9 |

Training curves below report online minibatch BCE and token-gradient norms for the six members in order: LR .001 seeds 467/468/469, then LR .01 seeds 467/468/469. Online training BCE is not a fixed-checkpoint train/dev gap.

| Budget | Epoch | Online training BCE, six members | Mean token gradient norm, six members | Time (s) |
|---|---:|---|---|---:|
| 128 | 1 | 0.6096, 0.6266, 0.6233, 0.9251, 0.9700, 0.9645 | 7.8596, 7.5256, 6.4886, 11.4804, 10.8194, 10.9461 | 13.6 |
| 128 | 2 | 0.5261, 0.5909, 0.5717, 0.7789, 0.7296, 0.6954 | 5.4281, 5.3398, 4.1588, 9.6194, 2.1150, 3.9865 | 13.5 |
| 128 | 3 | 0.5962, 0.5603, 0.6110, 0.6745, 0.7113, 0.7582 | 8.1907, 4.8869, 5.7049, 10.8167, 2.2624, 2.0518 | 13.6 |
| 128 | 4 | 0.5608, 0.5539, 0.5395, 0.6424, 0.6136, 0.6756 | 4.7455, 3.7664, 4.7901, 1.9248, 1.8929, 1.3157 | 13.5 |
| 2183 | 1 | 0.6701, 0.6671, 0.6937, 0.7425, 0.7367, 0.7919 | 3.5171, 2.8856, 4.6015, 2.2467, 2.9764, 3.2867 | 281.7 |
| 2183 | 2 | 0.6452, 0.6594, 0.6531, 0.6998, 0.6810, 0.6940 | 1.4178, 1.7597, 1.9726, 0.5006, 0.5452, 0.7127 | 284.6 |
| 2183 | 3 | 0.6442, 0.6468, 0.6481, 0.6845, 0.6675, 0.6851 | 1.2238, 1.2740, 1.3238, 0.4304, 0.4231, 0.4485 | 283.2 |
| 2183 | 4 | 0.6406, 0.6387, 0.6450, 0.6702, 0.6523, 0.6826 | 1.1089, 1.0600, 1.1406, 0.4001, 0.4309, 0.4106 | 287.0 |

| Budget | Token LR | Epoch | Source-dev subject MAE | Source-dev NLL |
|---|---:|---:|---:|---:|
| 128 | 0.001 | 0 | 8.6382 | 0.66151 |
| 128 | 0.01 | 0 | 8.6382 | 0.66151 |
| 128 | 0.001 | 1 | 14.9200 | 0.73838 |
| 128 | 0.01 | 1 | 24.2779 | 0.84853 |
| 128 | 0.001 | 2 | 20.0957 | 0.78001 |
| 128 | 0.01 | 2 | 28.7580 | 0.87084 |
| 128 | 0.001 | 4 | 10.6397 | 0.71620 |
| 128 | 0.01 | 4 | 18.6937 | 0.75092 |
| 2183 | 0.001 | 0 | 3.6479 | 0.64267 |
| 2183 | 0.01 | 0 | 3.6479 | 0.64267 |
| 2183 | 0.001 | 1 | 6.5231 | 0.64913 |
| 2183 | 0.01 | 1 | 20.2988 | 0.75202 |
| 2183 | 0.001 | 2 | 2.8406 | 0.63637 |
| 2183 | 0.01 | 2 | 4.6054 | 0.62372 |
| 2183 | 0.001 | 4 | 2.1965 | 0.63566 |
| 2183 | 0.01 | 4 | 10.4290 | 0.65342 |

### Paired comparisons

Negative error differences favor the first method. Intervals use 2,000 paired question resamples, conditional on the source data and fitted predictors. They do not include uncertainty from collecting a different source training set.

| Budget | First minus second | Primary AE difference [95% interval] | GPQA AE difference | MMLU-near AE difference | MMLU-broad AE difference |
|---|---|---:|---:|---:|---:|
| 128 | trained_protocol/logistic − fixed_protocol/logistic | +0.000 [+0.000, +0.000] | +0.000 | +0.000 | +0.000 |
| 128 | fixed_protocol/logistic − aligned_existing/logistic | -7.109 [-13.120, +1.562] | -0.508 | -13.710 | +23.972 |
| 128 | trained_protocol/mlp − fixed_protocol/mlp | +0.000 [+0.000, +0.000] | +0.000 | +0.000 | +0.000 |
| 128 | fixed_protocol/mlp − aligned_existing/mlp | -3.302 [-8.203, +1.900] | -0.660 | -5.944 | +29.126 |
| 128 | trained_protocol/domain_moe − fixed_protocol/domain_moe | +0.000 [+0.000, +0.000] | +0.000 | +0.000 | +0.000 |
| 128 | fixed_protocol/domain_moe − aligned_existing/domain_moe | -4.202 [-6.686, +1.866] | -3.563 | -4.841 | +20.570 |
| 128 | aligned_existing/domain_moe − aligned_existing/logistic | -0.711 [-2.408, +1.081] | +6.833 | -8.255 | -3.773 |
| 128 | aligned_existing/domain_moe − aligned_existing/mlp | -0.576 [-2.457, +1.344] | +8.859 | -10.010 | +1.030 |
| 128 | aligned_existing/domain_moe − aligned_existing/uniform_experts | +3.876 [+3.230, +4.635] | +9.051 | -1.298 | -7.598 |
| 128 | fixed_protocol/domain_moe − fixed_protocol/logistic | +2.196 [-4.931, +8.100] | +3.778 | +0.614 | -7.175 |
| 128 | fixed_protocol/domain_moe − fixed_protocol/mlp | -1.476 [-6.764, +6.054] | +5.955 | -8.907 | -7.526 |
| 128 | fixed_protocol/domain_moe − fixed_protocol/uniform_experts | +1.746 [-0.716, +7.257] | +8.021 | -4.529 | +0.040 |
| 128 | trained_protocol/domain_moe − trained_protocol/logistic | +2.196 [-4.931, +8.100] | +3.778 | +0.614 | -7.175 |
| 128 | trained_protocol/domain_moe − trained_protocol/mlp | -1.476 [-6.764, +6.054] | +5.955 | -8.907 | -7.526 |
| 128 | trained_protocol/domain_moe − trained_protocol/uniform_experts | +1.746 [-0.716, +7.257] | +8.021 | -4.529 | +0.040 |
| 2183 | trained_protocol/logistic − fixed_protocol/logistic | -0.856 [-1.759, -0.213] | -1.990 | +0.278 | +1.366 |
| 2183 | fixed_protocol/logistic − aligned_existing/logistic | +6.380 [+0.675, +14.816] | +17.542 | -4.781 | +9.392 |
| 2183 | trained_protocol/mlp − fixed_protocol/mlp | -0.341 [-3.506, +3.383] | +1.958 | -2.639 | -11.536 |
| 2183 | fixed_protocol/mlp − aligned_existing/mlp | +10.581 [+2.672, +17.963] | +13.472 | +7.690 | +10.638 |
| 2183 | trained_protocol/domain_moe − fixed_protocol/domain_moe | -22.656 [-26.961, -16.547] | -34.962 | -10.350 | -16.138 |
| 2183 | fixed_protocol/domain_moe − aligned_existing/domain_moe | +24.916 [+19.389, +29.134] | +40.341 | +9.490 | +21.813 |
| 2183 | aligned_existing/domain_moe − aligned_existing/logistic | -1.686 [-1.874, +0.234] | -1.468 | -1.905 | -5.587 |
| 2183 | aligned_existing/domain_moe − aligned_existing/mlp | -1.597 [-7.759, +3.645] | +2.780 | -5.974 | -0.217 |
| 2183 | aligned_existing/domain_moe − aligned_existing/uniform_experts | +0.534 [-3.839, +3.086] | +6.437 | -5.370 | -5.800 |
| 2183 | fixed_protocol/domain_moe − fixed_protocol/logistic | +16.849 [+8.320, +22.463] | +21.331 | +12.367 | +6.834 |
| 2183 | fixed_protocol/domain_moe − fixed_protocol/mlp | +12.738 [+9.586, +15.729] | +29.649 | -4.174 | +10.958 |
| 2183 | fixed_protocol/domain_moe − fixed_protocol/uniform_experts | +18.452 [+15.642, +21.073] | +41.060 | -4.155 | +3.722 |
| 2183 | trained_protocol/domain_moe − trained_protocol/logistic | -4.950 [-7.895, -3.096] | -11.640 | +1.740 | -10.670 |
| 2183 | trained_protocol/domain_moe − trained_protocol/mlp | -9.577 [-12.364, -6.035] | -7.270 | -11.884 | +6.357 |
| 2183 | trained_protocol/domain_moe − trained_protocol/uniform_experts | +1.066 [-2.006, +5.715] | +5.774 | -3.643 | +0.367 |

### All seeds and secondary diagnostics

| Budget | Representation / head | Seed | Suite | Predicted score (%) | AE (pp) | Subject MAE (pp) | NLL | Brier | AUROC |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | aligned_existing/logistic | 467 | gpqa_diamond | 40.790 | 12.507 | 17.534 | 0.80709 | 0.28159 | 0.5206 |
| 128 | aligned_existing/logistic | 467 | mmlu_broad | 47.445 | 13.055 | 16.179 | 0.76738 | 0.27589 | 0.5920 |
| 128 | aligned_existing/logistic | 467 | mmlu_covered_tiny | 34.127 | 0.794 | 11.988 | 0.77950 | 0.28448 | 0.6111 |
| 128 | aligned_existing/logistic | 467 | mmlu_near | 52.840 | 14.579 | 8.043 | 0.79020 | 0.26603 | 0.6671 |
| 128 | aligned_existing/logistic | 468 | gpqa_diamond | 40.790 | 12.507 | 17.534 | 0.80709 | 0.28159 | 0.5206 |
| 128 | aligned_existing/logistic | 468 | mmlu_broad | 47.445 | 13.055 | 16.179 | 0.76738 | 0.27589 | 0.5920 |
| 128 | aligned_existing/logistic | 468 | mmlu_covered_tiny | 34.127 | 0.794 | 11.988 | 0.77950 | 0.28448 | 0.6111 |
| 128 | aligned_existing/logistic | 468 | mmlu_near | 52.840 | 14.579 | 8.043 | 0.79020 | 0.26603 | 0.6671 |
| 128 | aligned_existing/logistic | 469 | gpqa_diamond | 40.790 | 12.507 | 17.534 | 0.80709 | 0.28159 | 0.5206 |
| 128 | aligned_existing/logistic | 469 | mmlu_broad | 47.445 | 13.055 | 16.179 | 0.76738 | 0.27589 | 0.5920 |
| 128 | aligned_existing/logistic | 469 | mmlu_covered_tiny | 34.127 | 0.794 | 11.988 | 0.77950 | 0.28448 | 0.6111 |
| 128 | aligned_existing/logistic | 469 | mmlu_near | 52.840 | 14.579 | 8.043 | 0.79020 | 0.26603 | 0.6671 |
| 128 | aligned_existing/mlp | 467 | gpqa_diamond | 40.636 | 12.353 | 16.251 | 0.85702 | 0.29145 | 0.5162 |
| 128 | aligned_existing/mlp | 467 | mmlu_broad | 54.075 | 6.425 | 14.596 | 0.78637 | 0.27676 | 0.5854 |
| 128 | aligned_existing/mlp | 467 | mmlu_covered_tiny | 29.649 | 3.684 | 10.802 | 0.92969 | 0.31314 | 0.5556 |
| 128 | aligned_existing/mlp | 467 | mmlu_near | 55.766 | 17.505 | 11.796 | 0.92937 | 0.29318 | 0.6625 |
| 128 | aligned_existing/mlp | 468 | gpqa_diamond | 34.099 | 5.817 | 15.230 | 0.82195 | 0.27907 | 0.5050 |
| 128 | aligned_existing/mlp | 468 | mmlu_broad | 54.592 | 5.908 | 13.106 | 0.74066 | 0.26264 | 0.5983 |
| 128 | aligned_existing/mlp | 468 | mmlu_covered_tiny | 24.306 | 9.027 | 12.724 | 0.87517 | 0.30184 | 0.6111 |
| 128 | aligned_existing/mlp | 468 | mmlu_near | 55.722 | 17.461 | 11.702 | 0.91784 | 0.29095 | 0.6619 |
| 128 | aligned_existing/mlp | 469 | gpqa_diamond | 41.558 | 13.275 | 17.133 | 0.79563 | 0.27934 | 0.5199 |
| 128 | aligned_existing/mlp | 469 | mmlu_broad | 48.075 | 12.425 | 20.074 | 0.80738 | 0.28944 | 0.5758 |
| 128 | aligned_existing/mlp | 469 | mmlu_covered_tiny | 26.189 | 7.144 | 14.446 | 0.93445 | 0.31622 | 0.5556 |
| 128 | aligned_existing/mlp | 469 | mmlu_near | 52.299 | 14.038 | 8.188 | 0.88057 | 0.28083 | 0.6565 |
| 128 | aligned_existing/domain_moe | 467 | gpqa_diamond | 47.623 | 19.341 | 21.066 | 0.69235 | 0.24935 | 0.5114 |
| 128 | aligned_existing/domain_moe | 467 | mmlu_broad | 51.218 | 9.282 | 13.531 | 0.67050 | 0.23949 | 0.6085 |
| 128 | aligned_existing/domain_moe | 467 | mmlu_covered_tiny | 28.929 | 4.404 | 23.309 | 0.60473 | 0.21413 | 0.5556 |
| 128 | aligned_existing/domain_moe | 467 | mmlu_near | 44.586 | 6.325 | 5.657 | 0.65660 | 0.23181 | 0.6153 |
| 128 | aligned_existing/domain_moe | 468 | gpqa_diamond | 47.623 | 19.341 | 21.066 | 0.69235 | 0.24935 | 0.5114 |
| 128 | aligned_existing/domain_moe | 468 | mmlu_broad | 51.218 | 9.282 | 13.531 | 0.67050 | 0.23949 | 0.6085 |
| 128 | aligned_existing/domain_moe | 468 | mmlu_covered_tiny | 28.929 | 4.404 | 23.309 | 0.60473 | 0.21413 | 0.5556 |
| 128 | aligned_existing/domain_moe | 468 | mmlu_near | 44.586 | 6.325 | 5.657 | 0.65660 | 0.23181 | 0.6153 |
| 128 | aligned_existing/domain_moe | 469 | gpqa_diamond | 47.623 | 19.341 | 21.066 | 0.69235 | 0.24935 | 0.5114 |
| 128 | aligned_existing/domain_moe | 469 | mmlu_broad | 51.218 | 9.282 | 13.531 | 0.67050 | 0.23949 | 0.6085 |
| 128 | aligned_existing/domain_moe | 469 | mmlu_covered_tiny | 28.929 | 4.404 | 23.309 | 0.60473 | 0.21413 | 0.5556 |
| 128 | aligned_existing/domain_moe | 469 | mmlu_near | 44.586 | 6.325 | 5.657 | 0.65660 | 0.23181 | 0.6153 |
| 128 | aligned_existing/uniform_experts | 467 | gpqa_diamond | 38.573 | 10.290 | 11.205 | 0.63263 | 0.22108 | 0.5029 |
| 128 | aligned_existing/uniform_experts | 467 | mmlu_broad | 43.620 | 16.880 | 20.329 | 0.72114 | 0.26335 | 0.5826 |
| 128 | aligned_existing/uniform_experts | 467 | mmlu_covered_tiny | 42.199 | 8.865 | 22.023 | 0.65466 | 0.23344 | 0.5556 |
| 128 | aligned_existing/uniform_experts | 467 | mmlu_near | 45.884 | 7.623 | 7.817 | 0.64332 | 0.22530 | 0.6617 |
| 128 | aligned_existing/uniform_experts | 468 | gpqa_diamond | 38.573 | 10.290 | 11.205 | 0.63263 | 0.22108 | 0.5029 |
| 128 | aligned_existing/uniform_experts | 468 | mmlu_broad | 43.620 | 16.880 | 20.329 | 0.72114 | 0.26335 | 0.5826 |
| 128 | aligned_existing/uniform_experts | 468 | mmlu_covered_tiny | 42.199 | 8.865 | 22.023 | 0.65466 | 0.23344 | 0.5556 |
| 128 | aligned_existing/uniform_experts | 468 | mmlu_near | 45.884 | 7.623 | 7.817 | 0.64332 | 0.22530 | 0.6617 |
| 128 | aligned_existing/uniform_experts | 469 | gpqa_diamond | 38.573 | 10.290 | 11.205 | 0.63263 | 0.22108 | 0.5029 |
| 128 | aligned_existing/uniform_experts | 469 | mmlu_broad | 43.620 | 16.880 | 20.329 | 0.72114 | 0.26335 | 0.5826 |
| 128 | aligned_existing/uniform_experts | 469 | mmlu_covered_tiny | 42.199 | 8.865 | 22.023 | 0.65466 | 0.23344 | 0.5556 |
| 128 | aligned_existing/uniform_experts | 469 | mmlu_near | 45.884 | 7.623 | 7.817 | 0.64332 | 0.22530 | 0.6617 |
| 128 | fixed_protocol/logistic | 467 | gpqa_diamond | 13.844 | 14.439 | 15.503 | 0.89947 | 0.25686 | 0.5094 |
| 128 | fixed_protocol/logistic | 467 | mmlu_broad | 22.370 | 38.130 | 41.517 | 1.16732 | 0.40147 | 0.5031 |
| 128 | fixed_protocol/logistic | 467 | mmlu_covered_tiny | 44.718 | 11.385 | 24.154 | 0.54771 | 0.18441 | 0.7778 |
| 128 | fixed_protocol/logistic | 467 | mmlu_near | 38.523 | 0.263 | 12.631 | 0.74013 | 0.26652 | 0.4777 |
| 128 | fixed_protocol/logistic | 468 | gpqa_diamond | 17.123 | 11.160 | 12.541 | 0.86946 | 0.25938 | 0.4957 |
| 128 | fixed_protocol/logistic | 468 | mmlu_broad | 24.080 | 36.420 | 39.883 | 1.12950 | 0.39129 | 0.4956 |
| 128 | fixed_protocol/logistic | 468 | mmlu_covered_tiny | 44.935 | 11.602 | 23.646 | 0.55459 | 0.18815 | 0.7222 |
| 128 | fixed_protocol/logistic | 468 | mmlu_near | 37.124 | 1.137 | 12.855 | 0.74193 | 0.26683 | 0.4728 |
| 128 | fixed_protocol/logistic | 469 | gpqa_diamond | 17.883 | 10.400 | 11.584 | 0.84059 | 0.25592 | 0.4909 |
| 128 | fixed_protocol/logistic | 469 | mmlu_broad | 23.968 | 36.532 | 39.254 | 1.11369 | 0.38862 | 0.5177 |
| 128 | fixed_protocol/logistic | 469 | mmlu_covered_tiny | 44.740 | 11.407 | 24.212 | 0.54941 | 0.18545 | 0.7778 |
| 128 | fixed_protocol/logistic | 469 | mmlu_near | 39.470 | 1.209 | 11.651 | 0.72632 | 0.26172 | 0.4878 |
| 128 | fixed_protocol/mlp | 467 | gpqa_diamond | 18.045 | 10.238 | 10.468 | 1.06489 | 0.27589 | 0.4720 |
| 128 | fixed_protocol/mlp | 467 | mmlu_broad | 20.524 | 39.976 | 41.459 | 1.44675 | 0.42999 | 0.5342 |
| 128 | fixed_protocol/mlp | 467 | mmlu_covered_tiny | 37.933 | 4.600 | 21.358 | 0.59125 | 0.21171 | 0.7222 |
| 128 | fixed_protocol/mlp | 467 | mmlu_near | 45.560 | 7.299 | 18.254 | 0.82467 | 0.28924 | 0.5215 |
| 128 | fixed_protocol/mlp | 468 | gpqa_diamond | 36.338 | 8.055 | 8.144 | 1.05737 | 0.32943 | 0.4496 |
| 128 | fixed_protocol/mlp | 468 | mmlu_broad | 32.443 | 28.057 | 29.777 | 1.10648 | 0.36448 | 0.5220 |
| 128 | fixed_protocol/mlp | 468 | mmlu_covered_tiny | 36.545 | 3.212 | 29.166 | 0.66854 | 0.23703 | 0.6111 |
| 128 | fixed_protocol/mlp | 468 | mmlu_near | 54.541 | 16.280 | 25.122 | 0.84352 | 0.30122 | 0.5272 |
| 128 | fixed_protocol/mlp | 469 | gpqa_diamond | 17.111 | 11.172 | 10.404 | 1.12962 | 0.27718 | 0.4794 |
| 128 | fixed_protocol/mlp | 469 | mmlu_broad | 16.398 | 44.102 | 45.363 | 1.68852 | 0.46122 | 0.5327 |
| 128 | fixed_protocol/mlp | 469 | mmlu_covered_tiny | 38.967 | 5.633 | 24.554 | 0.58591 | 0.20817 | 0.7222 |
| 128 | fixed_protocol/mlp | 469 | mmlu_near | 45.853 | 7.593 | 18.478 | 0.82152 | 0.28741 | 0.5209 |
| 128 | fixed_protocol/domain_moe | 467 | gpqa_diamond | 40.835 | 12.552 | 12.502 | 0.66415 | 0.23584 | 0.4508 |
| 128 | fixed_protocol/domain_moe | 467 | mmlu_broad | 30.649 | 29.851 | 32.904 | 0.85826 | 0.32587 | 0.5696 |
| 128 | fixed_protocol/domain_moe | 467 | mmlu_covered_tiny | 48.137 | 14.803 | 26.577 | 0.62737 | 0.21805 | 0.7222 |
| 128 | fixed_protocol/domain_moe | 467 | mmlu_near | 37.166 | 1.094 | 13.964 | 0.67555 | 0.24096 | 0.4800 |
| 128 | fixed_protocol/domain_moe | 468 | gpqa_diamond | 48.801 | 20.518 | 19.711 | 0.73776 | 0.27057 | 0.4289 |
| 128 | fixed_protocol/domain_moe | 468 | mmlu_broad | 30.249 | 30.251 | 33.408 | 0.86422 | 0.32829 | 0.5740 |
| 128 | fixed_protocol/domain_moe | 468 | mmlu_covered_tiny | 47.925 | 14.592 | 25.942 | 0.62228 | 0.21550 | 0.7222 |
| 128 | fixed_protocol/domain_moe | 468 | mmlu_near | 36.415 | 1.845 | 14.195 | 0.68156 | 0.24352 | 0.4579 |
| 128 | fixed_protocol/domain_moe | 469 | gpqa_diamond | 42.544 | 14.261 | 14.241 | 0.67542 | 0.24142 | 0.4357 |
| 128 | fixed_protocol/domain_moe | 469 | mmlu_broad | 31.046 | 29.454 | 32.466 | 0.85287 | 0.32353 | 0.5730 |
| 128 | fixed_protocol/domain_moe | 469 | mmlu_covered_tiny | 48.088 | 14.755 | 26.455 | 0.62712 | 0.21780 | 0.7222 |
| 128 | fixed_protocol/domain_moe | 469 | mmlu_near | 36.750 | 1.511 | 13.680 | 0.67554 | 0.24095 | 0.4898 |
| 128 | fixed_protocol/uniform_experts | 467 | gpqa_diamond | 31.639 | 3.356 | 2.862 | 0.68777 | 0.23769 | 0.4769 |
| 128 | fixed_protocol/uniform_experts | 467 | mmlu_broad | 30.913 | 29.587 | 33.230 | 0.93636 | 0.34306 | 0.4959 |
| 128 | fixed_protocol/uniform_experts | 467 | mmlu_covered_tiny | 37.789 | 4.456 | 30.436 | 0.59499 | 0.20636 | 0.7222 |
| 128 | fixed_protocol/uniform_experts | 467 | mmlu_near | 45.582 | 7.321 | 12.780 | 0.71872 | 0.26095 | 0.4882 |
| 128 | fixed_protocol/uniform_experts | 468 | gpqa_diamond | 38.232 | 9.949 | 8.166 | 0.70600 | 0.25106 | 0.4575 |
| 128 | fixed_protocol/uniform_experts | 468 | mmlu_broad | 27.903 | 32.597 | 36.107 | 0.98847 | 0.35970 | 0.4939 |
| 128 | fixed_protocol/uniform_experts | 468 | mmlu_covered_tiny | 36.853 | 3.519 | 27.527 | 0.57734 | 0.19863 | 0.7778 |
| 128 | fixed_protocol/uniform_experts | 468 | mmlu_near | 42.345 | 4.084 | 13.237 | 0.71769 | 0.25977 | 0.4806 |
| 128 | fixed_protocol/uniform_experts | 469 | gpqa_diamond | 38.247 | 9.964 | 9.205 | 0.71364 | 0.25298 | 0.4575 |
| 128 | fixed_protocol/uniform_experts | 469 | mmlu_broad | 33.249 | 27.251 | 30.314 | 0.88694 | 0.32776 | 0.5041 |
| 128 | fixed_protocol/uniform_experts | 469 | mmlu_covered_tiny | 36.363 | 3.030 | 30.748 | 0.60952 | 0.21278 | 0.6111 |
| 128 | fixed_protocol/uniform_experts | 469 | mmlu_near | 44.894 | 6.634 | 10.955 | 0.70161 | 0.25309 | 0.5145 |
| 128 | trained_protocol/logistic | 467 | gpqa_diamond | 13.844 | 14.439 | 15.503 | 0.89947 | 0.25686 | 0.5094 |
| 128 | trained_protocol/logistic | 467 | mmlu_broad | 22.370 | 38.130 | 41.517 | 1.16732 | 0.40147 | 0.5031 |
| 128 | trained_protocol/logistic | 467 | mmlu_covered_tiny | 44.718 | 11.385 | 24.154 | 0.54771 | 0.18441 | 0.7778 |
| 128 | trained_protocol/logistic | 467 | mmlu_near | 38.523 | 0.263 | 12.631 | 0.74013 | 0.26652 | 0.4777 |
| 128 | trained_protocol/logistic | 468 | gpqa_diamond | 17.123 | 11.160 | 12.541 | 0.86946 | 0.25938 | 0.4957 |
| 128 | trained_protocol/logistic | 468 | mmlu_broad | 24.080 | 36.420 | 39.883 | 1.12950 | 0.39129 | 0.4956 |
| 128 | trained_protocol/logistic | 468 | mmlu_covered_tiny | 44.935 | 11.602 | 23.646 | 0.55459 | 0.18815 | 0.7222 |
| 128 | trained_protocol/logistic | 468 | mmlu_near | 37.124 | 1.137 | 12.855 | 0.74193 | 0.26683 | 0.4728 |
| 128 | trained_protocol/logistic | 469 | gpqa_diamond | 17.883 | 10.400 | 11.584 | 0.84059 | 0.25592 | 0.4909 |
| 128 | trained_protocol/logistic | 469 | mmlu_broad | 23.968 | 36.532 | 39.254 | 1.11369 | 0.38862 | 0.5177 |
| 128 | trained_protocol/logistic | 469 | mmlu_covered_tiny | 44.740 | 11.407 | 24.212 | 0.54941 | 0.18545 | 0.7778 |
| 128 | trained_protocol/logistic | 469 | mmlu_near | 39.470 | 1.209 | 11.651 | 0.72632 | 0.26172 | 0.4878 |
| 128 | trained_protocol/mlp | 467 | gpqa_diamond | 18.045 | 10.238 | 10.468 | 1.06489 | 0.27589 | 0.4720 |
| 128 | trained_protocol/mlp | 467 | mmlu_broad | 20.524 | 39.976 | 41.459 | 1.44675 | 0.42999 | 0.5342 |
| 128 | trained_protocol/mlp | 467 | mmlu_covered_tiny | 37.933 | 4.600 | 21.358 | 0.59125 | 0.21171 | 0.7222 |
| 128 | trained_protocol/mlp | 467 | mmlu_near | 45.560 | 7.299 | 18.254 | 0.82467 | 0.28924 | 0.5215 |
| 128 | trained_protocol/mlp | 468 | gpqa_diamond | 36.338 | 8.055 | 8.144 | 1.05737 | 0.32943 | 0.4496 |
| 128 | trained_protocol/mlp | 468 | mmlu_broad | 32.443 | 28.057 | 29.777 | 1.10648 | 0.36448 | 0.5220 |
| 128 | trained_protocol/mlp | 468 | mmlu_covered_tiny | 36.545 | 3.212 | 29.166 | 0.66854 | 0.23703 | 0.6111 |
| 128 | trained_protocol/mlp | 468 | mmlu_near | 54.541 | 16.280 | 25.122 | 0.84352 | 0.30122 | 0.5272 |
| 128 | trained_protocol/mlp | 469 | gpqa_diamond | 17.111 | 11.172 | 10.404 | 1.12962 | 0.27718 | 0.4794 |
| 128 | trained_protocol/mlp | 469 | mmlu_broad | 16.398 | 44.102 | 45.363 | 1.68852 | 0.46122 | 0.5327 |
| 128 | trained_protocol/mlp | 469 | mmlu_covered_tiny | 38.967 | 5.633 | 24.554 | 0.58591 | 0.20817 | 0.7222 |
| 128 | trained_protocol/mlp | 469 | mmlu_near | 45.853 | 7.593 | 18.478 | 0.82152 | 0.28741 | 0.5209 |
| 128 | trained_protocol/domain_moe | 467 | gpqa_diamond | 40.835 | 12.552 | 12.502 | 0.66415 | 0.23584 | 0.4508 |
| 128 | trained_protocol/domain_moe | 467 | mmlu_broad | 30.649 | 29.851 | 32.904 | 0.85826 | 0.32587 | 0.5696 |
| 128 | trained_protocol/domain_moe | 467 | mmlu_covered_tiny | 48.137 | 14.803 | 26.577 | 0.62737 | 0.21805 | 0.7222 |
| 128 | trained_protocol/domain_moe | 467 | mmlu_near | 37.166 | 1.094 | 13.964 | 0.67555 | 0.24096 | 0.4800 |
| 128 | trained_protocol/domain_moe | 468 | gpqa_diamond | 48.801 | 20.518 | 19.711 | 0.73776 | 0.27057 | 0.4289 |
| 128 | trained_protocol/domain_moe | 468 | mmlu_broad | 30.249 | 30.251 | 33.408 | 0.86422 | 0.32829 | 0.5740 |
| 128 | trained_protocol/domain_moe | 468 | mmlu_covered_tiny | 47.925 | 14.592 | 25.942 | 0.62228 | 0.21550 | 0.7222 |
| 128 | trained_protocol/domain_moe | 468 | mmlu_near | 36.415 | 1.845 | 14.195 | 0.68156 | 0.24352 | 0.4579 |
| 128 | trained_protocol/domain_moe | 469 | gpqa_diamond | 42.544 | 14.261 | 14.241 | 0.67542 | 0.24142 | 0.4357 |
| 128 | trained_protocol/domain_moe | 469 | mmlu_broad | 31.046 | 29.454 | 32.466 | 0.85287 | 0.32353 | 0.5730 |
| 128 | trained_protocol/domain_moe | 469 | mmlu_covered_tiny | 48.088 | 14.755 | 26.455 | 0.62712 | 0.21780 | 0.7222 |
| 128 | trained_protocol/domain_moe | 469 | mmlu_near | 36.750 | 1.511 | 13.680 | 0.67554 | 0.24095 | 0.4898 |
| 128 | trained_protocol/uniform_experts | 467 | gpqa_diamond | 31.639 | 3.356 | 2.862 | 0.68777 | 0.23769 | 0.4769 |
| 128 | trained_protocol/uniform_experts | 467 | mmlu_broad | 30.913 | 29.587 | 33.230 | 0.93636 | 0.34306 | 0.4959 |
| 128 | trained_protocol/uniform_experts | 467 | mmlu_covered_tiny | 37.789 | 4.456 | 30.436 | 0.59499 | 0.20636 | 0.7222 |
| 128 | trained_protocol/uniform_experts | 467 | mmlu_near | 45.582 | 7.321 | 12.780 | 0.71872 | 0.26095 | 0.4882 |
| 128 | trained_protocol/uniform_experts | 468 | gpqa_diamond | 38.232 | 9.949 | 8.166 | 0.70600 | 0.25106 | 0.4575 |
| 128 | trained_protocol/uniform_experts | 468 | mmlu_broad | 27.903 | 32.597 | 36.107 | 0.98847 | 0.35970 | 0.4939 |
| 128 | trained_protocol/uniform_experts | 468 | mmlu_covered_tiny | 36.853 | 3.519 | 27.527 | 0.57734 | 0.19863 | 0.7778 |
| 128 | trained_protocol/uniform_experts | 468 | mmlu_near | 42.345 | 4.084 | 13.237 | 0.71769 | 0.25977 | 0.4806 |
| 128 | trained_protocol/uniform_experts | 469 | gpqa_diamond | 38.247 | 9.964 | 9.205 | 0.71364 | 0.25298 | 0.4575 |
| 128 | trained_protocol/uniform_experts | 469 | mmlu_broad | 33.249 | 27.251 | 30.314 | 0.88694 | 0.32776 | 0.5041 |
| 128 | trained_protocol/uniform_experts | 469 | mmlu_covered_tiny | 36.363 | 3.030 | 30.748 | 0.60952 | 0.21278 | 0.6111 |
| 128 | trained_protocol/uniform_experts | 469 | mmlu_near | 44.894 | 6.634 | 10.955 | 0.70161 | 0.25309 | 0.5145 |
| 128 | trained_protocol/joint_readout | 467 | gpqa_diamond | 13.844 | 14.439 | 15.503 | 0.89947 | 0.25686 | 0.5094 |
| 128 | trained_protocol/joint_readout | 467 | mmlu_broad | 22.370 | 38.130 | 41.517 | 1.16732 | 0.40147 | 0.5031 |
| 128 | trained_protocol/joint_readout | 467 | mmlu_covered_tiny | 44.718 | 11.385 | 24.154 | 0.54771 | 0.18441 | 0.7778 |
| 128 | trained_protocol/joint_readout | 467 | mmlu_near | 38.523 | 0.263 | 12.631 | 0.74013 | 0.26652 | 0.4777 |
| 128 | trained_protocol/joint_readout | 468 | gpqa_diamond | 17.123 | 11.160 | 12.541 | 0.86946 | 0.25938 | 0.4957 |
| 128 | trained_protocol/joint_readout | 468 | mmlu_broad | 24.080 | 36.420 | 39.883 | 1.12950 | 0.39129 | 0.4956 |
| 128 | trained_protocol/joint_readout | 468 | mmlu_covered_tiny | 44.935 | 11.602 | 23.646 | 0.55459 | 0.18815 | 0.7222 |
| 128 | trained_protocol/joint_readout | 468 | mmlu_near | 37.124 | 1.137 | 12.855 | 0.74193 | 0.26683 | 0.4728 |
| 128 | trained_protocol/joint_readout | 469 | gpqa_diamond | 17.883 | 10.400 | 11.584 | 0.84059 | 0.25592 | 0.4909 |
| 128 | trained_protocol/joint_readout | 469 | mmlu_broad | 23.968 | 36.532 | 39.254 | 1.11369 | 0.38862 | 0.5177 |
| 128 | trained_protocol/joint_readout | 469 | mmlu_covered_tiny | 44.740 | 11.407 | 24.212 | 0.54941 | 0.18545 | 0.7778 |
| 128 | trained_protocol/joint_readout | 469 | mmlu_near | 39.470 | 1.209 | 11.651 | 0.72632 | 0.26172 | 0.4878 |
| 128 | source_rate | fixed | gpqa_diamond | 42.969 | 14.686 | 15.130 | 0.64165 | 0.22440 | 0.5000 |
| 128 | source_rate | fixed | mmlu_broad | 42.969 | 17.531 | 21.253 | 0.73286 | 0.26971 | 0.5000 |
| 128 | source_rate | fixed | mmlu_covered_tiny | 42.969 | 9.635 | 30.990 | 0.65595 | 0.23151 | 0.5000 |
| 128 | source_rate | fixed | mmlu_near | 42.969 | 4.708 | 11.847 | 0.66990 | 0.23844 | 0.5000 |
| 128 | source_subject_rate | fixed | gpqa_diamond | 43.541 | 15.258 | 15.535 | 0.64578 | 0.22644 | 0.4713 |
| 128 | source_subject_rate | fixed | mmlu_broad | 42.969 | 17.531 | 21.253 | 0.73286 | 0.26971 | 0.5000 |
| 128 | source_subject_rate | fixed | mmlu_covered_tiny | 47.065 | 13.732 | 26.375 | 0.61518 | 0.21229 | 0.7500 |
| 128 | source_subject_rate | fixed | mmlu_near | 42.969 | 4.708 | 11.847 | 0.66990 | 0.23844 | 0.5000 |
| 2183 | aligned_existing/logistic | 467 | gpqa_diamond | 38.010 | 9.727 | 10.362 | 0.61719 | 0.21264 | 0.4888 |
| 2183 | aligned_existing/logistic | 467 | mmlu_broad | 45.346 | 15.154 | 19.192 | 0.70924 | 0.25803 | 0.6059 |
| 2183 | aligned_existing/logistic | 467 | mmlu_covered_tiny | 44.776 | 11.443 | 26.819 | 0.62483 | 0.21640 | 0.6667 |
| 2183 | aligned_existing/logistic | 467 | mmlu_near | 43.522 | 5.262 | 11.180 | 0.65791 | 0.23254 | 0.6635 |
| 2183 | aligned_existing/logistic | 468 | gpqa_diamond | 38.010 | 9.727 | 10.362 | 0.61719 | 0.21264 | 0.4888 |
| 2183 | aligned_existing/logistic | 468 | mmlu_broad | 45.346 | 15.154 | 19.192 | 0.70924 | 0.25803 | 0.6059 |
| 2183 | aligned_existing/logistic | 468 | mmlu_covered_tiny | 44.776 | 11.443 | 26.819 | 0.62483 | 0.21640 | 0.6667 |
| 2183 | aligned_existing/logistic | 468 | mmlu_near | 43.522 | 5.262 | 11.180 | 0.65791 | 0.23254 | 0.6635 |
| 2183 | aligned_existing/logistic | 469 | gpqa_diamond | 38.010 | 9.727 | 10.362 | 0.61719 | 0.21264 | 0.4888 |
| 2183 | aligned_existing/logistic | 469 | mmlu_broad | 45.346 | 15.154 | 19.192 | 0.70924 | 0.25803 | 0.6059 |
| 2183 | aligned_existing/logistic | 469 | mmlu_covered_tiny | 44.776 | 11.443 | 26.819 | 0.62483 | 0.21640 | 0.6667 |
| 2183 | aligned_existing/logistic | 469 | mmlu_near | 43.522 | 5.262 | 11.180 | 0.65791 | 0.23254 | 0.6635 |
| 2183 | aligned_existing/mlp | 467 | gpqa_diamond | 18.989 | 9.294 | 8.947 | 0.66269 | 0.22254 | 0.4725 |
| 2183 | aligned_existing/mlp | 467 | mmlu_broad | 52.367 | 8.133 | 24.815 | 0.70229 | 0.25568 | 0.5623 |
| 2183 | aligned_existing/mlp | 467 | mmlu_covered_tiny | 42.550 | 9.217 | 15.861 | 0.54254 | 0.18575 | 0.6667 |
| 2183 | aligned_existing/mlp | 467 | mmlu_near | 49.791 | 11.530 | 5.472 | 0.64998 | 0.22748 | 0.6913 |
| 2183 | aligned_existing/mlp | 468 | gpqa_diamond | 25.850 | 2.433 | 4.812 | 0.62463 | 0.21347 | 0.4780 |
| 2183 | aligned_existing/mlp | 468 | mmlu_broad | 49.091 | 11.409 | 21.754 | 0.67094 | 0.24108 | 0.6132 |
| 2183 | aligned_existing/mlp | 468 | mmlu_covered_tiny | 35.938 | 2.605 | 16.306 | 0.43940 | 0.13375 | 1.0000 |
| 2183 | aligned_existing/mlp | 468 | mmlu_near | 45.784 | 7.523 | 7.919 | 0.65335 | 0.22805 | 0.6567 |
| 2183 | aligned_existing/mlp | 469 | gpqa_diamond | 23.570 | 4.713 | 5.171 | 0.60538 | 0.20613 | 0.5278 |
| 2183 | aligned_existing/mlp | 469 | mmlu_broad | 50.689 | 9.811 | 21.983 | 0.67921 | 0.24558 | 0.5737 |
| 2183 | aligned_existing/mlp | 469 | mmlu_covered_tiny | 38.380 | 5.047 | 16.213 | 0.52178 | 0.17030 | 0.7778 |
| 2183 | aligned_existing/mlp | 469 | mmlu_near | 47.200 | 8.939 | 8.783 | 0.69148 | 0.24455 | 0.6278 |
| 2183 | aligned_existing/domain_moe | 467 | gpqa_diamond | 36.542 | 8.259 | 8.756 | 0.61189 | 0.21015 | 0.4762 |
| 2183 | aligned_existing/domain_moe | 467 | mmlu_broad | 50.932 | 9.568 | 13.287 | 0.67134 | 0.23917 | 0.6909 |
| 2183 | aligned_existing/domain_moe | 467 | mmlu_covered_tiny | 45.948 | 12.615 | 24.400 | 0.60046 | 0.20489 | 0.8333 |
| 2183 | aligned_existing/domain_moe | 467 | mmlu_near | 41.618 | 3.357 | 10.111 | 0.65837 | 0.23286 | 0.6009 |
| 2183 | aligned_existing/domain_moe | 468 | gpqa_diamond | 36.542 | 8.259 | 8.756 | 0.61189 | 0.21015 | 0.4762 |
| 2183 | aligned_existing/domain_moe | 468 | mmlu_broad | 50.932 | 9.568 | 13.287 | 0.67134 | 0.23917 | 0.6909 |
| 2183 | aligned_existing/domain_moe | 468 | mmlu_covered_tiny | 45.948 | 12.615 | 24.400 | 0.60046 | 0.20489 | 0.8333 |
| 2183 | aligned_existing/domain_moe | 468 | mmlu_near | 41.618 | 3.357 | 10.111 | 0.65837 | 0.23286 | 0.6009 |
| 2183 | aligned_existing/domain_moe | 469 | gpqa_diamond | 36.542 | 8.259 | 8.756 | 0.61189 | 0.21015 | 0.4762 |
| 2183 | aligned_existing/domain_moe | 469 | mmlu_broad | 50.932 | 9.568 | 13.287 | 0.67134 | 0.23917 | 0.6909 |
| 2183 | aligned_existing/domain_moe | 469 | mmlu_covered_tiny | 45.948 | 12.615 | 24.400 | 0.60046 | 0.20489 | 0.8333 |
| 2183 | aligned_existing/domain_moe | 469 | mmlu_near | 41.618 | 3.357 | 10.111 | 0.65837 | 0.23286 | 0.6009 |
| 2183 | aligned_existing/uniform_experts | 467 | gpqa_diamond | 30.105 | 1.822 | 4.101 | 0.60147 | 0.20544 | 0.4737 |
| 2183 | aligned_existing/uniform_experts | 467 | mmlu_broad | 45.132 | 15.368 | 19.978 | 0.69481 | 0.25097 | 0.6364 |
| 2183 | aligned_existing/uniform_experts | 467 | mmlu_covered_tiny | 42.786 | 9.453 | 22.911 | 0.57574 | 0.19344 | 0.7778 |
| 2183 | aligned_existing/uniform_experts | 467 | mmlu_near | 46.987 | 8.726 | 10.132 | 0.64147 | 0.22473 | 0.6805 |
| 2183 | aligned_existing/uniform_experts | 468 | gpqa_diamond | 30.105 | 1.822 | 4.101 | 0.60147 | 0.20544 | 0.4737 |
| 2183 | aligned_existing/uniform_experts | 468 | mmlu_broad | 45.132 | 15.368 | 19.978 | 0.69481 | 0.25097 | 0.6364 |
| 2183 | aligned_existing/uniform_experts | 468 | mmlu_covered_tiny | 42.786 | 9.453 | 22.911 | 0.57574 | 0.19344 | 0.7778 |
| 2183 | aligned_existing/uniform_experts | 468 | mmlu_near | 46.987 | 8.726 | 10.132 | 0.64147 | 0.22473 | 0.6805 |
| 2183 | aligned_existing/uniform_experts | 469 | gpqa_diamond | 30.105 | 1.822 | 4.101 | 0.60147 | 0.20544 | 0.4737 |
| 2183 | aligned_existing/uniform_experts | 469 | mmlu_broad | 45.132 | 15.368 | 19.978 | 0.69481 | 0.25097 | 0.6364 |
| 2183 | aligned_existing/uniform_experts | 469 | mmlu_covered_tiny | 42.786 | 9.453 | 22.911 | 0.57574 | 0.19344 | 0.7778 |
| 2183 | aligned_existing/uniform_experts | 469 | mmlu_near | 46.987 | 8.726 | 10.132 | 0.64147 | 0.22473 | 0.6805 |
| 2183 | fixed_protocol/logistic | 467 | gpqa_diamond | 0.772 | 27.511 | 27.000 | 1.53329 | 0.27855 | 0.5381 |
| 2183 | fixed_protocol/logistic | 467 | mmlu_broad | 35.579 | 24.921 | 29.089 | 0.84589 | 0.31724 | 0.4539 |
| 2183 | fixed_protocol/logistic | 467 | mmlu_covered_tiny | 36.283 | 2.950 | 14.977 | 0.59073 | 0.19848 | 0.7222 |
| 2183 | fixed_protocol/logistic | 467 | mmlu_near | 37.991 | 0.270 | 10.005 | 0.65670 | 0.23160 | 0.6006 |
| 2183 | fixed_protocol/logistic | 468 | gpqa_diamond | 0.911 | 27.372 | 26.794 | 1.46558 | 0.27769 | 0.5400 |
| 2183 | fixed_protocol/logistic | 468 | mmlu_broad | 35.914 | 24.586 | 28.564 | 0.83392 | 0.31179 | 0.4911 |
| 2183 | fixed_protocol/logistic | 468 | mmlu_covered_tiny | 37.447 | 4.113 | 14.858 | 0.60644 | 0.20670 | 0.7222 |
| 2183 | fixed_protocol/logistic | 468 | mmlu_near | 38.061 | 0.200 | 9.141 | 0.65278 | 0.22987 | 0.5987 |
| 2183 | fixed_protocol/logistic | 469 | gpqa_diamond | 1.357 | 26.925 | 26.375 | 1.35313 | 0.27571 | 0.5289 |
| 2183 | fixed_protocol/logistic | 469 | mmlu_broad | 36.367 | 24.133 | 27.693 | 0.82232 | 0.30766 | 0.4868 |
| 2183 | fixed_protocol/logistic | 469 | mmlu_covered_tiny | 36.562 | 3.228 | 14.735 | 0.57225 | 0.19176 | 0.7222 |
| 2183 | fixed_protocol/logistic | 469 | mmlu_near | 37.290 | 0.971 | 10.795 | 0.65239 | 0.22985 | 0.6044 |
| 2183 | fixed_protocol/mlp | 467 | gpqa_diamond | 12.413 | 15.870 | 12.851 | 3.85536 | 0.29283 | 0.5295 |
| 2183 | fixed_protocol/mlp | 467 | mmlu_broad | 46.984 | 13.516 | 15.804 | 2.84759 | 0.48025 | 0.4440 |
| 2183 | fixed_protocol/mlp | 467 | mmlu_covered_tiny | 15.243 | 18.090 | 9.053 | 2.25875 | 0.23365 | 0.5556 |
| 2183 | fixed_protocol/mlp | 467 | mmlu_near | 16.829 | 21.432 | 12.055 | 2.72441 | 0.34540 | 0.5995 |
| 2183 | fixed_protocol/mlp | 468 | gpqa_diamond | 54.070 | 25.788 | 27.344 | 6.40902 | 0.51267 | 0.4837 |
| 2183 | fixed_protocol/mlp | 468 | mmlu_broad | 31.093 | 29.407 | 27.692 | 3.40301 | 0.46526 | 0.5361 |
| 2183 | fixed_protocol/mlp | 468 | mmlu_covered_tiny | 25.393 | 7.941 | 4.483 | 2.57694 | 0.31962 | 0.5000 |
| 2183 | fixed_protocol/mlp | 468 | mmlu_near | 26.139 | 12.122 | 10.327 | 2.12738 | 0.32312 | 0.6168 |
| 2183 | fixed_protocol/mlp | 469 | gpqa_diamond | 43.480 | 15.197 | 16.673 | 5.27929 | 0.44478 | 0.4663 |
| 2183 | fixed_protocol/mlp | 469 | mmlu_broad | 42.157 | 18.343 | 14.129 | 3.25046 | 0.40445 | 0.5831 |
| 2183 | fixed_protocol/mlp | 469 | mmlu_covered_tiny | 16.127 | 17.207 | 8.634 | 2.07876 | 0.21262 | 0.5556 |
| 2183 | fixed_protocol/mlp | 469 | mmlu_near | 20.751 | 17.510 | 11.983 | 2.07652 | 0.34032 | 0.6148 |
| 2183 | fixed_protocol/domain_moe | 467 | gpqa_diamond | 43.535 | 15.252 | 11.343 | 1.32492 | 0.36476 | 0.5157 |
| 2183 | fixed_protocol/domain_moe | 467 | mmlu_broad | 27.515 | 32.985 | 35.266 | 1.20035 | 0.39508 | 0.5210 |
| 2183 | fixed_protocol/domain_moe | 467 | mmlu_covered_tiny | 25.926 | 7.407 | 11.142 | 0.73103 | 0.21718 | 0.6111 |
| 2183 | fixed_protocol/domain_moe | 467 | mmlu_near | 16.749 | 21.512 | 11.861 | 0.96761 | 0.30077 | 0.5319 |
| 2183 | fixed_protocol/domain_moe | 468 | gpqa_diamond | 91.545 | 63.262 | 58.944 | 4.21104 | 0.63204 | 0.4672 |
| 2183 | fixed_protocol/domain_moe | 468 | mmlu_broad | 25.105 | 35.395 | 35.623 | 1.27036 | 0.39613 | 0.5698 |
| 2183 | fixed_protocol/domain_moe | 468 | mmlu_covered_tiny | 30.880 | 2.453 | 11.774 | 0.64419 | 0.21553 | 0.6667 |
| 2183 | fixed_protocol/domain_moe | 468 | mmlu_near | 34.307 | 3.954 | 8.522 | 0.76817 | 0.25939 | 0.5701 |
| 2183 | fixed_protocol/domain_moe | 469 | gpqa_diamond | 95.570 | 67.287 | 64.473 | 4.86282 | 0.68111 | 0.4653 |
| 2183 | fixed_protocol/domain_moe | 469 | mmlu_broad | 34.738 | 25.762 | 24.794 | 1.04380 | 0.34525 | 0.5689 |
| 2183 | fixed_protocol/domain_moe | 469 | mmlu_covered_tiny | 30.336 | 2.998 | 13.921 | 0.61404 | 0.19308 | 0.6667 |
| 2183 | fixed_protocol/domain_moe | 469 | mmlu_near | 25.185 | 13.076 | 11.268 | 0.83880 | 0.26830 | 0.5599 |
| 2183 | fixed_protocol/uniform_experts | 467 | gpqa_diamond | 18.184 | 10.099 | 10.154 | 0.81373 | 0.23751 | 0.5171 |
| 2183 | fixed_protocol/uniform_experts | 467 | mmlu_broad | 36.387 | 24.113 | 30.180 | 0.93265 | 0.33661 | 0.4543 |
| 2183 | fixed_protocol/uniform_experts | 467 | mmlu_covered_tiny | 23.963 | 9.371 | 10.538 | 0.61322 | 0.21222 | 0.6111 |
| 2183 | fixed_protocol/uniform_experts | 467 | mmlu_near | 21.879 | 16.382 | 13.764 | 0.77968 | 0.26581 | 0.5875 |
| 2183 | fixed_protocol/uniform_experts | 468 | gpqa_diamond | 35.155 | 6.872 | 7.600 | 0.62032 | 0.21706 | 0.4974 |
| 2183 | fixed_protocol/uniform_experts | 468 | mmlu_broad | 36.631 | 23.869 | 28.583 | 0.88290 | 0.32362 | 0.4881 |
| 2183 | fixed_protocol/uniform_experts | 468 | mmlu_covered_tiny | 28.889 | 4.444 | 11.451 | 0.59598 | 0.20289 | 0.6667 |
| 2183 | fixed_protocol/uniform_experts | 468 | mmlu_near | 26.164 | 12.097 | 10.131 | 0.73290 | 0.24988 | 0.5896 |
| 2183 | fixed_protocol/uniform_experts | 469 | gpqa_diamond | 33.934 | 5.651 | 5.533 | 0.61781 | 0.20963 | 0.4652 |
| 2183 | fixed_protocol/uniform_experts | 469 | mmlu_broad | 25.508 | 34.992 | 37.512 | 1.04440 | 0.37271 | 0.5555 |
| 2183 | fixed_protocol/uniform_experts | 469 | mmlu_covered_tiny | 32.185 | 1.148 | 11.522 | 0.56645 | 0.19262 | 0.7222 |
| 2183 | fixed_protocol/uniform_experts | 469 | mmlu_near | 15.733 | 22.528 | 16.850 | 0.90237 | 0.28696 | 0.5795 |
| 2183 | trained_protocol/logistic | 467 | gpqa_diamond | 3.581 | 24.701 | 24.038 | 1.07884 | 0.26285 | 0.5464 |
| 2183 | trained_protocol/logistic | 467 | mmlu_broad | 32.235 | 28.265 | 31.918 | 0.87653 | 0.32950 | 0.4903 |
| 2183 | trained_protocol/logistic | 467 | mmlu_covered_tiny | 34.818 | 1.485 | 14.273 | 0.55391 | 0.18213 | 0.7778 |
| 2183 | trained_protocol/logistic | 467 | mmlu_near | 40.008 | 1.747 | 8.417 | 0.64879 | 0.22813 | 0.6143 |
| 2183 | trained_protocol/logistic | 468 | gpqa_diamond | 1.085 | 27.198 | 26.713 | 1.46273 | 0.27589 | 0.5450 |
| 2183 | trained_protocol/logistic | 468 | mmlu_broad | 33.376 | 27.124 | 32.032 | 0.88026 | 0.33244 | 0.4447 |
| 2183 | trained_protocol/logistic | 468 | mmlu_covered_tiny | 36.174 | 2.841 | 15.506 | 0.55970 | 0.18493 | 0.7222 |
| 2183 | trained_protocol/logistic | 468 | mmlu_near | 38.362 | 0.101 | 12.547 | 0.65409 | 0.23038 | 0.6069 |
| 2183 | trained_protocol/logistic | 469 | gpqa_diamond | 4.344 | 23.939 | 23.218 | 1.04152 | 0.25959 | 0.5446 |
| 2183 | trained_protocol/logistic | 469 | mmlu_broad | 38.152 | 22.348 | 26.981 | 0.82440 | 0.30958 | 0.4471 |
| 2183 | trained_protocol/logistic | 469 | mmlu_covered_tiny | 33.945 | 0.612 | 16.407 | 0.56938 | 0.18068 | 0.7222 |
| 2183 | trained_protocol/logistic | 469 | mmlu_near | 37.835 | 0.426 | 9.736 | 0.64710 | 0.22796 | 0.6196 |
| 2183 | trained_protocol/mlp | 467 | gpqa_diamond | 41.626 | 13.343 | 19.758 | 4.38659 | 0.44188 | 0.5087 |
| 2183 | trained_protocol/mlp | 467 | mmlu_broad | 55.580 | 4.920 | 7.873 | 2.46771 | 0.41711 | 0.5173 |
| 2183 | trained_protocol/mlp | 467 | mmlu_covered_tiny | 22.320 | 11.013 | 5.581 | 1.81194 | 0.27448 | 0.5556 |
| 2183 | trained_protocol/mlp | 467 | mmlu_near | 26.000 | 12.261 | 15.094 | 1.81882 | 0.31144 | 0.6332 |
| 2183 | trained_protocol/mlp | 468 | gpqa_diamond | 2.490 | 25.792 | 23.233 | 4.04290 | 0.28387 | 0.5651 |
| 2183 | trained_protocol/mlp | 468 | mmlu_broad | 62.220 | 1.720 | 23.352 | 2.17182 | 0.42732 | 0.4872 |
| 2183 | trained_protocol/mlp | 468 | mmlu_covered_tiny | 38.368 | 5.034 | 2.774 | 2.21933 | 0.24831 | 0.6111 |
| 2183 | trained_protocol/mlp | 468 | mmlu_near | 65.411 | 27.151 | 14.773 | 1.91741 | 0.40497 | 0.6100 |
| 2183 | trained_protocol/mlp | 469 | gpqa_diamond | 51.876 | 23.593 | 23.086 | 5.70952 | 0.49369 | 0.4620 |
| 2183 | trained_protocol/mlp | 469 | mmlu_broad | 80.517 | 20.017 | 18.906 | 2.22120 | 0.37240 | 0.5130 |
| 2183 | trained_protocol/mlp | 469 | mmlu_covered_tiny | 25.090 | 8.243 | 25.140 | 2.27117 | 0.30952 | 0.5556 |
| 2183 | trained_protocol/mlp | 469 | mmlu_near | 34.526 | 3.735 | 9.012 | 1.34666 | 0.30882 | 0.6531 |
| 2183 | trained_protocol/domain_moe | 467 | gpqa_diamond | 10.005 | 18.278 | 19.092 | 1.02017 | 0.24402 | 0.5239 |
| 2183 | trained_protocol/domain_moe | 467 | mmlu_broad | 39.990 | 20.510 | 23.339 | 0.81722 | 0.29939 | 0.5142 |
| 2183 | trained_protocol/domain_moe | 467 | mmlu_covered_tiny | 33.733 | 0.400 | 12.977 | 0.56255 | 0.18662 | 0.7222 |
| 2183 | trained_protocol/domain_moe | 467 | mmlu_near | 37.144 | 1.117 | 7.288 | 0.67427 | 0.23798 | 0.5829 |
| 2183 | trained_protocol/domain_moe | 468 | gpqa_diamond | 17.412 | 10.871 | 12.206 | 0.80341 | 0.23989 | 0.5045 |
| 2183 | trained_protocol/domain_moe | 468 | mmlu_broad | 47.677 | 12.823 | 17.322 | 0.77895 | 0.28717 | 0.4447 |
| 2183 | trained_protocol/domain_moe | 468 | mmlu_covered_tiny | 36.303 | 2.970 | 14.779 | 0.57557 | 0.19397 | 0.7222 |
| 2183 | trained_protocol/domain_moe | 468 | mmlu_near | 41.033 | 2.772 | 6.637 | 0.67418 | 0.23973 | 0.5841 |
| 2183 | trained_protocol/domain_moe | 469 | gpqa_diamond | 40.050 | 11.768 | 11.879 | 0.90940 | 0.30426 | 0.5221 |
| 2183 | trained_protocol/domain_moe | 469 | mmlu_broad | 48.106 | 12.394 | 16.698 | 0.76254 | 0.27978 | 0.4771 |
| 2183 | trained_protocol/domain_moe | 469 | mmlu_covered_tiny | 34.122 | 0.789 | 15.829 | 0.59670 | 0.18604 | 0.6667 |
| 2183 | trained_protocol/domain_moe | 469 | mmlu_near | 34.658 | 3.603 | 8.594 | 0.67980 | 0.23996 | 0.5791 |
| 2183 | trained_protocol/uniform_experts | 467 | gpqa_diamond | 17.930 | 10.353 | 9.011 | 0.64642 | 0.21712 | 0.5026 |
| 2183 | trained_protocol/uniform_experts | 467 | mmlu_broad | 44.195 | 16.305 | 19.850 | 0.72457 | 0.26546 | 0.5085 |
| 2183 | trained_protocol/uniform_experts | 467 | mmlu_covered_tiny | 43.324 | 9.991 | 23.863 | 0.61009 | 0.21014 | 0.6667 |
| 2183 | trained_protocol/uniform_experts | 467 | mmlu_near | 42.524 | 4.264 | 12.168 | 0.65152 | 0.22955 | 0.6277 |
| 2183 | trained_protocol/uniform_experts | 468 | gpqa_diamond | 16.642 | 11.640 | 10.461 | 0.65847 | 0.22106 | 0.4891 |
| 2183 | trained_protocol/uniform_experts | 468 | mmlu_broad | 45.614 | 14.886 | 18.543 | 0.71668 | 0.26167 | 0.5078 |
| 2183 | trained_protocol/uniform_experts | 468 | mmlu_covered_tiny | 43.362 | 10.029 | 25.832 | 0.60508 | 0.20750 | 0.7778 |
| 2183 | trained_protocol/uniform_experts | 468 | mmlu_near | 45.954 | 7.693 | 15.148 | 0.66264 | 0.23497 | 0.6140 |
| 2183 | trained_protocol/uniform_experts | 469 | gpqa_diamond | 26.683 | 1.600 | 3.383 | 0.61825 | 0.21126 | 0.4658 |
| 2183 | trained_protocol/uniform_experts | 469 | mmlu_broad | 47.064 | 13.436 | 17.155 | 0.71267 | 0.25967 | 0.4757 |
| 2183 | trained_protocol/uniform_experts | 469 | mmlu_covered_tiny | 43.080 | 9.747 | 25.516 | 0.61217 | 0.21042 | 0.7222 |
| 2183 | trained_protocol/uniform_experts | 469 | mmlu_near | 44.725 | 6.464 | 13.325 | 0.65838 | 0.23286 | 0.6272 |
| 2183 | trained_protocol/joint_readout | 467 | gpqa_diamond | 6.147 | 22.135 | 20.877 | 0.92545 | 0.25383 | 0.4991 |
| 2183 | trained_protocol/joint_readout | 467 | mmlu_broad | 43.294 | 17.206 | 21.394 | 0.74668 | 0.27569 | 0.4821 |
| 2183 | trained_protocol/joint_readout | 467 | mmlu_covered_tiny | 34.869 | 1.535 | 13.563 | 0.55839 | 0.18473 | 0.7778 |
| 2183 | trained_protocol/joint_readout | 467 | mmlu_near | 34.007 | 4.253 | 8.878 | 0.64275 | 0.22526 | 0.6372 |
| 2183 | trained_protocol/joint_readout | 468 | gpqa_diamond | 3.366 | 24.917 | 24.145 | 1.06832 | 0.26537 | 0.4876 |
| 2183 | trained_protocol/joint_readout | 468 | mmlu_broad | 39.167 | 21.333 | 26.511 | 0.78873 | 0.29477 | 0.4561 |
| 2183 | trained_protocol/joint_readout | 468 | mmlu_covered_tiny | 35.973 | 2.640 | 14.563 | 0.57523 | 0.19381 | 0.7222 |
| 2183 | trained_protocol/joint_readout | 468 | mmlu_near | 32.920 | 5.341 | 9.743 | 0.64728 | 0.22734 | 0.6404 |
| 2183 | trained_protocol/joint_readout | 469 | gpqa_diamond | 6.194 | 22.089 | 20.526 | 0.93219 | 0.25446 | 0.4980 |
| 2183 | trained_protocol/joint_readout | 469 | mmlu_broad | 43.608 | 16.892 | 21.580 | 0.75169 | 0.27818 | 0.4536 |
| 2183 | trained_protocol/joint_readout | 469 | mmlu_covered_tiny | 35.987 | 2.654 | 13.895 | 0.56984 | 0.19190 | 0.7778 |
| 2183 | trained_protocol/joint_readout | 469 | mmlu_near | 35.910 | 2.351 | 8.066 | 0.64205 | 0.22572 | 0.6304 |
| 2183 | source_rate | fixed | gpqa_diamond | 43.656 | 15.373 | 15.816 | 0.64585 | 0.22647 | 0.5000 |
| 2183 | source_rate | fixed | mmlu_broad | 43.656 | 16.844 | 20.567 | 0.72805 | 0.26735 | 0.5000 |
| 2183 | source_rate | fixed | mmlu_covered_tiny | 43.656 | 10.322 | 31.219 | 0.65874 | 0.23288 | 0.5000 |
| 2183 | source_rate | fixed | mmlu_near | 43.656 | 5.395 | 12.076 | 0.67131 | 0.23913 | 0.5000 |
| 2183 | source_subject_rate | fixed | gpqa_diamond | 43.147 | 14.864 | 15.455 | 0.64226 | 0.22471 | 0.5287 |
| 2183 | source_subject_rate | fixed | mmlu_broad | 43.656 | 16.844 | 20.567 | 0.72805 | 0.26735 | 0.5000 |
| 2183 | source_subject_rate | fixed | mmlu_covered_tiny | 48.980 | 15.647 | 27.427 | 0.62243 | 0.21551 | 0.7500 |
| 2183 | source_subject_rate | fixed | mmlu_near | 43.656 | 5.395 | 12.076 | 0.67131 | 0.23913 | 0.5000 |

### Selected heads and routing diagnostics

All selected head settings and source-dev scores:

```json
{
  "128__aligned_existing": {
    "logistic": {
      "config_value": 0.001,
      "dev_subject_mae_pp": 6.293350666949425,
      "dev_macro_nll": 0.8654352821991739
    },
    "mlp": {
      "config_value": 0.1,
      "epoch": 8,
      "dev_subject_mae_pp": 7.781076741903419,
      "dev_macro_nll": 0.960196233505088
    },
    "domain_moe": {
      "c": 0.0001,
      "gate_c": 0.001,
      "dev_subject_mae_pp": 8.327098191969297,
      "dev_nll": 0.6693515838627379
    },
    "uniform_experts": {
      "c": 0.0001,
      "dev_subject_mae_pp": 5.70326287860039,
      "dev_nll": 0.675383383675103
    }
  },
  "128__fixed_protocol": {
    "logistic": {
      "c": 0.0001,
      "dev_subject_mae_pp": 8.638195076593796,
      "dev_nll": 0.6615131459677287
    },
    "mlp": {
      "c": 0.1,
      "epoch": 4,
      "dev_subject_mae_pp": 7.0416291750440685,
      "dev_nll": 0.736819551823828
    },
    "domain_moe": {
      "c": 1e-05,
      "gate_c": 0.1,
      "dev_subject_mae_pp": 11.65124886671972,
      "dev_nll": 0.6792864910842571
    },
    "uniform_experts": {
      "c": 0.0001,
      "dev_subject_mae_pp": 5.561825363900631,
      "dev_nll": 0.679026259233316
    }
  },
  "128__trained_protocol": {
    "logistic": {
      "c": 0.0001,
      "dev_subject_mae_pp": 8.638195076593796,
      "dev_nll": 0.6615131459677287
    },
    "mlp": {
      "c": 0.1,
      "epoch": 4,
      "dev_subject_mae_pp": 7.0416291750440685,
      "dev_nll": 0.736819551823828
    },
    "domain_moe": {
      "c": 1e-05,
      "gate_c": 0.1,
      "dev_subject_mae_pp": 11.65124886671972,
      "dev_nll": 0.6792864910842571
    },
    "uniform_experts": {
      "c": 0.0001,
      "dev_subject_mae_pp": 5.561825363900631,
      "dev_nll": 0.679026259233316
    }
  },
  "2183__aligned_existing": {
    "logistic": {
      "config_value": 1e-05,
      "dev_subject_mae_pp": 4.9967162209803115,
      "dev_macro_nll": 0.6445647760398044
    },
    "mlp": {
      "config_value": 0.1,
      "epoch": 1,
      "dev_subject_mae_pp": 6.971799042899373,
      "dev_macro_nll": 0.6449668034347268
    },
    "domain_moe": {
      "c": 1e-05,
      "gate_c": 0.1,
      "dev_subject_mae_pp": 5.094132666764696,
      "dev_nll": 0.634148135761785
    },
    "uniform_experts": {
      "c": 0.0001,
      "dev_subject_mae_pp": 5.6786803272090625,
      "dev_nll": 0.6243362687537897
    }
  },
  "2183__fixed_protocol": {
    "logistic": {
      "c": 0.001,
      "dev_subject_mae_pp": 3.6479451117371884,
      "dev_nll": 0.6426659724455154
    },
    "mlp": {
      "c": 0.01,
      "epoch": 100,
      "dev_subject_mae_pp": 4.510551131639759,
      "dev_nll": 2.004793785769714
    },
    "domain_moe": {
      "c": 0.01,
      "gate_c": 0.001,
      "dev_subject_mae_pp": 3.6655266403040616,
      "dev_nll": 0.7157082866743858
    },
    "uniform_experts": {
      "c": 0.01,
      "dev_subject_mae_pp": 4.217485450283346,
      "dev_nll": 0.6774354940675881
    }
  },
  "2183__trained_protocol": {
    "logistic": {
      "c": 0.001,
      "dev_subject_mae_pp": 3.8426116358853206,
      "dev_nll": 0.6494026705464667
    },
    "mlp": {
      "c": 0.1,
      "epoch": 64,
      "dev_subject_mae_pp": 5.877970199917381,
      "dev_nll": 1.5702291254710972
    },
    "domain_moe": {
      "c": 0.001,
      "gate_c": 0.1,
      "dev_subject_mae_pp": 4.034756409277506,
      "dev_nll": 0.6381785407418793
    },
    "uniform_experts": {
      "c": 0.0001,
      "dev_subject_mae_pp": 6.474487736202637,
      "dev_nll": 0.6736071815115271
    }
  }
}
```

Mean gate weights and expert forecasts are retained for every run and suite in `reader_evaluate.json` under `head_diagnostics`. Full candidate grids and fit times are in `reader_heads.json`; these aggregates contain no raw examples.

### Integrity, cost, and reproduction

All 11 recorded checks passed, including unchanged official outcomes, source arrays, original result files and aligned query features; exact reuse of the aligned logistic/MLP predictions; and source-only fitting. The cached-prefix implementation was checked against a full forward pass and backpropagation into the soft tokens, while all backbone parameters remained frozen.

Reader validation: `{"backbone_frozen": true, "cache_full_cosines": [0.999977171421051, 0.9999666810035706], "original_prefix_cache_unchanged": true, "token_gradient_norm": 10.0432767868042}`.

Reader extraction/training: 1555.0 s; head fitting: 95.2 s, sequential stages on one A100-80GB. These are measured successful-stage durations, excluding cold starts and the failed timing-record attempt, not a deployment speedup estimate. No new solver answers were generated. The predictor adds a textual wrapper and four virtual tokens to prefill; its training label budget includes source development labels.

The first head-stage attempt stopped before target scoring because its duration field referenced `begin` instead of `beginning`. `reader_resume.py` applies exactly that timing-only correction, archives both original and executed source plus their hashes in remote `implementation_amendment`, and reuses the completed reader training. The original registered files remain unchanged.

Reproduce preparation and reader training with `modal run reader_experiment.py --stage prepare` and `modal run reader_experiment.py --stage readers`, then run the corrected head/evaluation stages with `modal run reader_resume.py`. Regenerate this report with `python build_report.py`. Raw prompts, arrays and weights remain under the parent Modal run’s `predictor_protocol` directory. The registered design is `reader_protocol.json`; code and dependency hashes are recorded in remote `registration.json`.
