# Joint MoE: training, routing, and transfer diagnostics

2026-12-01. Replayed 144 saved checkpoints and decomposed 72 in detail; 0 new training runs, answers, or labels. The following diagnoses causes after inspecting results; original primary comparisons and official scores retain their original values.

**Main finding: overfitting and transfer routing amplify each other. A code expert receives almost no corrective gradient on knowledge training questions yet receives GPQA routing weight; its GPQA predictions have extrapolated to about 98%. Development selection based only on source-group mean scores has difficulty identifying this problem.**

![Training, gate, and GPQA prediction curves](debug_curves.png)

## 1. Training happened, but the useful phase was short

Warm initializes from same-budget pooled LR plus small perturbations; below, weight_decay=.01, averaged over three seeds. NLL and score AE equally weight five source groups.

| Epoch | Train NLL | Dev NLL | Dev score AE (pp) |
|---:|---:|---:|---:|
| 0 | 0.627 | 0.634 | 5.21 |
| 5 | 0.522 | 0.616 | 5.55 |
| 10 | 0.451 | 0.656 | 8.71 |
| 25 | 0.305 | 0.720 | 6.46 |
| 50 | 0.194 | 0.899 | 10.78 |
| 200 | 0.048 | 1.443 | 9.29 |

Dev NLL improves at epoch 5; clear divergence begins by epoch 10. Cold and MLP show train/dev gaps in the same direction. The earliest save interval is 5 epochs, so current records can locate the change only within this interval.

## 2. What the gate and experts actually learned

For a Bernoulli mixture, let `g_k=gate`, `p_k=expert`, and `p=sum(g_k*p_k)`. After observing label y, that expert’s responsibility is

`r_k = g_k p_k^y (1-p_k)^(1-y) / [p^y (1-p)^(1-y)]`.

The corresponding logit gradients are `dL/da_k=g_k-r_k` and `dL/de_k=r_k(p_k-y)`. Training therefore requires only correct combined predictions; this loss does not guarantee expert semantics or behavior in new domains. When a class of training questions is barely routed to an expert, its corrective signal on that class also approaches zero.

Observed results show stable code/knowledge separation alongside seed differences. For the selected early warm model, code gate entropy is near 0, MMLU about 0.21, and GPQA about 0.67 (uniform three-way routing is 1.10). Expert prediction disagreement outside their respective routing coverage grows with training.

The most severe GPQA overestimate comes from cold/.01/epoch25, the supplementary trained-only score selection. The table identifies the **code expert with the most training responsibility**; expert indices do not correspond across seeds.

| Seed | Expert index | Code share of this expert’s training responsibility | Its predicted GPQA score | GPQA mean gate weight on it | Final GPQA prediction |
|---:|---:|---:|---:|---:|---:|
| 467 | 2 | 99.99% | 97.81% | 49.31% | 68.26% |
| 468 | 0 | 99.31% | 97.16% | 45.70% | 58.62% |
| 469 | 2 | 100.00% | 98.29% | 20.89% | 69.59% |

Actual GPQA is 28.19%. These code experts receive almost all training correction from 192 code questions, with little contribution from the other knowledge questions, yet receive about 39% mean gate weight on GPQA. Diagnostically removing this expert and renormalizing the remaining gates lowers the three-seed mean prediction from 65.49% to **43.65%**. Overestimation is greatly reduced, while extrapolation by the remaining experts is still high.

Another control shows that the gate itself matters: uniformly mixing the early warm model’s trained experts on CRUX would predict 61.29%; the learned gate lowers this to 34.93%, versus an actual 34.38%. The repair therefore needs to address both out-of-distribution routing and expert constraints. Expert removal is an intervention to locate the cause and does not count as a new method score.

## 3. Current development selection is unstable and does not simulate deployment transfer

Training BCE uses per-question labels; dev score AE retains only each group’s `|mean(p-y)|`. Within-group overestimates and underestimates can cancel, and permuting per-question predictions within a group does not change it. The 232 dev labels ultimately form only five group means, two with 32 labels each. For a 32-question sample with success rate near half, the simple-random-sampling standard error is about 9pp.

| Candidate | Dev score AE (pp) | Dev NLL | Query score MAE (pp) |
|---|---:|---:|---:|
| Warm/.1/epoch5 | 5.548 | 0.616 | 7.109 |
| Cold/.01/epoch25 | 5.328 | 0.752 | 12.276 |

Across 1,000 source-grouped paired resamples of the same dev questions, score selection returns to warm initialization 38.7% of the time, selects warm epoch 5 25.7%, and cold epoch 25 16.8%; selections spread across other epochs too. NLL selection stays at warm epoch 5 in 81.0%. The fixed cold25 versus warm5 score-difference 95% interval is [-2.36,+2.76]pp, while cold’s worse NLL persists in every resample. Intervals reflect only sampling variation in these dev questions, excluding uncertainty from changing the training set.

The primary objective remains query score-estimation error. This motivates improving transfer development sets and selection stability rather than changing the primary objective to NLL; per-question NLL can identify candidates that already clearly overfit.

## 4. GPQA differs substantially from training questions in the current representation

Using 2048-dimensional features after the same frozen scaler, compute Euclidean distance from each question to its nearest training question; training questions exclude themselves.

| Data | Median nearest-training-question distance |
|---|---:|
| Train | 25.09 |
| Source dev | 24.56 |
| MMLU query | 38.02 |
| GPQA query | 52.40 |
| CRUX query | 26.29 |
| MBPP query | 15.38 |

Source dev largely continues train’s geometric coverage; GPQA is farther away. Distance describes differences in the current representation and does not directly attribute proportions to question semantics or prompts. Combined with expert extrapolation and the routing intervention, the current explanation is that same-domain dev fails to expose transfer errors in time.

## 5. Neural-model regularization was not aligned with the strong baseline

The current LR objective can be written as `weighted_mean_BCE + lambda/2 * ||w||²`, where `lambda=1/(C*n)=1/(.0001*2015)=4.96`, with no intercept penalty. AdamW decay is an update rule and its numeric value cannot be equated directly with this lambda.

During actual training, warm’s total three-expert weight norm grows from about 0.17 to about 0.70 at epoch 5 and about 8.78 at epoch 200. The strongest current decay=1.0 alone produces about 8.6% shrinkage over the first 5 epochs/90 steps; the two smaller settings produce about 0.09% and 0.90%. Observed weight growth and train/dev divergence support prioritizing explicit regularization and update magnitude.

Equal weighting of five source groups gives 192 code training labels 40% of BCE weight; each code question has about 7.3 times an engineering question’s weight. The Kish weight-concentration metric is 987.6 (2,207 total rows), describing information concentration after weighting rather than the number of independent questions. This weighting rule is the same for all methods; routed code experts still have very little actual question coverage.

## Priorities and testable expectations

1. **First constrain departure from the strong baseline.** On the same data, compare explicit L2, smaller updates, or constrained residuals with LR as the shared component; fix a minimal comparison before fitting. Expect a smaller train/dev gap, delayed expert saturation and hard routing, and less seed disagreement on GPQA. If source dev improves but transfer bias remains, continue addressing coverage.
2. **Make development tasks simulate unseen question sets.** Add independent task sources and hold out whole task types for dev; keep official query identities isolated. All methods continue using the same label budget, selecting by cross-task score MAE with NLL helping exclude clear overfitting. Expect development selection to better anticipate unseen-task error rather than fit the existing five means more precisely.
3. **Add independent coverage.** Code experts are supervised almost entirely by 192 questions, and GPQA-related representations lack coverage. Adding related but independent question groups is more direct than repeating existing trajectories; give LR, MLP, and MoE the same additional budget.

These three follow-up actions are ordered by the located problems; this round completes diagnosis only, without adding training branches.

## Reproduction and verification

- Original frozen code, input, and parent-experiment hash checks passed. The maximum dev-score replay difference across 144 checkpoints was 0.0000033pp; maximum NLL difference for epoch≤25 was about 1.5e-7. For late saturated models, CPU/GPU float32 replay had maximum NLL difference 0.000355; original curves retain original GPU records.
- Component probabilities and responsibilities use float64/log-space; correlations for zero-variance experts are null. Original per-question arrays, predictions, and weights remain only on Modal.
- [Diagnostic protocol](debug_protocol.json), [aggregate data](debug_components.json), [run code](debug_components.py). Successful Modal run `ap-JDnHcy8oZ0XWpS6ZMBYqA6`; checkpoint replay and bootstrap took about 12.1 seconds, excluding startup.

```sh
modal run experiments/task_information/benchmark_specific/score_confirmation/joint_training/debug_components.py
python3 experiments/task_information/benchmark_specific/score_confirmation/joint_training/build_debug_report.py
```
