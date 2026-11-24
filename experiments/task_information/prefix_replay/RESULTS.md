# Prefix replay: early prediction from the target model's actual answer

**Question.** Does a short prefix of the target model's real answer make the same rollout's final official outcome easier to predict than the prompt alone?

**Decision: the registered K=32 gate failed. Do not expand this into a larger or adaptive-prefix study from the current evidence.** K=128 shows a secondary point-estimate improvement, but its early-panel intervals include zero and most responses have completed by that point.

## Registered design

- Frozen Qwen3-1.7B, exact original official MMLU-Pro prompts and 1,692 saved deterministic rollouts. No new generation.
- Observe the final normalized hidden state after 0, 8, 32 or 128 re-tokenized response tokens. K=0 uses the exact cached prefill baseline.
- Fit an independent standardized L2 logistic head for each K on the same 600 mixed training rollouts. Select C on the same 180 source-dev rollouts; lock all predictions before reading the 512 biology/physics outcomes.
- The target is the **same run's official binary outcome**, not a question's success probability across new rollouts.
- The all-rollout panel contains 512 previously viewed held-out questions. The common-early panel contains the 194 rollouts still unfinished after 128 tokens: 42 biology and 152 physics. All suites are regression evidence, not fresh confirmation.
- Registered primary contrast: K=32 versus K=0 on common-early macro NLL and macro AUROC. Continue only with at least 0.010 NLL improvement and 0.020 AUROC improvement, without an all-rollout NLL degradation above 0.010.

## Results

Each cell is **macro NLL / macro AUROC / macro absolute score error in percentage points**. Lower is better except AUROC.

| Panel | Constant | K=0 prefill | K=8 | K=32 | K=128 |
|---|---|---|---|---|---|
| All rollouts (512) | .706 / .500 / 8.29 | .690 / .641 / 9.98 | .700 / .586 / 8.21 | .745 / .543 / 11.39 | **.643 / .683 / 5.42** |
| Common early (194) | .671 / .500 / 5.54 | .646 / .629 / 4.64 | .667 / .573 / 5.47 | .646 / .614 / **2.22** | **.628 / .670** / 5.31 |

Paired common-early contrasts versus K=0:

| Prefix | ΔNLL [95% interval] | ΔAUROC [95% interval] |
|---|---:|---:|
| K=8 | +.0214 [−.0320, +.0754] | −.0559 [−.1838, +.0715] |
| K=32 | +.0001 [−.0568, +.0598] | −.0157 [−.1427, +.1125] |
| K=128 | −.0181 [−.0814, +.0392] | +.0409 [−.0936, +.1791] |

## Interpretation

- Eight tokens hurt both probability loss and ranking. Thirty-two tokens leave NLL essentially unchanged and slightly reduce AUROC; the registered primary hypothesis is not supported. K=32 improves average score error despite worse ranking, another reminder that these endpoints are not interchangeable.
- K=128 is the only positive point-estimate information signal, including on the 194 unfinished rollouts. It is not statistically resolved in this pilot and should be treated as a secondary observation, not a successful confirmation.
- Completion is a major confounder for the full-population K=128 gain: 318/512 responses have at most 128 tokens. The common-early panel removes that particular source of completed-answer information, but is smaller and dominated by physics.
- The dev sweep does not independently favor prefixes: selected dev macro NLL is .624 for K=0, .672 for K=8, .642 for K=32 and .625 for K=128.
- The experiment therefore does not establish that a short real-answer prefix repairs the prefill head's cross-category prediction. It also does not rule out a different representation, longer reasoning process, or run-specific signal at another horizon; those would require a distinct hypothesis rather than an unbounded sweep.

## Verification and provenance

- Extraction took 83.2 seconds on one A100-80GB. There were zero new solver rollouts.
- Causal replay smoke cosine: 1.0000001. Mean K=0/source-prefill feature cosine: .99995. Final K=0 fit uses the exact cached source array; its max absolute logit difference from the original baseline is zero.
- All 11 artifact, ordering, causality, replication and panel checks pass. Local unit tests: 4/4.
- Raw prompts, answers, labels, hidden states and fitted heads remain on Modal under `/runs/cs467-prefix-replay-20261120-v1`. Local files contain code, protocol and aggregate results only.
- Runtime repairs are preserved: transformers argument compatibility, version-string serialization, exact cached K=0 baseline, and reporting completion for registered secondary contrasts. The original replay-K0 fit and results remain in the remote `numerical_replay_k0` archive.
- Limitations: one solver, one benchmark, deterministic single rollouts, previously viewed category shifts, re-tokenized saved response text, and a small common-early panel. No cross-source behavior or fresh-question confirmation is claimed.

[Protocol](protocol.json) · [Data audit](audit.json) · [Extraction](extract.json) · [Fit lock](fit.json) · [Full metrics](results.json) · [Verification](verification.json)

Reproduce from the repository root:

```sh
bash experiments/task_information/prefix_replay/run.sh
```
