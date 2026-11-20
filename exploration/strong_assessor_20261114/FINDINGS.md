# Strong prompted assessor: completed pilot

November 14, 2026, America/Los_Angeles. GPT-6.1 Sol with high reasoning effort
completed 160 forecasts: two conditions on the same 80 official Qwen3-1.7B
outcomes. Estimated uncached API cost is $1.844. All requests returned valid
probabilities; there were no API failures or fallback forecasts.

The main finding separates ranking from probability scale. The strong assessor
has a higher within-subject AUROC point estimate than the original solver-state
head, but substantially overestimates success in every sampled subject.
Training-history context reduces that overestimate and improves NLL. The
original head still has the lowest probability loss and subject-score error.

## Fixed comparison

The [design](DESIGN.md) selects ten questions per subject from the previously
inspected 660-question suite using an identity-only seeded shuffle. Eight
subjects are represented. This is a retrospective pilot, not fresh independent
confirmation or a full-benchmark score. Each subject has only ten examples.
All selections and both request conditions were fixed before assessor inference.

Both conditions provide the exact official target prompt, Qwen3-1.7B identity,
weight revision and answering policy. The direct condition supplies no historical
outcomes. The history condition adds success counts from 2100 training outcomes
and six nearest training examples selected by training-fitted TF-IDF similarity,
without label-based retrieval. Each example provides its question/options and
observed binary outcome. Neither condition sees the target question's reference
answer or generated answer. Official demonstrations remain in the prompt.

The assessor is not fine-tuned. The history condition exposes a summary plus
six examples, whereas the retained head was fitted on all 2100 outcome pairs.
This compares concrete forecasting recipes and costs. There is one API response
per question/condition, four concurrent requests and an 8192-token output cap
that includes reasoning. No GPU or new target-solver rollout was needed.

## Results on the identical 80 questions

| Method | NLL ↓ | Subject-score MAE (pp) ↓ | Within-subject AUROC ↑ |
|---|---:|---:|---:|
| Global training rate | 0.6909 | 18.75 | 0.500 |
| Domain training rate | 0.7129 | 19.86 | 0.500 |
| TF-IDF | 0.7004 | 17.10 | 0.583 |
| Retained solver-state linear | **0.6538** | **15.99** | 0.617 |
| GPT-6.1 Sol, direct | 1.0354 | 36.78 | **0.783** |
| GPT-6.1 Sol, with history | 0.8901 | 32.61 | 0.777 |

Direct-minus-linear NLL is +0.3816, with paired 95% interval
[+0.1530,+0.6188]. History-minus-linear is +0.2363
[+0.0217,+0.4529]. History-minus-direct is -0.1453
[-0.2174,-0.0804], and its score-MAE change is -4.17 pp
[-6.18,-2.05]. These are question-bootstrap intervals within the eight fixed
subjects, conditional on the saved predictions.

The observed overall success rate is **46.25%**. Direct forecasting predicts
**83.03%**, and history forecasting predicts **78.86%**. Both overestimate all
eight subject scores. For example, biology is 60% observed versus 90.35% direct
and 89.30% history; chemistry is 40% versus 80.60% and 77.80%.
See the [subject plot](figures/subject_scores.png) for all eight categories.

The math subset has one success out of ten and computer science has two.
Those identities remain in the comparison. The small class counts make
subject-level ranking estimates especially sensitive. The AUROC improvement
is a useful pilot signal to investigate together with the clear upward
probability bias. It does not require replacing the original probability
predictor with these uncalibrated forecasts.

A post-fit descriptive paired bootstrap within each subject/outcome class gives
direct-minus-linear AUROC +0.1660 [0.0181,0.3024] and history-minus-linear
+0.1600 [0.0179,0.2941]. History-minus-direct is -0.0061
[-0.0564,+0.0439]. This calculation conditions on the observed class counts;
the subject with one success provides little information about positive-class
variation. It is reported separately from the prospectively specified NLL/score
comparisons. The [audit](audit.json) also confirms exact selected-question
alignment and reproduces the old full-660 NLL/MAE anchors; all five additional
checks pass without changing any prediction.

## Research interpretation

This is a different result from the frozen 0.6B semantic encoder comparison.
A strong prompted LLM supplies useful-looking relative question rankings, while
its numerical forecasts are far too optimistic for this target/policy. Historical
context changes the probability scale in the helpful direction, with little
change in overall ranking. The measured gains from history and the remaining
bias should both remain visible in the research story.

A focused next candidate is to keep the strong assessor and prompt fixed and
learn a small global probability calibration using a separate development set.
That would test whether the ranking signal can yield useful probability and
score forecasts. A future confirmation set must be fixed without using its
outcomes; this pilot does not tune a calibrator, change a prompt, or select
individual subjects. No further assessor run or calibration has been launched.
The original head remains the main system while the assessor branch stays open.

## Cost, integrity and artifacts

Direct forecasting used an estimated $0.832 for 80 requests, with mean request
latency 17.01 seconds and 677.4 reasoning tokens per request. History forecasting
used $1.012, with mean latency 16.78 seconds and 640.4 reasoning tokens. Total
usage is 379,665 input tokens and 108,461 output tokens, including 105,421
reasoning tokens. Inference-stage wall time was 1151.5 seconds including
scheduling and artifact commits. Costs charge every input token at the uncached
standard rate; actual invoiced costs can differ. The synthetic API compatibility
request is separate and cost below $0.001 by the same rate estimate.

Eight primary integrity checks passed: source/prediction hashes, request counts,
subject counts, finite predictions, input-lock chronology, training-only history,
and reading labels only after the prediction lock. All baseline outcomes and
scores remain unchanged. A runtime-only Modal secret-dependency repair occurred
before any benchmark API request, with the original manifest/source archived.
The provider returned the requested model ID on every response. There is no
dated model snapshot in the run; exact payloads, IDs, timestamps and usage remain
recorded. This matters when repeating an API-based experiment later.

Raw requests, responses, examples and per-question arrays stay on Modal volume
`cs467-public-outcomes-20261023`, run
`/runs/cs467-strong-assessor-20261114-v1`. The main app completed:
`ap-8aXKId0oCtlQRai4wYy5YI`. Local artifacts contain aggregates, source, hashes
and two figure sets exported as PNG/PDF/SVG.

See [complete metrics](RESULTS.md), [machine-readable results](evaluate.json),
[comparison figure](figures/assessor_comparison.png), and
[subject forecasts](figures/subject_scores.png).
