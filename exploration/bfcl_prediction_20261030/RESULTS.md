# Predicting multi-turn success before the first action
30 October 2026. Completed using public Qwen3-8B BFCL outcomes and new initial-prompt vectors. No new agent rollouts.

The experiment finds a modest initial prediction signal. Training on BFCL substantially improves the probability scale relative to the previous full-data math predictor. Against a baseline that simply predicts the BFCL training success rate, the improvement in individual probability predictions is small. The strongest practical finding is that identical initial prompts can correspond to different execution environments and different eventual task outcomes.

## Experiment

The primary collection contains 200 ordinary and 200 long-context conversations. Two additional 200-record categories test missing functions and missing parameters. All outcomes come from the pinned public archive. The scoring target is successful completion of the whole conversation.

Training uses 240 primary records, development uses 78, and the independent primary test uses 82 (41 ordinary and 41 long-context). Variants of the same scenario stay in one split. Identical initial prompts across scenarios are also grouped, yielding 199 independent scenario groups across the collection. The primary training set contains 120 scenarios.

The only input is the initial system/tool description and first user request. Qwen3-8B reads that input in thinking mode; features are the last prompt position at raw layer 24 and the normalized final layer 36. The model generates no answer during feature extraction. The model weights stay fixed. Small linear heads and baselines are fitted on CPU.

Reconstructed token counts match all 763 archived first requests with surviving logs. Thirty-seven long-context records lost their logs after a context-limit error; their initial prompts are recovered from verified matching base tasks. Features use pinned released Qwen3-8B weights; the archive identifies the model but does not specify its weight revision.

## Held-out prediction results

Qwen succeeds on **32/82 test conversations (39.0%)**. Every row below uses those same test records.

| Predictor | Mean forecast | Forecast error (pp) | NLL ↓ | AUROC ↑ |
|---|---:|---:|---:|---:|
| Math training-rate constant | 91.8% | +52.8 | 1.558 | 0.500 |
| Existing mixed-math layer 24 | 47.2% | +8.1 | 0.682 | 0.555 |
| Existing full-math layer 24 | 89.2% | +50.1 | 1.701 | 0.390 |
| Existing full-math final layer | 77.7% | +38.6 | 1.010 | 0.576 |
| BFCL training-rate constant | 30.8% | -8.2 | 0.684 | 0.500 |
| BFCL text-feature predictor | 32.8% | -6.2 | 0.695 | 0.497 |
| BFCL length-feature predictor | 32.7% | -6.4 | 0.691 | 0.526 |
| BFCL-trained layer 24 | 32.4% | -6.6 | 0.668 | 0.609 |
| BFCL-trained final layer (development-selected representation) | 31.8% | -7.2 | 0.673 | 0.577 |

A percentage point (pp) is the difference between two percentages. NLL is a loss that scores predicted probabilities; lower is better, and it is not a percentage accuracy. AUROC measures how often a successful case receives a higher score than an unsuccessful case, counting ties halfway; 0.5 is random ordering.

The development set selected the final-layer representation. Layer 24 has the better test score in this run; both are reported. The length-feature baseline had the best development loss among all newly fitted methods, but its test loss is 0.691. All settings were fixed before test scoring.

The BFCL-trained final-layer head lowers test NLL from 0.684 for the BFCL constant to 0.673, a 1.5% relative reduction. The paired scenario-bootstrap interval for that difference is −0.050 to +0.030. Layer 24 reaches 0.668, a 2.3% relative reduction. This is a small gain with substantial sampling uncertainty, rather than the large data improvement seen in the earlier math study.

The previous mixed-math predictor transfers better than the previous full-data math heads: it forecasts 47.2% and has NLL 0.682. This is close to the constant baseline in probability loss. Source-specific BFCL training is most visibly useful for correcting the full-data math predictor's 77.7% forecast.

## What the predictors do across execution settings

| Held-out group | Conversations | Actual success | BFCL final-layer forecast | BFCL layer-24 forecast |
|---|---:|---:|---:|---:|
| base | 41 | 51.2% | 31.8% | 32.4% |
| long_context | 41 | 26.8% | 31.8% | 32.4% |
| miss_func | 41 | 34.1% | 31.9% | 32.2% |
| miss_param | 41 | 29.3% | 31.3% | 31.6% |

The two primary groups receive almost identical forecasts. This is explained by their inputs: **195 of 200 paired tasks have identical initial prompts**, despite later receiving different tool results. Across these 195 pairs, ordinary tasks succeed 42.1% of the time and long-context tasks 27.2%. Fifty-nine pairs have different observed outcomes (44 ordinary-only successes, 15 long-context-only successes). Individual paired disagreements also include sampling variability.

Among the 40 identical-input pairs in the held-out split, ordinary success is 52.5% and long-context success is 27.5%. A deterministic predictor given the same input necessarily assigns the same probability to both. That probability describes the mixture of execution conditions represented in training. To forecast those conditions separately, the input needs a description of the condition known before execution.

### Context capacity is an important execution variable

All 37 archived inference errors are context-limit failures in the long-context category. Example errors show requests exceeding a 39,960-token context capacity. On the 158 identical-input pairs where the long-context run has no such error, observed success is 36.7% for ordinary tasks and 33.5% for long-context tasks. This is a descriptive subset selected by an observed outcome; it shows where much of the recorded gap is concentrated.

The initial prompts are only 3,820–9,433 tokens across the collection. Long conversations and tool results can later exhaust the budget even when the initial request fits comfortably.

### Initial task information is incomplete for whole-conversation forecasting

The primary tasks have a median of four user turns. Their recorded executions have a median of nine model steps among records retaining logs. Later user turns can introduce new objectives. The initial vector represents the first request, while the label grades the whole conversation.

A fixed random development audit reviewed five failures and five successes (eight distinct scenarios). Examples:

- A travel run recovered from an airport-code error and made the booking, then failed a later invoice request by returning booking history instead of the invoice.
- A file task initially found the Python file, then failed the later request to locate matching content inside it.
- A short stock-list request led to a context-limit failure as execution continued.
- Successful runs included checking vehicle prerequisites before starting, watchlist updates, and travel/identity workflows.

These examples identify two concrete sources of uncertainty at the start: the amount of information the environment will return and the later requests the user will introduce.

## Where there is useful signal

On ordinary held-out conversations, layer 24 has AUROC 0.669, versus 0.548 on long-context tasks. Across the primary test, its lowest predicted-probability fifth has 23.5% observed success; its highest fifth has 50.0%. This is an exploratory description of the reported layer-24 result; the final-layer head was selected using development data.

The predictors learn only a narrow probability range from 240 training labels. Development loss worsens when regularization is relaxed: final-layer NLL is 0.666 at C=0.0001 and 1.489 at C=0.1. Larger C permits larger weights. More flexibility in the same small training set therefore does not help development performance.

## Recommended next experiment

Keep prediction before the first action. Test whether providing a small description of known execution conditions improves forecasts: environment configuration, context capacity, and tool-output handling policy. Those descriptors must be available before execution, not derived from the eventual trajectory. This directly targets the ordinary/long-context distinction that the current prompt cannot express.

Also align the target with the goal available at prediction time. The same BFCL traces could support a follow-up experiment on completing the initially stated request through multiple tool interactions, using per-turn scoring where recoverable. A second option is a fixed-goal agent benchmark in which the whole objective is supplied at the start. This preserves the practical question: estimate the chance of finishing a known task before paying for execution.

Expand training after fixing those input/target choices. Keep the present grouped test results as the baseline for any later revision. No model was retuned on these test outcomes.

## Compute and reproducibility

- Modal H100 feature extraction: 211.3 seconds of measured forward-pass work for 484 unique prompts (3,269,759 input tokens); model startup is additional.
- CPU fitting and frozen-model predictions: 3.88 seconds inside the fitting routine.
- New solver rollouts: zero.
- Primary sources: [BFCL mechanics](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html), [public results](https://github.com/HuanzhiMao/BFCL-Result/tree/cadd76a8dc62984e7bf15ecaf358f070bae745cc/2025-12-16).
- Local artifacts: `PROTOCOL.md`, `prepare.json`, `fit.json`, `evaluate.json`, `behavior_details.json`, `verify.json`, `experiment.py`, `remote_run.py`.
- Cloud raw records, features, predictions, weights and audit: `/runs/cs467-bfcl-prediction-20261030-v1` on volume `cs467-public-outcomes-20261023`.

## Development selection details

| Method | Selected C | Development NLL |
|---|---:|---:|
| BFCL-trained layer 24 | 0.0001 | 0.6747 |
| BFCL-trained final layer (development-selected representation) | 0.0001 | 0.6665 |
| BFCL text-feature predictor | 1 | 0.6690 |
| BFCL length-feature predictor | 10 | 0.6634 |
