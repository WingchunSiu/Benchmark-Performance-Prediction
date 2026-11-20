# Jev direction pilot — 2026-10-04

65 real API requests (one smoke, 64 experimental); resolved model `jev-1.13.0`.
Reported usage: 43,698 input tokens, 1,791 output tokens. Sum of client request times: 13.38 seconds. These short synthetic/public inputs do not establish production latency. Dollar cost was not verified.

Credentials are read privately from `/Users/michaelx/research/soco/.env`. They are never saved in artifacts. Only synthetic examples and public GSM8K prompts/training outcomes were sent; no SOCO repository content was sent. No target-model API calls were made.

## Results and interpretation

| Experiment | Result | Interpretation |
|---|---|---|
| Preference transfer | 16/16 choices match intended synthetic policies; all 8 opposite-history pairs flip correctly | Basic explicit preference transfer is already easy for Jev. It does not motivate training another model by itself. |
| Active question selection | 7/8 maximize exact one-step entropy reduction | The API can choose informative questions on simple tables. Ordinary code is the exact optimal baseline here. These are not eight independent tasks: four uniform-prior cases repeat one structural pattern with order changes. |
| Target success prediction, zero-shot | Brier 0.063775 after numeric label audit | Some apparent signal, insufficient evidence of target-specific knowledge. |
| Target success prediction, eight examples + training prior | Brier 0.066256 | Worse than zero-shot on this tiny sample. This arm confounds demonstrations and base-rate information. |
| Constant audited training prior, 0.968 | Brier 0.082924 | Weaker overall here, but better after removing the single most influential question. |

Brier scores are means of `(predicted probability - actual binary outcome)^2`, averaging within each question then across questions; lower is better. Five trajectories per question are correlated through the shared question; the unit for uncertainty should be the question, not 80 independent examples.

### Preference task

Eight hand-written domains, each with two opposite user histories and a no-history control (24 calls). Histories describe preferences in another domain, e.g. choosing code over analogy for caching, then choosing a style of explanation for database indexes. Both candidate answers are valid. Gold labels encode the author's intended synthetic preference; actual people need not transfer preferences this consistently.

A history-blind prediction gets exactly 8/16 on the balanced opposite-user pairs. Jev gets 16/16. Options were shuffled, but labels a/b are stable semantic keys; this is not a rigorous position-bias study. No ambiguous preferences, long histories, or evolving preferences were tested.

**Decision:** do not pitch simple preference conditioning as a model improvement. A follow-up would need real held-out-user data and a concrete constraint such as sparse feedback or changing conditional preferences. This pilot does not validate that harder extension.

### Active query task

Eight items with Boolean properties and known prior weights. Candidate questions reveal one property. The oracle computes binary entropy of the yes-probability. Jev chooses the optimal question in 7/8 cases; its error is `active_4`, choosing red rather than metal under skewed priors. A fixed red-question baseline achieves 6/8; exact arithmetic achieves 8/8.

**Decision:** useful as a behavioral demonstration, weak as a project in this form. A neural policy needs natural-language uncertainty or costly semantic inference to justify itself. Once candidate partitions and priors are explicit, implementing entropy directly is preferable. No multi-turn policy or downstream task performance was measured.

### Success prediction task

Source: [CoffeeGitta/difficulty-gsm8k-generations](https://huggingface.co/datasets/CoffeeGitta/difficulty-gsm8k-generations), configuration `Qwen--Qwen2.5-Math-1.5B-Instruct`.

Sixteen test indices sampled without inspecting outcomes, seed 467; five saved target responses each. First 100 training rows supply the baseline and a random eight-example demonstration set. Training pool is not a representative random sample. Train/test problem IDs are checked disjoint. Jev sees the exact target prompt, model name, temperature 0.7 and maximum length 3000, but never the test answer or test outcomes.

This is a **1.5B target proxy**, not a validation that a smaller model predicts a larger frontier model. Jev's relative model size is not established. The target snapshot/backend identity and possible pretraining contamination are not controlled by this pilot.

The original labels imply 72/80 successes; the conservative numeric audit finds 73/80. It also changes the training prior from .966 to .968. Original-label Brier scores were .065275 (zero-shot), .071506 (examples), and .094356 (prior). Original-label question bootstrap, 10,000 draws, gives a zero-minus-prior Brier difference interval of approximately [-.1142, .0205], crossing zero.

**Influential example:** research funding for 5 initial months, followed by 45 months at a higher monthly rate. Jev assigns .56 zero-shot and .71 with examples. Source labels say 0/5; one generated final answer is actually correct, so the audited rate is 1/5. The model commonly confuses the initial five-month budget with a monthly budget. This is a plausible semantic difficulty signal. It is not evidence that Jev knows this particular target's internals.

Removing this question as a *post-hoc sensitivity check*, not as a preferred evaluation, reverses the ranking: Brier .04872 (zero-shot), .04267 (examples), .03846 (constant prior). The apparent advantage is therefore fragile. Do not describe it as a validated predictor.

**Label audit:** two clear false-negative labels among the inspected 580 trajectories: `40.00` vs `40` in training, and `1450000` vs `1,450,000` in testing. The script normalizes only simple numeric final boxed answers; other answers retain source labels. The upstream cause was not inspected, so formatting is a likely explanation rather than a verified implementation diagnosis. Original records are retained unchanged. Few-shot prompts used original labels, before this audit.

**Decision:** of these tested directions, this remains the most direct supervised class project, but first test whether prediction captures more than general problem difficulty. Use the same held-out questions with two target models, compare a difficulty-only predictor with a target-conditioned predictor, and include a target-identity swap diagnostic. Use existing public rollouts, audit labels, and ensure enough failures. Fit on train, choose settings on dev, and reserve a new test set: these 16 questions are exploratory development data now.

## Class-project fit

A concrete trainable route is a pretrained small transformer with a decision interface, optionally general decision SFT followed by target-outcome specialization. Compare base-only specialization with that two-stage route rather than assuming general decision SFT is necessary. Start with one target for the required baseline + neural method; treat a second target as the diagnostic extension if resources allow. Include a constant-rate baseline and a simple text-feature predictor. Keep manual error analysis and a refinement beyond hyperparameter tuning. This pilot neither trains a student nor validates a final novel method.

Native multimodal decision making was not tested. No vision conclusion follows from the text experiments.

## Files and reproduction

- `pilot.py`: preparation, private credential loading, bounded requests, original-label analysis.
- `manifest.json`: all experiment prompts, labels, seed and baseline, saved before experimental requests.
- `responses.jsonl`: exact requests and API responses without authorization headers.
- `public_data.json`: original public rows, including trajectories.
- `analysis.json`: original-label results.
- `audit.py`, `label_audit.json`: conservative label audit and recalculated scores.

To recompute without any API calls:

```sh
python3 pilot.py analyze
python3 audit.py
```

`python3 pilot.py run` resumes the existing manifest and skips completed IDs. It makes no further calls when all 64 are present. Do not delete the log casually: the request budget is enforced against the local log, not an account-wide quota. `prepare` downloads public data and overwrites the manifest; do not rerun it to silently change a completed experiment. No automatic API retries are made.
