# Prediction heads, adapted copies, and Jev routing

Date: 2026-10-25. This review reads our proposal and public project documentation. No router was installed or invoked, and no external inference requests were made.

## The architecture choice

Our current `proposal/main.tex`, Proposed Method section, specifies a separate copy of a fixed solver. It receives general decision training and then training on the original solver's outcomes. Both stages change the copied transformer with LoRA. The original solver remains unchanged.

That is different from the recent frozen-vector experiments. Those keep the transformer unchanged and train an added prediction head on its output vectors.

| Design | What learns? | Can the original solver's question processing be reused? |
|---|---|---|
| Added prediction head | Only a separate small function reading the solver's vector | Yes in principle, with identical solver weights and input processing. The original text-generation head remains intact. |
| Adapted predictor copy | Predictor transformer weights or adapters, plus its decision output | Not a complete forward pass. After an adapted layer, its internal states differ. Unchanged prefix layers may be shareable in a deliberately split implementation. |
| Jointly change solver and predictor | Shared transformer and prediction head | They can share computation, but the answering model has changed. Its success probabilities must be assessed again; labels for the old solver no longer define the same target. |

Sharing parameter storage is not the same as sharing computed states. Loading one base model and switching adapters can save memory but does not make an adapted predictor's states correct for the unadapted solver.

Current recommendation: retain an unchanged solver plus a separate trained prediction head as the main practical reference. Keep the adapted copy as a competing accuracy-oriented method. It must provide enough improvement to justify its separate computation. The recent nonlinear correction and earlier LoRA experiment do not yet establish such an advantage.

Deployment reuse is not already demonstrated. The cached feature extraction used a non-thinking chat wrapper and disabled the generation cache. Historical target generation settings are incomplete. A shared execution test must align the exact solver prompt and settings, expose its vector, and preserve the solver's generation state. The predictor sees no generated answer.

## What the inspected Jev routers actually do

### moelahmady/jev-model-router

[Project documentation](https://github.com/moelahmady/jev-model-router)

The project asks Jev to classify the work into three complexity levels, estimate required reasoning effort, and judge operational risk. Its documentation explicitly says Jev does not see model names. Written rules map those judgments to models or effort levels. Model switching is restricted because it can lose cached conversation processing; the project recommends effort-only routing and says real-bill savings are not yet measured.

This supports a distinction between a useful task classifier and a predictor trained on a particular model's observed successes. A high probability for the category “simple work” is not automatically a high probability that a specific solver answers correctly.

### hyspacex/jev-router

[Project documentation](https://github.com/hyspacex/jev-router)

Jev assesses a new task, and YAML rules choose the model and effort. The default binds one model to a session. The project labels itself early-stage software and states that its deployment-specific evidence does not promise quality equivalence or cost savings for another model pool.

The useful engineering lesson is that a router also needs to manage context limits, model availability, and stable session behavior. A plausible choice of model is not by itself an end-to-end success result.

### drmaas/jev-router evaluation

[Evaluation report](https://github.com/drmaas/jev-router/blob/main/docs/eval.md)

This project reports real Jev calls on a small 26-case set covering skill selection, permission decisions, and stopping checks. It distinguishes measured Jev latency and billing from modeled downstream savings. Full live-agent A/B completion-time measurements remain future work in the report. Its routing tasks are broader than selecting an LLM.

This is useful implementation evidence, but it does not establish a generally calibrated probability of a solver's correctness. It also illustrates why measured classifier cost and hypothetical savings should not be combined into a claimed deployment win.

### Together's Tev1: connection to our proposal

[Repository](https://github.com/togethercomputer/tev1) and [training article](https://www.together.ai/blog/how-to-train-your-own-jev).

Tev1 adapts Qwen3.5-4B with LoRA and retains the language-model output head. It receives context, a question, and listed options, and emits an answer letter. Training mixes classification and structured decision tasks. The repository reports 880/1,000 main decisions and 300/300 policy-transfer decisions, but identifies these as reused development benchmarks. It also warns that token scores are not calibrated confidence.

This is the source of our proposal's general-decision-training idea. It establishes a workable decision interface. It does not establish that this training improves prediction of another fixed solver's future success. Our outcome-training stage and its comparison against direct head training are still necessary.

## Implication for this project

The inspected routing examples support practical demand for inexpensive decisions. They do not resolve our central question: can a predictor learn a fixed solver's actual chances of success, and keep those probabilities useful on unseen types of problems?

Keep the two interfaces separate:

- A router can choose a model using task categories and rules.
- A success predictor estimates the probability of a specified solver succeeding, learned and evaluated against that solver's outcomes.

The second can inform the first, but a router implementation is not evidence that the second is solved. These findings apply to the inspected examples, not every Jev application or every learned router.
