# Shared success predictor

Interpretation correction (2026-10-24): see THEORY_AUDIT_ZH.md. This study did not include a 4B target; 4B was the assessor. A lack of detected extra-head benefit on this fixed setup is not an estimate of how much intrinsic capability is shared, not evidence that model-specific ability is absent, and not a conclusion about frontier targets or harder tasks. Both candidate predictors were already target-conditioned through per-model calibration. The original prompt policies differ across target releases.

Practical goal: one small encoder reads a question once, then small target-specific outputs forecast several target models' historical acceptance probabilities. The objective is useful prediction at low inference and maintenance cost, not evidence for self-awareness.

This run uses Qwen3-4B as the predictor. Targets with existing matched outcome records are Qwen3-8B, Qwen2.5-7B and Qwen2.5-32B. No new target answers are generated. 13,808 matched MMLU questions: 9,668 train, 691 validation, 3,449 test. The source instruction prefixes differ; pairing preserves the complete question/options and reference answer, and each output represents its target's recorded model-and-prompt policy.

Compare one shared question score with two calibration parameters per target against a shared encoder with a 2,561-parameter head per target. The former imposes a common difficulty ranking; the latter allows target-specific strengths without another encoder pass. Use equally weighted target NLL and paired-by-question uncertainty. A parallel 8B encoder and TF-IDF baseline establish whether a smaller LLM is worthwhile on quality and cost.

When a target's prefill would run anyway, reading its own frozen state may have almost no incremental encoder cost. When forecasting multiple targets before loading/calling them, a shared smaller predictor can be useful. This run measures resident encoder latency and throughput; end-to-end savings require measuring an actual downstream workflow.

Source files: protocol.json, DESIGN.md, assessor_core.py, remote_run.py. The job is deployed as cs467-shared-assessor-20261023-v2, with no HTTP endpoints or schedule. It is submitted using spawn so the desktop connection is not needed. It scales to zero after work. Run root: /runs/cs467-shared-assessor-20261023-v1 on cs467-public-outcomes-20261023. Model weights remain on cs467-self-success-cache. Local storage contains only code and small metadata.

For a new target, start with the smallest update that passes held-out probability-quality checks: calibrate the shared score, then fit a target-specific head if it adds useful accuracy. Backbone updates should be justified by an improvement that offsets their costs. This run does not assume that either a shared score or individual heads will win.
