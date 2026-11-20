# Amortized success approximation: controlled phase-2 experiment

This experiment tests a practical approximation, not model self-awareness. A fixed solver generates full mathematical reasoning; a question-only predictor learns its success probability and is evaluated for screening four-answer rollout groups. A qualifying group contains at least one correct and one incorrect answer. This is a binary-reward GRPO/DAPO screening proxy, **not a claim of improved final RL accuracy**.

The teacher is a pinned Qwen2.5-Math-1.5B-Instruct checkpoint with fixed prompt/sampling/runtime. New labels cover 1000 train questions (4 samples each), 200 validation questions (8 each), and 400 previously uninspected test questions (8 each). All 800 questions inspected in the first pilot are excluded from the new test. Reference answers stay in the local grading process and are never sent to teacher generation or predictor input.

`protocol.json` was written before generating the new outcomes. `pretest_baseline_amendment.json` adds direct mixed-group prediction controls before test generation. `LOCK.json` freezes prediction files, hyperparameter choices and application policies using validation only; final test generation/grading is gated on this lock.

Models include lexical/metadata baselines, frozen math/generic linear probes, a frozen-backbone MLP head and a LoRA-adapted math backbone with the identical MLP. The math backbone is truncated after layer21 with its final norm removed; a numerical check verifies equivalence to the full model's intermediate state. Both learned heads read the last prompt token. LoRA starts from the trained frozen MLP head, changes only adapter/head weights, and uses no solution tokens as input.

For the application, success estimates are converted to mixed-group probability `1-p^4-(1-p)^4`, compared with direct group predictors, and optionally divided by a train-only length-cost prediction. Ranking retains 10% uniform exploration. Validation chooses one cheap and one neural screening policy. An offline token-budget replay is followed by three fresh-generation repetitions per locked policy; measured warm generation and grading time plus separately measured same-H100 prediction time are charged. Startup, acquisition and training costs are reported separately.

## Run order

Local analysis uses the existing Python 3.13 analysis environment; grading/selection preparation uses the first pilot's Python 3.11 Math-Verify environment. The exact package versions are recorded in the first pilot and phase-2 environment JSON. Modal images fix torch2.6, transformers4.51.3, vLLM0.8.5, PEFT0.15.2. One H100 is used at a time.

```bash
cd /Users/michaelx/school/cs467/project/exploration/amortized_success_20261020
../self_success_20261020/.venv/bin/python prepare.py
modal run teacher_modal.py --stage fit
../self_success_20261020/.venv/bin/python grade.py --split fit
modal run student_modal.py
python3 evaluate.py --stage fit
modal run teacher_modal.py --stage test
../self_success_20261020/.venv/bin/python grade.py --split test
python3 evaluate.py --stage test
modal run teacher_modal.py --stage benchmark
modal run teacher_modal.py --stage costcheck
modal run ablate_modal.py
python3 summarize_ablation.py
python3 diagnose.py
python3 report.py
python3 integrity.py
```

All generations are cached by chunk with hashes and per-question seeds. Re-running Modal entrypoints recovers completed files. `costcheck` and adapter/head ablation are explicitly post-hoc diagnostics; their plans and results are separate from the locked primary comparison. Fitting/selection should not be rerun after viewing test outcomes to manufacture a new confirmatory result.

The selected adapter and probability head are saved in `student/selected_adapter/`; restore the truncated backbone with `student_core.load_backbone`, attach the PEFT adapter, and load `head.pt` into `student_core.Head`. The original solver weights are unchanged. All candidate adapters additionally remain in the private Modal volume `cs467-self-success-cache` under `results/amortized-success-20261020-v1/student/`.

The group-screening motivation follows [DAPO](https://dapo-sia.github.io/). This is outcome supervision from observed rollouts, not Muse Glimmer's token-logit co-distillation. Reusing rollouts that an existing training pipeline already needs could remove *additional* teacher-label acquisition, but this research run explicitly paid for new labels to control the solver policy. A moving RL policy would require updating and revalidating the predictor.
