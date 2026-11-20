# Public outcome data audit — 2026-10-22

Self-generation is a controlled data collection choice, not a mathematical requirement. Existing questions and reference answers are already public (MMLU-Pro). This run generates Qwen3 responses and checker outcomes. The question-only assessor consumes the prompt and its pre-generation hidden representation; generated reasoning and reference answers are not predictor inputs.

## Verified directly available candidates

- **GCM, Qwen3-8B on MMLU:** https://huggingface.co/datasets/Hanqix/GCM-dataset-Qwen3-8B . Public, ungated API metadata; revision `6c2511d27d740916bfb3564c31dea162006954a5`. File `graded_dataset_generations.jsonl`. A bounded sample of 20 records was read in memory without saving trajectories locally. Fields: `subject`, `input_prompt`, `correct_answer`, `cleaned_model_completion`, `is_correct`, `split`. Both `yes` and `no` labels are present in this sample. This is MMLU, not MMLU-Pro. Generation/checker policy still requires source-code audit; the sampled prompts request a full answer ending in `ANSWER_END`, unlike our current prompt. Repository: https://github.com/The-Inscrutable-X/CalibratedModelAgnosticCorrectness .
- **GCM, Qwen3-8B on TriviaQA:** https://huggingface.co/datasets/Hanqix/GCM-dataset-TriviaQA_Qwen3-8B . Public, ungated; revision `c423fa108c315b99e44d5641ded25faf1e4d733a`. Same file/fields, and both label values present among 20 sampled records. A candidate for an additional domain. Neither sample establishes label quality, full dataset balance, or usable split sizes.

The dataset metadata declare Apache-2.0; underlying benchmark terms also need to be respected.

## Other sources and access limitations

- **PredictaBoard:** https://github.com/Kinds-of-Intelligence-CFI/PredictaBoard links benchmark questions and per-instance LLM results. HF results repository `kvoudouris/PredictaBoard_LLMs` exists and lists MMLU-Pro and other result Parquet files; metadata report `gated: auto`. No gated records were accessed, no terms accepted. A candidate, not a verified plug-in replacement for this Qwen3 policy.
- **Qwen3-Math-Eval:** search-indexed card/schema describe Qwen3 model/budget outcomes including strict correctness and greedy decoding. Current unauthenticated card/data API requests returned HTTP 401. Do not describe it as already downloadable or make it a pipeline dependency until access is verified. Greedy outcomes would also define a different target policy from the current stochastic solver.
- **Correct-only Qwen3 MMLU-Pro SFT:** https://huggingface.co/datasets/abhayesian/answers-with-reasoning-mmlu-pro . Card verified: 1,112 retained correct rollouts out of 1,500 attempts, with wrong attempts and additional rejected completions omitted. The published correct-only records alone cannot train the current unconditional success predictor. Aggregate rejection counts do not restore per-question failed examples.

## Implications for the experiment

For a fixed solver policy pi, the target is p_pi(x) = Pr(checker accepts the solver output | x, pi). Public observations can replace fresh rollouts if they describe the intended policy. We may instead define the target to match a documented public policy; preserving our arbitrary temperature/token budget is not scientifically mandatory. Labels from different policies cannot simply be pooled as observations of the same p_pi.

Existing prompt/outcome pairs are sufficient for the current outcome-only objective. Raw model hidden states need not have been published: recompute prompt-only states with a forward pass. Full reasoning traces and repeated attempts per question are not required for every training example. Repeats are useful for evaluation noise estimation.

Recommended next implementation: audit GCM generation, grading, exclusions, question deduplication and split sizes; train the same question-only frozen-head and LoRA assessors on public outcomes, with group-disjoint questions. Use a small freshly collected fixed-policy evaluation set only where policy matching or calibration needs it. Keep the cancelled MMLU-Pro run intact as a separate, resumable protocol. No datasets, formal splits, model targets or active compute have been changed by this audit.
