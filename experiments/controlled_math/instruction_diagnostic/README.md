# Independent MMLU development and answer-policy diagnosis

**Protocol classification — November 7:** Archived custom-protocol diagnostic. These runs use benchmark-source questions with custom generative prompts and checkers. Original and post-hoc scores are preserved separately. Formal benchmark comparisons follow the unchanged official evaluation implementation; custom regrading and prompt variants remain diagnostic results.

Status: **completed**. Read [findings](FINDINGS.md), [results](RESULTS.md) and
[manual review](MANUAL_REVIEW.md). A post-hoc final-choice format audit changes
the interpretation of the strict primary scores; both targets remain reported.

November 7, 2026. Test whether the 1.7B probability overestimate repeats on
independent diagnostic questions, then measure sensitivity to a paired change
in the requested answer form. No predictor or calibration parameter is fitted.

## Fixed design

Sample 20 official test questions from each of the same eight MMLU subjects:
160 base questions. Exclude normalized stem/text matches with recorded project
manifests and reserve pools. Question selection does not use model performance.
The inventory found at least 50 unused questions per subject before format
eligibility checks. Separately reserve 20 questions per subject for later work;
they receive no feature extraction, prediction or generation in this run.

Each diagnostic question keeps the same stem, four choices and choice order.
Change only the final instruction: return the option letter or the full selected
option content inside the final box. Generate two answers per prompt, for 640
outcomes. Both versions of a question have matched sampling seeds. The pinned
Qwen3-1.7B, non-thinking setting, temperature, sampling bounds and output budget
match the preceding replication.

Use a common choice-identity checker for both styles. It recognizes either an
exact boxed letter or uniquely matched normalized full option content. A model
can identify the correct choice while failing the requested form; record those
separately. Also score the letter arm with the preceding v2 checker so any
change in accepted answers is explicit. Unmapped answers remain failures;
report the bound that counts all of them as correct. Official references remain
unchanged. Ten planted checker cases test wrong choices, text wrappers, final
box selection and shared identity with separate format compliance.

## Frozen predictions and interpretation

Extract the final normalized prompt representation with the same BF16/FP16 rule.
Reuse the existing training-only scaler and fitted 1.7B heads, together with the
already fitted mathematics-dev calibration parameters. All eight methods are
locked before new answer generation. TF-IDF sees identical question text in
both arms and therefore has identical predictions, a policy-insensitive control.

Report both groups, both styles, all methods, parsing/compliance counts, and
paired content-minus-letter changes in forecasts, observed success and bias.
Use 2,000 whole-question bootstrap draws, preserving subject allocation and both
styles/outcomes together. Each group contains 80 questions per style, with 160
answers. This can reveal a large repeated bias; a small policy effect may remain
uncertain. Intervals condition on frozen heads and calibrators.

These are new diagnostic development questions from known subjects, not a
new-source test or a final-method confirmation. A change in output instruction
is a change in answering policy. The paired comparison does not isolate all
format effects, source coverage or pretraining exposure. Exact text exclusion
does not guarantee semantic independence. Do not fit a repair on these results
and call its score on the same questions a confirmation.

## Execution and storage

The user requested A100 instead of the initially proposed L4 before any L4
inference launched. This run uses one A100 80GB at a time, 64 active sequences,
8,192 batched tokens, and 256 outer-batch prompts. Different hardware and
concurrency from the earlier H100 study are disclosed; no speed or bitwise
equivalence claim is made. The project limit remains two GPUs.

```sh
modal run cs467/project/experiments/controlled_math/instruction_diagnostic/remote.py --stage inventory
modal run cs467/project/experiments/controlled_math/instruction_diagnostic/remote.py --stage pipeline
modal run cs467/project/experiments/controlled_math/instruction_diagnostic/remote.py --stage audit_examples
```

Raw records, reserve identities, outcomes, arrays and fitted model files stay
on Modal. The run root is `/runs/cs467-mmlu-dev-policy-20261107-v1`, volume
`cs467-public-outcomes-20261023`. Solver weights use `cs467-self-success-cache`.
The driver exports aggregate JSON only; audit examples print for review without
a local raw export. Reserve files must remain excluded from later diagnostic
sampling. No new architecture, hint study or paused expansion is launched.

The CPU-only `format_audit_remote.py` follow-up rechecks old 1.7B/8B and new 1.7B
outcomes under the same format-tolerant selected-choice interpretation. It does
not refit predictions or overwrite primary labels. Parser code hashes and primary
hash preservation are exported. The initial exact-text sensitivity is preserved
alongside the later explicit-final-choice audit. Sixteen planted cases and bounded
manual checks support that audit; they do not certify every reference or reasoning
step. See the latest findings before using any strict-score plot to discuss ability.
