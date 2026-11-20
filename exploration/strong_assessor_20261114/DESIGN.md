# Strong prompted assessor pilot

November 14, 2026. Fixed before any benchmark-question assessor request.

Use GPT-6.1 Sol with high reasoning effort to forecast the fixed Qwen3-1.7B
official-policy outcome. The original solver, question, answering settings and
official scores stay unchanged. The assessor may reason internally but returns
only a probability; it has no tools, target answer, or target reference answer.

Select ten questions per subject from the previous eight-subject 660-question
test using a seeded identity-only shuffle. These 80 questions are a retrospective
diagnostic, since their suite has already been inspected. The pilot is not a
new independent confirmation and is not a full MMLU-Pro score.

Two conditions use the same model and exact official target prompt:

1. Direct: target model/version, official answering policy, and target prompt.
2. History: the same input plus global/per-subject success counts from all 2100
   training outcomes and six training question/outcome examples. Retrieve examples
   with training-fitted word unigram/bigram TF-IDF cosine similarity, selecting
   the six highest similarities without using their labels. Supply questions,
   options and binary outcomes, with no generated responses or reference answers.

Use a generic scalar JSON probability schema. Both prompts request a forecast of
the specified solver's official acceptance rather than the assessor's ability.
Fix all prompt strings, request payloads, identities, example identities and
source hashes before inference. Record requested and returned model IDs. The
provider lists no dated snapshot for the selected model ID; reproducibility
includes API response IDs/timestamps and exact payloads rather than an assumed
immutable weight snapshot.

Each request has at most 8192 output tokens including internal reasoning. Maximum
concurrency is four. Charge uncached published standard prices conservatively,
including reasoning tokens, with a $15 API budget guard. No sample-based prompt
tuning or changed token-budget retries. A transport/status error can be retried
once with an identical payload; count both attempts in the cost record. A completed
response with invalid/missing probability, refusal, or output-token exhaustion
uses the original training global success rate as a predefined operational
fallback. Report fallback counts; do not drop difficult cases. Infrastructure or
budget termination leaves the pilot incomplete rather than silently evaluating
only finished questions.

After predictions are fixed, read the saved official labels and compare both
conditions against the original last-token linear head, global/domain constants,
and TF-IDF on the identical 80 identities. Main metrics are equal-subject NLL and
subject-score MAE; report Brier, within-subject AUROC, each subject, and probability
distributions too. Stratified paired question bootstrap uses 2000 draws, conditional
on the fitted/reference methods and this single API sample per condition.

Report measured tokens, request latency and API cost. Assessor cost is additional
prediction-time computation; no GPU or new solver rollout is needed. Raw prompts,
examples, outputs and predictions stay on Modal. Only code, hashes, aggregates,
reports and scientific figures are exported locally. Stop after this pilot.
