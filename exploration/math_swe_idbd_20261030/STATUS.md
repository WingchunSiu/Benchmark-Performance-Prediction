# Active run — 30 October 2026

Expanded Qwen3.5-9B pipeline launched. Watch pipeline_2gpu.log; local entrypoint will write pipeline.json upon completion. It collects 5,220 questions / 12,880 attempts, then reuses existing features, grades final responses, fits all methods and compares SWE transfer. Raw data, vectors and weights live only on Modal.

## Model roles
The current main solver is Qwen3.5-9B, chosen to match the available public SWE outcome records. Its mathematics outcomes are being regenerated so the mathematics/SWE comparison concerns one solver. Qwen3-8B supplies historical mathematics controls and cached-data IDBD comparisons only; no new 8B GPU rollouts are running. The two GPUs run copies of the same 9B solver.

## Completed
- 4,000 train / 460 dev / 760 test questions fixed. 2,396 retained questions + 1,604 new DeepMath training questions.
- Frozen layer-24 and final-layer-32 features extracted, 5,220 × 4,096 each, 243 seconds on H100.
- Scored SWE data already filtered: 795 valid attempts across 50 tasks.
- IDBD checks pass: scalar equations and theta=0 reproduces LMS.
- Existing 8B optimizer comparison finished; existing_math.json and README.md contain results. Original logistic head test NLL .27046 and task-frequency MAE12.52pp. IDBD selected on development data (alpha .01, theta10) gives NLL .27963 and MAE13.35pp. Original head stays primary.
- Sampling issue repaired before collecting formal outcomes: coding parameters caused redundant reasoning on elementary questions. Recommended general-thinking settings give 18/24 successful final responses vs15/24; GSM7/8 vs5/8. Formal settings temperature1.0, top_p.95, top_k20, presence1.5, repetition1.0, max8192. Old pilot archived under pilot_coding_settings; new under pilot.

## After the pipeline
1. Inspect generation counts and grading groups; run remote_cpu.py --stage audit_grading and read the small training-only failure sample. Do not save raw excerpts locally.
2. Run remote_cpu.py --stage joint_tuned for the pre-specified nested-C joint logistic comparison, then inspect pipeline.json/fit results, comparing old2396 versus expanded4000 and math-only/SWE-only/joint. AIME is unseen-source; the MATH counting/probability panel is no longer unseen-subject because DeepMath can cover those topics.
3. Verify disjointness, recompute metrics from saved predictions, and check chosen settings use development/inner folds only.
4. Update README/RESULTS with concrete findings and concise Chinese user summary. Do not claim a better optimizer unless the data support it.

Cloud root /runs/cs467-math-swe-idbd-20261030-v1; volume cs467-public-outcomes-20261023. Cache volume cs467-self-success-cache. GPU only Modal. Use --detach for long jobs. Generation currently uses at most two H100 workers. Eight logical partitions share this concurrency cap; each writes atomic 128-question checkpoints. At least 1,408 previously completed questions are reused. Pipeline parent persists through local disconnects. CPU-only tools via remote_cpu.py avoid registering GPU generation images. watch_followup.py is running locally and will download fit.json, run joint_tuned and verify_results, and retrieve grading/manifest after the remote fit completes. Check followup.log. The first four-worker app was stopped intentionally at checkpoints; pipeline.log ends with cancellation. The resumed generation scans all shard directories and skips every saved question globally before assigning remaining indices modulo eight.

One reference was repaired: question157 says two people each make9 cakes, 100g each, Harris provides400g, so the required contribution is1400g; source reference500g was wrong. Raw source gold is retained as gold_original; question/prompt unchanged. See repair_reference.json. Manifest and quality_decisions record the old/new records hashes and unchanged prompt hash.

Additional completed result: existing_generalization.json applies the fixed 8B heads to the already audited1051-question nine-panel suite. Original logistic macro NLL .3053 and group forecast error4.81pp; IDBD .3176 and5.89pp; LMS .3189 and5.95pp. No refitting to these panels.

## Resource steering
User questioned eight concurrent GPUs. The eight-GPU app ap-h0BcIGCb58jN13oajhD9AC was stopped, and collection resumed with max_containers=2. Eight refers only to logical partitions now, not physical GPU count. Cached feature retrieval uses CPU, so it will not allocate an additional GPU after sampling. Reuse a resident vLLM instance across partition calls on each of the two workers. Do not increase GPU concurrency without explaining the resource tradeoff to the user first.

Active two-GPU app: ap-iaxgFZiJK1q4TxdyPjnpDD (https://modal.com/apps/michaelxiao1219/main/ap-iaxgFZiJK1q4TxdyPjnpDD). Pipeline logs: pipeline_2gpu.log. Follow-up watcher restarted with a six-hour window and writes followup_2gpu.log; it also runs build_report.py after successful fitting, joint selection and verification. Final aggregate report will be RESULTS.md. User must not be told new 9B results are complete while these jobs are running.
