# Status: completed

November 6, 2026, America/Los_Angeles. The matched Qwen3-1.7B replication is
complete: 3,456 fixed questions and 7,952 newly generated outcomes. The 96-question
training pilot was reused. Test predictions were locked before test generation.
All checks in `verification.json` pass. The original 8B source artifacts are
unchanged. The project used one H100 at a time; the pipeline app has stopped.

Read [FINDINGS.md](FINDINGS.md) for the interpretation and
[RESULTS.md](RESULTS.md) for all method tables, development trials and timings.
Four PNG/SVG figures show training outcomes, score forecasts, probability quality
and calibration. All four were visually inspected.

## Result

The close cross-domain score forecasts from 8B do not replicate at 1.7B. The
final head's four-group score MAE is 19.17 pp, compared with 2.88 pp at 8B.
MMLU math and science are overestimated by 32.53 and 28.26 pp. Overall 1.7B NLL
is worse than length/counts: paired difference +0.0416, interval
[+0.0039, +0.0796]. Hard MATH retains a clear gain over constant and text baselines.
Ranking is useful in all four groups, but accurate absolute probabilities do not
follow from that ranking.

The [manual review](MANUAL_REVIEW.md) covers eight outcome-stratified answers.
One new source-reference issue is independently verified; excluding it leaves
the MMLU-math overestimate at 32.30 pp. Primary official-label metrics are retained.
`posthoc_checks.json` and `reference_diagnostics.json` contain separate diagnostics;
neither changes frozen predictions, labels, weights or primary metrics.

## Execution and storage

Training/development generation is complete. The prediction lock preceded fixed
test generation, which completed around 2026-11-07 05:05 UTC. The pipeline app is
https://modal.com/apps/michaelxiao1219/main/ap-vWE23vsumyeRnR8mmCbwjk (stopped).
Only CPU follow-up diagnostics ran after the GPU pipeline.

The pilot used 32-question outer batches; the full run used up to 256 questions
per outer batch with at most 48 active sequences. Warm generation time was 235.2 s
for the pilot, 2,158.6 s for the remaining training/development outcomes and 610.6 s
for test outcomes. These exclude model loading and are not a hardware comparison.

Raw questions, answers, arrays and fitted heads remain on Modal volume
`cs467-public-outcomes-20261023` at `/runs/cs467-smaller-solver-20261106-v1`.
Downloaded solver weights use `cs467-self-success-cache`. Local exports are code,
aggregate JSON, audit summaries and figures. The experiment directory is about
1.4 MB; the whole local `cs467/project` is about 194 MB at completion.

The subset baseline and paused expansion remain deferred. The next intervention
needs separate development evidence and independent confirmation questions. No
additional solver, new head architecture or new GPU experiment is launched here.
