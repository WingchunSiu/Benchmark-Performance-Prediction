# Status: completed

November 7, 2026. The fixed 160-question diagnostic is complete: 320 prompts,
640 outcomes, and another 160 reserved questions with no predictions or outcomes.
All 20 primary integrity checks pass. No predictor or calibration parameter was
fitted. Source artifacts and primary results remain unchanged.

Read [FINDINGS.md](FINDINGS.md), [RESULTS.md](RESULTS.md), and
[MANUAL_REVIEW.md](MANUAL_REVIEW.md). The primary boxed checker is too restrictive
for many explicit choice answers. A separate post-hoc format audit, with 16
planted cases and bounded manual review, revises the interpretation of old/new
MMLU results while preserving the original artifacts. Four PNG/SVG figures were
visually inspected, including separate audited and strict-score plots.

On the new letter arm, frozen forecasts are 82.92%/91.93% for math/science;
format-audited choice success is 79.38%/69.38%. Science still has a large bias.
Changing to an option-content request raises forecasts by 10.40/5.56 pp while
choice success changes by -3.75/-5.00 pp, with success-change intervals including
zero. Paired bias increases remain positive after the format audit.

The old 1.7B math/science choice scores are 74.50%/70.00%, compared with strict
50.00%/62.25%. The earlier broad math-failure interpretation needs correction.
MMLU-only format sensitivity changes four-group score MAE from 19.17 to 11.10 pp
for the raw head. It also reverses the raw head/length NLL point ordering. Full
baseline tables are reported without unsupported significance claims.

Generation used an A100-SXM4-80GB with 64 active sequences and an 8,192-token
batch budget. There are 262,016 generated tokens in 434.96 warm seconds, about
602.4 tokens/s. The first 256-prompt batch took about 256 seconds; the final
64-prompt batch took another 179 seconds. These timings include outer-batch
barriers and long-answer tails; they are not a matched hardware benchmark.
For similarly small future runs, queue all available prompts together when
practical rather than inserting an outer-batch barrier. Sampling policy and
output limit remain separate from that scheduling choice.

Main app (stopped):
https://modal.com/apps/michaelxiao1219/main/ap-Ydeq1ZNLL8bEXlLV4xGszC
The GPU stage is complete. Follow-ups were CPU-only. An initial audit helper
failed to import its shared module; its app was stopped and the import path
was fixed before a successful rerun. No data or predictions were changed by
that operational failure.

Raw records, reserve identities, answers, arrays and model parameters remain
at `/runs/cs467-mmlu-dev-policy-20261107-v1` on Modal. Local exports are code,
aggregate JSON, audit summaries and figures only. Reserved questions remain
available for later confirmation. No further GPU run, nonlinear head, hint
study, subset baseline or paused expansion was launched.
