# Status: completed

November 7, 2026. The CPU-only calibration comparison is complete for both model
sizes, all three fitted heads, and the development-rate constant. There are no
new solver rollouts, feature extractions or GPU jobs. All 31 numerical/integrity
checks pass. Original source artifacts are unchanged, and all original metrics
replay exactly. All three PNG/SVG figures were visually inspected.

The 1.7B representation head's score MAE changes from 19.17 to 19.29 pp, and its
NLL rises from 0.7694 to 0.8173. MMLU math/science remain overestimated by
33.34/29.87 pp. A length/count head given the same calibration labels reaches
14.32 pp score MAE and 0.7023 NLL. See [findings](FINDINGS.md) and
[complete results](RESULTS.md).

Modal app:
https://modal.com/apps/michaelxiao1219/main/ap-sqnLLZl8lNVblfzzGzMKN6
The entrypoint completed and the app stopped. Point fits and 500 development
bootstrap refits per head took about 2.74 seconds, excluding app startup,
data loading, integrity hashing, scoring and plotting. All six point fits
converged; all 3,000 bootstrap fits passed numerical acceptance.

All per-question data, calibration coefficients and bootstrap fits remain in
`/runs/cs467-calibration-20261107-v1` on Modal volume
`cs467-public-outcomes-20261023`. Local exports contain code, aggregate JSON,
summaries and three scientific figures. No nonlinear correction, hint study,
new answering model, deferred subset baseline or paused expansion was launched.

The test was already studied, and development labels already selected base-head
C. This is an exploratory comparison. The next method decision needs independent
development evidence and separate confirmation questions.
