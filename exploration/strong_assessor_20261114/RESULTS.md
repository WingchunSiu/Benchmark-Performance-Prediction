# Strong assessor: complete pilot results

Retrospective diagnostic pilot: 80 deterministically sampled questions from the previously inspected 660-question official subset. No new official solver outcomes, grading changes, or model fitting. Assessor conditions and selection fixed before requests; no test label enters assessor input.

| Method | NLL ↓ | Score MAE (pp) ↓ | Brier ↓ | Within-subject AUROC ↑ |
|---|---:|---:|---:|---:|
| Solver-state linear | 0.65384 | 15.99 | 0.23117 | 0.6167 |
| Global rate | 0.69087 | 18.75 | 0.24886 | 0.5000 |
| Domain rate | 0.71285 | 19.86 | 0.25981 | 0.5000 |
| TF-IDF | 0.70044 | 17.10 | 0.25061 | 0.5826 |
| Strong LLM: direct | 1.03544 | 36.78 | 0.36073 | 0.7827 |
| Strong LLM: with history | 0.89010 | 32.61 | 0.31250 | 0.7767 |

## Paired comparisons

| Comparison | ΔNLL [95% CI] | Δscore MAE (pp) [95% CI] |
|---|---:|---:|
| direct_vs_cached_linear | +0.38160 [+0.15295, +0.61883] | +20.78700 [+5.25165, +30.71049] |
| history_vs_cached_linear | +0.23626 [+0.02166, +0.45287] | +16.61825 [+1.38057, +26.59095] |
| history_vs_direct | -0.14534 [-0.21742, -0.08042] | -4.16875 [-6.18163, -2.04597] |
| direct_vs_domain_constant | +0.32258 [+0.08955, +0.55067] | +16.91440 [+1.20453, +26.53843] |
| history_vs_domain_constant | +0.17724 [-0.03811, +0.39239] | +12.74565 [-2.42292, +22.24266] |

Question bootstrap within eight named subjects, fixed methods and one API response per question/condition. Retrospective 80-question pilot; no prompt-selection or API-sampling uncertainty included.

## API usage

| Condition | Estimated USD | Mean request seconds | Mean output tokens | Mean reasoning tokens | Fallbacks |
|---|---:|---:|---:|---:|---:|
| Strong LLM: direct | 0.832 | 17.01 | 696.4 | 677.4 | 0 |
| Strong LLM: with history | 1.012 | 16.78 | 659.4 | 640.4 | 0 |

Costs conservatively charge all input at uncached standard rates. They are API usage estimates, not an invoice; request times include network/service latency.

All 8 integrity checks pass. No new official solver response or changed grade.

Raw requests/responses and per-question arrays remain on Modal. Local figures use subject aggregates only.
