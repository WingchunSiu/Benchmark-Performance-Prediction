# Information-channel experiment results

Qwen3-1.7B, unchanged official MMLU-Pro protocol. Fresh category subsets; equal subject weights.
Development selected **Last-token MLP** before fresh outcomes were generated.

## All methods and suites

| Suite | Method | NLL ↓ | Score MAE (pp) ↓ | Brier ↓ | Within-subject AUROC ↑ |
|---|---|---:|---:|---:|---:|
| fresh_all | Last-token linear | 0.67732 | 9.587 | 0.24240 | 0.6166 |
| fresh_all | Global rate | 0.69960 | 11.304 | 0.25321 | 0.5000 |
| fresh_all | Domain rate | 0.69930 | 11.071 | 0.25306 | 0.5000 |
| fresh_all | Length/counts | 0.77833 | 16.561 | 0.28782 | 0.5026 |
| fresh_all | TF-IDF | 0.73109 | 10.302 | 0.26662 | 0.5082 |
| fresh_all | Re-extracted linear | 0.67839 | 9.679 | 0.24292 | 0.6157 |
| fresh_all | Semantic encoder | 1.10301 | 26.436 | 0.36416 | 0.5318 |
| fresh_all | Combined encoders | 0.71296 | 13.749 | 0.25903 | 0.6170 |
| fresh_all | Last-token MLP | 0.68090 | 9.821 | 0.24400 | 0.6165 |
| fresh_all | Mean token reader | 0.67978 | 10.322 | 0.24346 | 0.6223 |
| fresh_all | Attention reader | 0.67978 | 10.336 | 0.24347 | 0.6225 |
| fresh_all | Dev-selected | 0.68090 | 9.821 | 0.24400 | 0.6165 |
| fresh_covered | Last-token linear | 0.67449 | 2.770 | 0.24052 | 0.6038 |
| fresh_covered | Global rate | 0.68817 | 5.000 | 0.24751 | 0.5000 |
| fresh_covered | Domain rate | 0.68697 | 4.071 | 0.24693 | 0.5000 |
| fresh_covered | Length/counts | 0.70335 | 3.658 | 0.25486 | 0.4800 |
| fresh_covered | TF-IDF | 0.64001 | 2.175 | 0.22490 | 0.6649 |
| fresh_covered | Re-extracted linear | 0.67474 | 2.734 | 0.24066 | 0.6027 |
| fresh_covered | Semantic encoder | 0.66535 | 1.797 | 0.23559 | 0.6341 |
| fresh_covered | Combined encoders | 0.66876 | 2.395 | 0.23788 | 0.6202 |
| fresh_covered | Last-token MLP | 0.68788 | 2.590 | 0.24646 | 0.5863 |
| fresh_covered | Mean token reader | 0.68175 | 3.459 | 0.24369 | 0.5921 |
| fresh_covered | Attention reader | 0.68163 | 3.478 | 0.24364 | 0.5927 |
| fresh_covered | Dev-selected | 0.68788 | 2.590 | 0.24646 | 0.5863 |
| fresh_shift | Last-token linear | 0.67826 | 11.859 | 0.24303 | 0.6208 |
| fresh_shift | Global rate | 0.70341 | 13.405 | 0.25511 | 0.5000 |
| fresh_shift | Domain rate | 0.70341 | 13.405 | 0.25511 | 0.5000 |
| fresh_shift | Length/counts | 0.80332 | 20.863 | 0.29881 | 0.5101 |
| fresh_shift | TF-IDF | 0.76145 | 13.011 | 0.28053 | 0.4559 |
| fresh_shift | Re-extracted linear | 0.67961 | 11.994 | 0.24368 | 0.6201 |
| fresh_shift | Semantic encoder | 1.24890 | 34.649 | 0.40701 | 0.4977 |
| fresh_shift | Combined encoders | 0.72769 | 17.533 | 0.26609 | 0.6160 |
| fresh_shift | Last-token MLP | 0.67858 | 12.231 | 0.24318 | 0.6265 |
| fresh_shift | Mean token reader | 0.67912 | 12.610 | 0.24339 | 0.6323 |
| fresh_shift | Attention reader | 0.67917 | 12.622 | 0.24341 | 0.6325 |
| fresh_shift | Dev-selected | 0.67858 | 12.231 | 0.24318 | 0.6265 |
| cached_covered | Last-token linear | 0.61947 | 2.214 | 0.21518 | 0.6973 |
| cached_covered | Global rate | 0.69177 | 4.127 | 0.24931 | 0.5000 |
| cached_covered | Domain rate | 0.68898 | 3.524 | 0.24785 | 0.5000 |
| cached_covered | Length/counts | 0.67966 | 2.480 | 0.24311 | 0.5736 |
| cached_covered | TF-IDF | 0.69930 | 2.819 | 0.25106 | 0.5768 |
| cached_covered | Re-extracted linear | 0.61920 | 2.221 | 0.21508 | 0.6972 |
| cached_covered | Semantic encoder | 0.65642 | 3.216 | 0.23122 | 0.6507 |
| cached_covered | Combined encoders | 0.61905 | 2.445 | 0.21505 | 0.6968 |
| cached_covered | Last-token MLP | 0.61879 | 3.369 | 0.21530 | 0.6966 |
| cached_covered | Mean token reader | 0.61777 | 3.729 | 0.21470 | 0.6995 |
| cached_covered | Attention reader | 0.61784 | 3.736 | 0.21473 | 0.6996 |
| cached_covered | Dev-selected | 0.61879 | 3.369 | 0.21530 | 0.6966 |
| cached_shift | Last-token linear | 0.65912 | 8.087 | 0.23353 | 0.6667 |
| cached_shift | Global rate | 0.70319 | 7.813 | 0.25500 | 0.5000 |
| cached_shift | Domain rate | 0.70319 | 7.813 | 0.25500 | 0.5000 |
| cached_shift | Length/counts | 0.74760 | 16.507 | 0.27513 | 0.5261 |
| cached_shift | TF-IDF | 0.74603 | 9.344 | 0.27349 | 0.5221 |
| cached_shift | Re-extracted linear | 0.65915 | 8.186 | 0.23355 | 0.6672 |
| cached_shift | Semantic encoder | 1.58464 | 46.840 | 0.47118 | 0.5226 |
| cached_shift | Combined encoders | 0.70918 | 17.113 | 0.25770 | 0.6638 |
| cached_shift | Last-token MLP | 0.65778 | 7.341 | 0.23291 | 0.6647 |
| cached_shift | Mean token reader | 0.65933 | 7.845 | 0.23374 | 0.6680 |
| cached_shift | Attention reader | 0.65957 | 7.869 | 0.23386 | 0.6679 |
| cached_shift | Dev-selected | 0.65778 | 7.341 | 0.23291 | 0.6647 |

## Fresh paired comparisons

| Contrast | ΔNLL [95% CI] | Δscore MAE (pp) [95% CI] |
|---|---:|---:|
| semantic_vs_cached | +0.42569 [+0.36065, +0.48523] | +16.84943 [+12.48519, +19.51830] |
| hybrid_vs_cached | +0.03564 [+0.02439, +0.04613] | +4.16192 [+2.10257, +4.85469] |
| attention_vs_last | -0.00112 [-0.00384, +0.00168] | +0.51442 [-0.18112, +0.56833] |
| attention_vs_mean | +0.00000 [-0.00011, +0.00012] | +0.01364 [-0.00732, +0.01784] |
| attention_vs_cached | +0.00247 [-0.00228, +0.00728] | +0.74872 [-0.48053, +1.14842] |
| mean_vs_cached | +0.00246 [-0.00218, +0.00718] | +0.73509 [-0.47882, +1.13699] |
| selected_vs_cached | +0.00359 [-0.00083, +0.00811] | +0.23431 [-0.43837, +0.76911] |
| cached_vs_domain | -0.02199 [-0.04241, -0.00183] | -1.48463 [-3.12325, +1.97555] |
| semantic_vs_tfidf | +0.37192 [+0.30400, +0.43535] | +16.13447 [+11.47753, +19.80275] |
| fresh_vs_cached | +0.00107 [+0.00067, +0.00146] | +0.09235 [+0.07720, +0.11684] |

Intervals resample questions within each named subject, conditional on fitted heads. They do not include full training or research-selection uncertainty.

## Development and compute

| Method | Dev NLL | Parameters per neural head |
|---|---:|---:|
| Last-token linear | 0.60202 | — |
| Semantic encoder | 0.63613 | — |
| Combined encoders | 0.60249 | — |
| Last-token MLP | 0.59564 | 65761 |
| Mean token reader | 0.59659 | 65761 |
| Attention reader | 0.59659 | 65793 |

Encoder component timings: solver 49.073 ms/question; semantic 31.855 ms/question. Same 64 prompts, warm A100, batch size 8. Loading, tokenization, network and transfers are excluded. Combined cost sums both encoder components.

All 37/37 remote integrity checks passed.

Raw questions, responses, features and weights remain on Modal. No predictor sees the target question's reference answer or generated answer; official few-shot demonstrations remain in the prompt.
