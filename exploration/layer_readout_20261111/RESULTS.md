# 1.7B representation-layer results

User-authorized 1.7B representation iteration on previously studied official-protocol question suites. Frozen solver and labels, one three-layer comparison. Exploratory regression, not fresh confirmation.

Development selects decoder block **14**. All candidate depths and the exact cached reference remain below.

The backbone, official prompts, answer generation, verifier and all outcome labels are unchanged. No new solver rollout is used.

## Covered-domain test

| Readout | NLL | Brier | Within-subject AUROC | Score MAE, pp |
|---|---:|---:|---:|---:|
| Original final layer | 0.619465 | 0.215176 | 0.6973 | 2.214 |
| Block 14 | 0.620313 | 0.216419 | 0.6905 | 2.798 |
| Block 21 | 0.620893 | 0.216278 | 0.6912 | 2.278 |
| Block 28 (re-extracted) | 0.619466 | 0.215177 | 0.6975 | 2.220 |
| Dev-selected layer | 0.620313 | 0.216419 | 0.6905 | 2.798 |
| Domain constant | 0.688979 | 0.247850 | 0.5000 | 3.524 |
| Length/counts | 0.679657 | 0.243111 | 0.5736 | 2.480 |
| TF-IDF | 0.699300 | 0.251056 | 0.5768 | 2.819 |

| Candidate minus cached final | NLL change [95% interval] | Score-MAE change, pp [95% interval] |
|---|---:|---:|
| Block 14 | +0.00085 [-0.01387, +0.01558] | +0.584 [-0.850, +1.207] |
| Block 21 | +0.00143 [-0.00751, +0.00970] | +0.064 [-0.542, +0.589] |
| Block 28 (re-extracted) | +0.00000 [-0.00056, +0.00060] | +0.005 [-0.031, +0.036] |
| Dev-selected layer | +0.00085 [-0.01387, +0.01558] | +0.584 [-0.850, +1.207] |

| Subject | Official score, % | Original final, % | Block 14, % | Block 21, % | Re-extracted final, % |
|---|---:|---:|---:|---:|---:|
| chemistry | 45.00 | 42.96 | 42.85 | 42.44 | 42.98 |
| engineering | 41.50 | 37.95 | 37.65 | 38.47 | 37.91 |
| math | 53.50 | 54.54 | 55.89 | 54.75 | 54.55 |

## Separate cached subject shift

| Readout | NLL | Brier | Within-subject AUROC | Score MAE, pp |
|---|---:|---:|---:|---:|
| Original final layer | 0.659117 | 0.233526 | 0.6667 | 8.087 |
| Block 14 | 0.671349 | 0.239329 | 0.6537 | 8.486 |
| Block 21 | 0.652123 | 0.230264 | 0.6705 | 8.025 |
| Block 28 (re-extracted) | 0.658796 | 0.233383 | 0.6676 | 8.124 |
| Dev-selected layer | 0.671349 | 0.239329 | 0.6537 | 8.486 |
| Length/counts | 0.747598 | 0.275130 | 0.5261 | 16.507 |
| TF-IDF | 0.746032 | 0.273486 | 0.5221 | 9.344 |

| Candidate minus cached final | NLL change [95% interval] | Score-MAE change, pp [95% interval] |
|---|---:|---:|
| Block 14 | +0.01223 [-0.00557, +0.02946] | +0.399 [-0.391, +2.466] |
| Block 21 | -0.00699 [-0.02081, +0.00544] | -0.063 [-1.670, +0.523] |
| Block 28 (re-extracted) | -0.00032 [-0.00095, +0.00033] | +0.036 [+0.001, +0.067] |
| Dev-selected layer | +0.01223 [-0.00557, +0.02946] | +0.399 [-0.391, +2.466] |

| Subject | Official score, % | Original final, % | Block 14, % | Block 21, % | Re-extracted final, % |
|---|---:|---:|---:|---:|---:|
| biology | 59.77 | 47.24 | 44.72 | 48.97 | 47.18 |
| physics | 44.14 | 47.79 | 46.07 | 49.39 | 47.81 |

## Development selection

| Layer | Reference C | Actual C | Train NLL | Dev NLL | Selected C |
|---|---:|---:|---:|---:|---|
| 14 | 1e-05 | 2.85714e-06 | 0.665428 | 0.652614 |  |
| 14 | 0.0001 | 2.85714e-05 | 0.628592 | 0.610142 |  |
| 14 | 0.001 | 0.000285714 | 0.590576 | 0.587830 | yes |
| 14 | 0.01 | 0.00285714 | 0.514395 | 0.601289 |  |
| 14 | 0.1 | 0.0285714 | 0.367258 | 0.701367 |  |
| 21 | 1e-05 | 2.85714e-06 | 0.671039 | 0.660545 |  |
| 21 | 0.0001 | 2.85714e-05 | 0.629065 | 0.616773 |  |
| 21 | 0.001 | 0.000285714 | 0.580667 | 0.595461 | yes |
| 21 | 0.01 | 0.00285714 | 0.493112 | 0.607129 |  |
| 21 | 0.1 | 0.0285714 | 0.335268 | 0.715518 |  |
| 28 | 1e-05 | 2.85714e-06 | 0.675009 | 0.664768 |  |
| 28 | 0.0001 | 2.85714e-05 | 0.637304 | 0.625271 |  |
| 28 | 0.001 | 0.000285714 | 0.577028 | 0.601338 | yes |
| 28 | 0.01 | 0.00285714 | 0.464268 | 0.647083 |  |
| 28 | 0.1 | 0.0285714 | 0.285752 | 0.926638 |  |

## Numerical and source checks

Final-feature mean cosine 0.999949278; p99 absolute old-head logit difference 0.0373251; absolute main-test mean probability difference 3.83332e-07.

Extraction: 163.9 seconds on NVIDIA A100 80GB PCIe; peak allocated memory 6.74 GiB.

80/80 remote checks pass. Original score and prediction metrics replay exactly. All referenced parent files retain their hashes.

Intervals use 2,000 within-subject paired question draws and condition on fitted heads. The dev set and test suites have been studied before; these are exploratory regression results.

Raw prompts, labels, arrays and fitted weights stay on Modal. Local outputs contain only aggregates and figures.

Figures: [depth](figures/depth_comparison.png), [calibration](figures/calibration.png), [subject forecasts](figures/subject_forecasts.png), [dev selection](figures/development_selection.png).
