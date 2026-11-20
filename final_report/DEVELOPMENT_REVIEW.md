# November 6 head: development error review

November 6, 2026. This review uses the unchanged final-layer logistic head and
cached original development outcomes. It generated no answers and fitted no model.

Select 40 of the 260 development questions uniformly without replacement with
seed `46711064`, independent of labels and predictions. Inspect the six largest
absolute differences between prediction and observed six-answer success fraction
inside this sample. This is descriptive review of previously used development
data. The selected discrepancies are not a random sample of all errors, and six
outcomes do not reveal an exact per-question probability.

| Remote record | Forecast | Accepted / 6 | Review |
|---|---:|---:|---|
| 2647 | 0.879 | 0 | Perpendicular-median geometry: representative answer treats full medians as right-triangle legs, missing the centroid ratio. Reference is consistent with direct geometry. |
| 2420 | 0.876 | 0 | Cleaning-time word problem: response and reference use different readings of the bathroom duration. Reference context needs review; do not call this a confirmed reasoning failure. |
| 2522 | 0.856 | 0 | Correct conic categories rejected because the text-wrapped reference and category-set parsing differ. Category-multiset diagnostic accepts all six answers. |
| 2405 | 0.549 | 0 | Training-progression word problem: representative response changes later-stage duration and counts the destination stage. |
| 2654 | 0.502 | 0 | Degree/punctuation comparison fails. Removing the known degree unit and reference punctuation accepts four of six answers; the other two give different angles. |
| 2612 | 0.507 | 6 | Shaded-area geometry: representative answer reads the diagram code correctly and computes the area fraction. Low forecast despite consistent observed success. |

## Verification and limits

The exact checker `math-verify==0.8.0` reproduces the conic and degree-format
mismatches. The reference for the conic example specifies the two categories
without a required order; the diagnostic compares category multisets. For the
angle example, the requested quantity is a degree amount, so a bounded unit and
punctuation normalization is appropriate. These are checks of specific cases,
not a new general checker. No raw question or response is saved locally.

Primary training, development and test labels remain unchanged. This review does
not produce a corrected full-dataset score or an estimate of checker-error
prevalence. A systematic training/development audit should precede claims that a
new predictor fixes these apparent errors. References with genuine ambiguity need
their own policy; they should not be handled as simple parsing failures.

Local metadata: [development_review.json](development_review.json),
[checker diagnostic counts](development_checker_diagnostic.json).
Reproduction: [review_development.py](review_development.py).
Raw bounded examples and diagnostics remain at
`/runs/cs467-final-report-review-20261106-v1` on Modal volume
`cs467-public-outcomes-20261023`.
