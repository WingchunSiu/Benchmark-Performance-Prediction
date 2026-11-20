# Experts trained on separate domains

November 7, 2026. User-authorized follow-up: train experts on different domains,
compare against pooling the same data in a linear head, and fill missing data.

## Research question

Does the mapping from frozen prompt features to answer success benefit from a
separate readout for each observed domain? Each answering solver has its own
labels, common feature transform, experts and gate. All inputs are available
before answer generation.

Use mathematics, chemistry and engineering. Reuse the exact existing balanced
mixed recipe: 200 training questions per domain, 600 total, and 60 development
questions per domain. Train each expert with outcomes from its own 200 questions.
The pooled linear head sees the union of the same 600 outcome labels.
No training labels or examples are added for one method alone.

Use the original standardized full hidden vector for every feature readout,
without a new projection. This differs from the previous PCA64 residual study:
these domain experts are complete probability readouts, trained separately.

## Fixed comparisons

1. Original pooled logistic head, reused unchanged, and original length/TF-IDF
   controls. Include the pooled training-rate constant.
2. Domain training-rate constant: checks the contribution of different base rates.
3. Pooled feature weights plus three standardized domain indicators: shared
   slopes, domain-specific intercepts. Checks whether separate slopes add value.
4. Hard domain routing: use the official known domain to select its expert.
5. Primary learned routing: a multinomial logistic domain classifier supplies
   weights. The output is the weighted mean of expert success probabilities.
   At inference this version receives only the frozen prompt vector.

The hard route and intercept/constant controls use domain metadata at inference;
the learned route uses it only in training/development. Record that information
difference. Expert training never uses outcomes from other domains. The gate is
trained on domain identities of the same 600 examples and selected with domain
cross entropy; it is not jointly tuned on correctness outcomes.

Select one common expert C from [1e-5,1e-4,1e-3,1e-2,1e-1], minimizing the mean of
own-domain development NLL across three experts. Use the same grid for the gate
and metadata-intercept control. Keep original pooled-head development choices.
All fits are convex logistic regressions, with max_iter=3000, tol=1e-5 and a fixed
seed. This is one deterministic fit per C, not a neural-seed search.

## Missing data and test protocol

Training and development data are already sufficient for this bounded comparison.
The missing data are new test outcomes in the three training domains. Before any
outcomes, sample 200 new questions per domain after excluding tracked historical
reservation stems, prior official records and duplicate stems. The availability
audit found 831 chemistry, 702 engineering and 496 math candidates.

Use exactly the pinned MMLU-Pro dataset, official local-CoT implementation,
prompts, generation settings and verifier from the parent run. Prepare the 600
question identities and exact prompts; extract features; fit/select and freeze all
heads and predictions; then generate official answers for 1.7B and 8B. This adds
1,200 official outcomes. Retain every sampled question, including format failures,
truncations and the official random-extraction fallback.

The old biology/physics sample remains a separately marked cached shift
diagnostic for the learned route and original non-metadata baselines. No new
domain-specific head or source labels are supplied for those subjects. The new
within-domain question test and cached domain-shift diagnostic are reported
separately, with no combined grand score.

## Reporting and stopping

Primary: learned route minus pooled linear, equal-domain NLL and subject-score MAE.
Report both solvers and all three domains, plus all controls. Secondary comparisons
are hard route versus pooling/intercepts, and learned route versus domain constant
and hard route. Use 2,000 paired question-bootstrap draws, stratified by domain,
shared across both solvers and methods. Intervals condition on the fitted heads.
Show selected development curves, score forecasts and domain-routing accuracy.

Use at most two A100-80GB workers for feature extraction and official generation.
All raw records, prompts, arrays, answers and weights remain on Modal. Return only
aggregates, code/configuration and figures. Preserve source artifacts by hashes.
Finish this fixed three-domain experiment; do not change the partition, add more
domains, or launch another search based on test results.
