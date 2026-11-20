# Balanced math collection pilot: results

27 October 2026. Two runs are complete; no predictor was trained in this pilot. Each run uses the same 48 questions and four sampled answers per question. Question sources and the Qwen3-8B checkpoint are pinned in each manifest.

| Source group | Questions | Correct / answers | Success rate |
|---|---:|---:|---:|
| GSM8K | 24 | 90 / 96 | 93.75% |
| MATH level 1 | 6 | 24 / 24 | 100.00% |
| MATH level 2 | 6 | 23 / 24 | 95.83% |
| MATH level 4 | 6 | 19 / 24 | 79.17% |
| MATH level 5 | 6 | 9 / 24 | 37.50% |

Success counts are the same in the 2,048- and 8,192-token runs. The shorter run has 13 truncated MATH answers; the longer run has zero truncations and every answer has a complete boxed final answer. Thus the lower success rate on the sampled difficult problems remains after eliminating cutoff failures. This small, stratified pilot is not a benchmark-wide estimate. Four answers to one question are not four independent questions.

Five of 48 questions have both successes and failures across four answers. More repeated samples will be needed to resolve intermediate probabilities; we should also prioritize breadth rather than spending the entire budget on repeated easy questions.

The initial flexible parser was replaced with a checker that compares only the last complete boxed answer using math-verify 0.8.0. Regrading the short run changed the missing-answer diagnostics but not its correctness counts. Missing complete final answers count as failures under this explicit format policy.

## Manual grading review

Using seed 4671028, randomly sampled four success outputs and four complete-failure outputs from the long run. No truncated outputs existed to sample. All eight final-answer extractions and reference comparisons agreed with the assigned grades. This checks extraction consistency on a small sample, not all reference-answer validity.

Successes included a nested fraction, set-overlap arithmetic, multiplication, and algebraic factorization. Failures included an incorrect counting argument, an invented geometry identity, overlooking the equality case of a sum-of-squares bound, and misunderstanding directional movement in bubble sort. These are useful reasoning failures, rather than missing final-answer formatting. Raw sampled cases remain in the Modal run's `manual_review_sample.json`.

## Decision

Use the 8,192-token policy as the starting point for the larger collection, with truncation checked again at scale. Include both lower and higher source difficulty. Keep the pilot entirely outside final evaluation. Finalize ID/OOD question manifests before generation and use the exact same prompt for extracting features and generating answers. Continue to report mathematical-answer success separately from predictor quality.

Generation after model initialization took approximately 82 seconds (2k limit) and 147 seconds (8k limit) on one H100; these are pilot runtime observations, not an end-to-end evaluation-cost comparison.

Completed Modal apps: short `ap-G0fIRfbjU0Mj4FvfLFsXuw`; long `ap-HlI5vMF1cKrwYU6GNT27NX`; manual review `ap-D83Dmpsrhx8sDofcE58rhg`. No jobs from this pilot remain running after completion.
