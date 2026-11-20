# Broader generalization evaluation

28 October 2026. Evaluate frozen predictors on new questions before changing the training data again.

## Questions being tested

1. Does the mixed-training improvement repeat on new questions from familiar sources?
2. How well does it transfer to new word-problem sources, harder competition math, and science QA?
3. How do training-data choices compare with a simple representation direction and a small nonlinear predictor?

## Evaluation panels

| Panel | Questions | Relationship to predictor training |
|---|---:|---|
| Fresh GSM8K test | 100 | Familiar source and task |
| Fresh MATH trained topics | 100 | Familiar families, balanced across source levels |
| Fresh MATH counting/probability | 100 | Family excluded from training; replication on new questions |
| Fresh MATH geometry | 100 | Family used for earlier development selection; new official test questions |
| SVAMP | 150 | New word-problem source |
| ASDiv | 150 | New word-problem source, scalar numerical references |
| AIME 2024 + 2025 | 60 | New hard competition sources; both 30-question exams |
| DeepMath-103K | 150 | New challenging math source; 15 eligible questions per source shard |
| ARC-Challenge | 150 | New science multiple-choice source and answer format |

Each question receives four independent sampled answers. Planned total: 1,060 questions and 4,240 answers. Dataset versions are pinned. Exclude all questions from the previous data experiment and pilot using normalized question text. Select question membership before observing Qwen outcomes. MATH source difficulty levels are recorded, and DeepMath's own difficulty ratings remain separate.

## Fixed answering and grading policy

Use the same pinned Qwen3-8B and sampling settings as the training-data experiment: non-thinking, temperature 0.7, top-p 0.8, top-k20, 8,192 output tokens. Preserve the boxed-final-answer instruction and exact prompt for feature extraction. ARC options are normalized to A/B/C/D and the prompt requests the option letter.

Use the audited final-answer checker, including question-aware percentage units. Retain the original reference, normalized reference, final response, and stopping reason. ASDiv's trailing parenthesized unit is removed only for scalar numeric answers. Audit a fixed random sample and grading flags by source. A discovered checker bug is corrected consistently across methods and recorded with before/after grades.

## Predictors and baselines

- Constant probability equal to the existing cleaned training success rate.
- Frozen length/count and TF-IDF word-feature predictors.
- Qwen's verbal confidence using the existing single prompt, greedy decoding, eight output tokens. Invalid reports use the existing training success rate; clip probabilities to [0.005,0.995] for scoring.
- Historical MMLU-trained layer-24 predictor.
- Frozen matched-data heads: word problems, easy math, harder math, broad math, and mixed data (796 questions each).
- Frozen full-data layer-24 and final-layer heads, plus the question-coverage versus repetition heads.
- A difference-of-class-means direction inspired by No Answer Needed. Fit the direction on the existing cleaned training representations and outcomes. Fit a monotone mapping from its score to probability on existing development data, for probability-loss comparisons.
- A 256-unit ReLU neural-network head on the same layer-24 vectors and training outcomes, motivated by LLMs Encode Their Failures. Train with binary cross entropy on observed success fractions; select weight decay and early stopping using existing development data.

The last two are controlled implementations under our data and answering policy. The centroid paper's original method reports a ranking score; the probability mapping is an explicit addition here.

All existing heads remain fixed. The two additional methods use only the old training/development split. Save prediction checksums before reading the new outcome labels. No new-source labels are used to adjust probabilities.

## Metrics and comparisons

Apply the same [0.005,0.995] probability bounds to every method when scoring. Primary metrics: per-panel NLL (probability prediction loss), Brier score, and predicted versus observed mean success. Report AUROC for ranking, plus reliability bins. Give each panel equal weight in the overall average. Also report equal-panel averages separately for new external sources and familiar-source panels, and the pooled question-weighted average.

Primary data comparison: mixed versus word-problem training at matched question/answer budget. Secondary data comparison: more questions once versus fewer questions twice at matched answer budget. Compare full-data heads with surface baselines, verbal confidence, the centroid direction and the nonlinear head.

Use paired bootstrap intervals, resampling questions within each panel and preserving all answers to each question. Display results for every panel so success on easy sources does not hide behavior on harder sources. Report source success rates alongside predictor metrics.

## Source references

- https://huggingface.co/datasets/ChilleD/SVAMP
- https://huggingface.co/datasets/EleutherAI/asdiv
- https://huggingface.co/datasets/HuggingFaceH4/aime_2024
- https://huggingface.co/datasets/yentinglin/aime_2025
- https://huggingface.co/datasets/zwhe99/DeepMath-103K
- https://huggingface.co/datasets/allenai/ai2_arc
- https://arxiv.org/html/2509.10625
- https://arxiv.org/html/2602.09924

## Reference audit before outcome scoring

The reference-only audit identified a DeepMath differential-notation question whose reference parses only as raw text. For the DeepMath panel, score questions whose reference has a parsed mathematical expression, and exclude explicit proof requests. Freeze these eligibility decisions and their checksum before outcome scoring. Keep generated records for all selected questions and report the exact scored count per panel.

## Benchmark forecasting

Also evaluate mean success and pass@k for k=1,2,4. Pass@k is the probability that at least one of k independent answers is correct. Forecast each question as1-(1-p)^k, then average over questions. Estimate observed pass@k from the four collected outcomes with1-C(4-c,k)/C(4,k), where c is the correct-answer count; for k=4 this is the indicator of at least one success. Report prediction minus observed frequency per panel. This uses the same frozen probabilities and answers.

## Completed outcome audit

Reviewed 23 sampled outcomes: one success and one failure per panel, plus five format-flagged responses. Corrected Yes/No grading systematically: when the reference is a pure Yes or No, accept a matching leading decision inside the boxed final answer, including a text wrapper and explanation. Checked this normalization on seven positive/negative parsing cases and reviewed all 30 binary-reference questions' extracted answers.

Two questions were quarantined after the outcome audit: one SVAMP item whose reference confuses shirt counts with minutes, and one ARC item with a questionable graph-type reference. The main audited evaluation has 1,051 questions. Also report the original 1,053-question membership with the corrected checker as a sensitivity comparison. Keep the original eligibility checksum and predictions unchanged; save audit decisions and the first grading pass separately. These changes apply to every predictor equally.

For subsequent iterations, use these panels as a regression suite. Use separate question pools for any new training/development work, and reserve fresh questions or whole sources for the next final evaluation. Select predictors using average performance across development sources, including easy/hard math and science. Keep the fixed-budget data comparisons and the same answering/grading policy.
