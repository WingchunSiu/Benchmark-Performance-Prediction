# Manual review of the joint logistic reference and trained MoE

December 5, 2026. We inspected nine archived answers under the [fixed selection protocol](error_review_protocol.json). The seven source-development cases cover the most confident official failure in each of five source groups and the least confident official pass in knowledge and in code. The two GPQA Diamond cases are official failures with the largest increase in predicted success from the retained logistic reference to the trained MoE. The MoE is the dev-log-loss checkpoint, warm initialization with decay 0.1 at epoch 5, seed 467. Probabilities in the table concern individual cases. The selection illustrates error mechanisms.

| Case | Retained LR | Trained MoE | Official | Review |
|---|---:|---:|---|---|
| Chemistry dev, 2052 | 66.0% | 69.0% | Fail | The answer computed 0.010 mol of oxygen correctly and selected option C. Option E contained that value. |
| Engineering dev, 2121 | 67.9% | 94.0% | Fail | The answer used the horsepower formula and evaluated its numerator as 21,000 instead of 105,000. The correct result is about 20 hp. |
| Math dev, 2144 | 68.7% | 89.5% | Fail | The response correctly derived the second score as 18 plus 4. It selected G, which had the numerical answer with the wrong equation. H had the correct equation and value. |
| CRUXEval-output dev, `sample_370` | 57.0% | 70.3% | Fail | The response treated a string as all whitespace. The final letter causes the function to return false. |
| MBPP+ dev, `Mbpp/432` | 67.3% | 65.9% | Fail | The solution averaged the first and third arguments, yielding 25 on the stated example. The prompt specifies 20. |
| Engineering dev, 2091 | 23.2% | 16.9% | Pass | The solver selected the accepted thermocouple option. Its explanation did not calculate the two temperatures and gave the opposite direction for the second reading. The official label remains a pass. |
| CRUXEval-output dev, `sample_231` | 26.7% | 17.7% | Pass | The input makes both branch tests false, so the function returns 2. The solver returned 2. |
| GPQA Diamond, `recpki12iG9RUGrz9` | 26.7% | 80.1% | Fail | The response identified pair production but treated the bottom-quark pair as allowed without checking the mass threshold. It selected D, while the official answer is B. |
| GPQA Diamond, `recI1ls9OXdxatHQn` | 25.1% | 78.3% | Fail | The response discarded the imaginary term of the wave function. Its squared magnitude contributes 0.5 to the normalization integral over the stated range. With that term, a is about 0.85, the official choice B. The response chose A. |

The MMLU-Pro cases distinguish reasoning progress from official success. One answer used the right formula and made an arithmetic error. Two reached the right value and selected a wrong option. The CRUXEval example shows that a short program can also have an easy-to-miss branch condition. The two selected GPQA cases show that the trained MoE can assign high success probabilities to substantive failures even where the retained reference assigns low probabilities. This case review complements the separate aggregate routing diagnosis. The diagnostic checkpoint in that analysis is specified in [DEBUG.md](DEBUG.md).

The script checked archived forecast replay and joined GPQA's benchmark-local answer indices to the combined query rows in cohort order. All 198 joined GPQA labels matched. The run generated no answers, fitted no predictors, and made no official label changes. Raw text remains with the original Modal artifacts. [Case metadata](error_review.json) · [Modal review run](https://modal.com/apps/michaelxiao1219/main/ap-3NL6T5SpNVUfOoyMZrwmOl)

Reproduce from this directory with `modal run error_review.py --show-examples`.
