# Bounded manual review

November 7, 2026. Raw questions and response tails were inspected through Modal
without local raw exports. Three selections serve different purposes: eight
outcome-stratified primary examples, up to two unmapped outcomes in each of four
group/instruction cells (eight), and twelve recovered outcomes spanning the new
1.7B data and both old solvers. These are bounded reviews, not error-rate estimates.

## Confirmed format failures

| Dataset / record / sample | Check |
|---|---|
| New 1.7B / 84 / 1 | The response enumerates the binomial coefficients and correctly selects A, with content 4. A text-wrapped letter-plus-number box is rejected by the primary checker. |
| New 1.7B / 44 / 1 | The volume integral yields pi/3 and the boxed final selection is A with a LaTeX expression. The explicit letter is clear despite the Unicode/LaTeX content difference. |
| New 1.7B / 200 / 0 | The acid calculation and pKa match the selected option D. The mixed letter/numeric box is rejected by the primary checker. |
| New 1.7B / 307 / 1 | The entire short response explicitly selects D and copies its content. It has no box. |
| New 1.7B / 131 / 1 | Simplifying 60/72 gives the selected option D. The wrapped letter-plus-content box identifies that choice. |
| New 1.7B / 50 / 1 | The independent-complement calculation gives 15/64. The final box selects B and supplies that fraction. |
| New 1.7B / 317 / 0 | The response starts with the explicit official option A, followed by an explanation. The audit extracts a selected choice, not an independently certified factual explanation. |
| Old 1.7B / 3097 / 0 | Polynomial addition modulo eight gives the selected option A. The mixed box was rejected. |
| Old 1.7B / 3178 / 0 | Three permutations of the eligible dice values give 1/72. The final mixed box selects B. |
| Old 1.7B / 3125 / 1 | The final linear map gives 9 and explicitly selects A. Earlier false starts do not change the final choice. |
| Old 1.7B / 3374 / 0 | Dividing the charge by the elementary-charge magnitude gives the value associated with final option A. Unicode and LaTeX notations differ, but the selected letter is explicit. |
| Old 8B / 3153 / 0 | The derivative and tangent-line result match final option A. The letter-plus-equation box was rejected. |
| Old 8B / 3402 / 0 | The kinematic calculation gives about 8.94 seconds and selects the 9.0-second option A. The box also contains units. |

The recovered selection also includes new records 103, 315 and 195, whose final
explicit choices agree with their unchanged official references. The independent
primary/unmapped review contains additional cases beyond this table. Remote files
`manual_examples.json`, `mapping_audit_examples.json` and
`format_audit_examples.json` preserve the selected raw evidence.

## Real errors still occur

The primary review includes a toothpaste price/volume calculation that selects
the wrong option, an incorrect largest-element-order argument for a permutation
group, and an incorrect positional naming of a benzene substitution pattern.
The format audit does not change those wrong choices into correct ones. Other
accepted answers contain inconsistent intermediate reasoning, which chosen-option
scoring does not certify.

## Audit policy and limits

The format audit matches a selected option before comparing it with gold. It
uses the last complete box, or bounded unboxed final-answer locations. A final
explicit letter with a reformatted expression can identify the chosen option
even when its accompanying expression is not an exact string copy. An exactly
matched contradictory option is rejected. Sixteen planted cases check wrappers,
wrong choices, contradictions and non-answer text.

The first exact-text sensitivity undercounts familiar wrappers and mixed boxes;
its aggregate result is retained. The final sensitivity is post-hoc and is not a
new fitted predictor. No official reference, primary label, model, calibration
parameter or locked prediction was overwritten. The small review does not certify
all source references, all parser decisions or all reasoning steps.
