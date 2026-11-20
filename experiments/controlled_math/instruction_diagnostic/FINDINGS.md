# Findings: grading artifacts and instruction-sensitive forecasts

**Protocol classification — November 7:** Archived custom-protocol diagnostic. These runs use benchmark-source questions with custom generative prompts and checkers. Original and post-hoc scores are preserved separately. Formal benchmark comparisons follow the unchanged official evaluation implementation; custom regrading and prompt variants remain diagnostic results.

The independent development study reveals two separate problems. The original
multiple-choice checker rejects many correct selected options because of their
answer format. After a separate format audit, mathematics forecasts are much
closer than the original results suggested. Science remains overestimated, and
the frozen representation head responds to the answer instruction in a way that
does not track the observed change in choice correctness.

## What was held fixed

Select 160 new diagnostic questions, 20 in each of eight known MMLU subjects.
Each question has two prompts with identical question content, options and option
order. Only the request for a boxed option letter versus option content changes.
Each prompt gets two sampled answers. Heads, scalers, math-dev calibrators,
model revision, sampling settings and output limits are frozen. Predictions are
locked before generation. Another 160 questions remain reserved without features,
predictions or outcomes.

Generation uses one A100-SXM4-80GB with at most 64 active sequences. The 640 answers
contain 262,016 generated tokens and take 434.96 warm seconds (602.4 tokens/s),
excluding loading, features and other stages. This is not a matched speed study.
No L4 inference launched; the user requested A100 before GPU execution.

## The original interpretation needs correction

The primary checker accepts a boxed letter or exact option content, but rejects
many letter-plus-content answers and unboxed explicit final answers. Manual
inspection confirms examples with the correct selected option and correct work,
such as a boxed option label followed by a number or polynomial. These should
not be called reasoning failures.

A separate post-hoc audit identifies a selected option without consulting the
gold answer, then compares that identity with the unchanged official option.
It handles common wrappers, explicit final letters with accompanying content,
and bounded unboxed answer locations. Conflicting exactly matched letter/content
is rejected. An explicit selected letter does not certify its accompanying
explanation. This changes the scoring target from strict output format to
chosen-option correctness; all primary labels and results remain preserved.

| Previous fixed test | Original success | Format-audited choice success | Frozen forecast | Audited bias |
|---|---:|---:|---:|---:|
| 1.7B, MMLU math | 50.00% | 74.50% | 82.53% | +8.03 pp |
| 1.7B, MMLU science | 62.25% | 70.00% | 90.51% | +20.51 pp |
| 8B, MMLU math | 88.75% | 91.00% | 86.95% | -4.05 pp |
| 8B, MMLU science | 90.50% | 92.00% | 89.19% | -2.81 pp |

For 1.7B, the audit recovers 98 additional correct math answers and 31 science
answers out of 400 each, compared with 9 and 6 for 8B. The earlier apparent
size gap and probability bias were partly output-format effects. In particular,
the earlier claim of a 32.53 pp semantic math overestimate was too strong:
24.50 pp is attributable to this scoring difference. The previously reported
all-unparsed-correct bound concerned a narrower parser flag; hybrid answers
could parse as mathematical content yet fail the option-letter comparison.

This audit does not verify every reference or every reasoning step. It keeps
the known source-reference concerns and all official options unchanged.

## Independent letter-arm evidence after the format audit

| New diagnostic group | Frozen forecast | Choice success | Bias | 95% question interval |
|---|---:|---:|---:|---|
| MMLU math, letter request | 82.92% | 79.38% | +3.55 pp | [-4.00, +11.92] pp |
| MMLU science, letter request | 91.93% | 69.38% | +22.55 pp | [+13.87, +31.39] pp |

Each group has 80 questions and 160 answers. The mathematics point forecast is
close; the interval includes zero bias. The science overestimate repeats on new
question identities. Counting all remaining unmapped letter-arm answers correct
would still leave 20.68 pp science overestimation. Math has two unmapped outcomes
and science three, out of 160 each.

![Bias before and after format audit](figures/grading_sensitivity.png)

## The paired instruction result survives the grading check

| Content request minus letter request | Math | Science |
|---|---:|---:|
| Change in frozen forecast | +10.40 pp | +5.56 pp |
| Change in audited choice success | -3.75 pp | -5.00 pp |
| Change in forecast error | +14.15 pp | +10.56 pp |
| 95% interval for forecast-error change | [+8.07, +20.83] pp | [+2.53, +18.28] pp |

The success-change intervals are [-10.00, +1.88] and [-12.50, +2.50] pp. They
include zero, so this does not prove equal performance or a true decline. The
forecast-error-change intervals are positive. Under this tested instruction
change, the head's forecast moves upward without a corresponding measured
increase in success. TF-IDF predictions remain identical by construction.

For the content request, audited success is 75.63%/64.38% in math/science, versus
forecasts of 93.32%/97.48%. Only three/two outcomes remain unmapped. The huge
primary-score drops to 31.25%/20.63% therefore mostly reflect format handling,
and must not be presented as equivalent drops in task-solving ability.

![Paired shifts after the audit](figures/audited_policy_shifts.png)

This is evidence about one output instruction, not all prompt formats. It does
not show that the selected hidden layer, training coverage, or nonlinear capacity
is the cause. It identifies an actionable sensitivity for a later controlled
refinement. Do not assume that probabilities should always be instruction-invariant;
the target answering policy can change real success too.

## Consequences for method comparisons

Rescoring only the two old MMLU groups, while retaining the old GSM8K/MATH labels,
changes 1.7B representation-head four-group score MAE from 19.17 to **11.10 pp**.
The calibrated representation head is **11.23 pp** and calibrated length/counts
is **6.91 pp**. These are point sensitivities, not a full open-math grading audit.

Metric ordering also changes. The raw representation head's NLL is now **0.5959**
versus **0.6255** for raw length/counts. Thus the earlier statement that it loses
on overall NLL belongs to the strict-checker target and should not be transferred
to the audited target. Calibrated head/length NLL is 0.6201/0.6132. Do not claim
statistical separation from these new point summaries alone. Full tables are
in [RESULTS.md](RESULTS.md) and `four_group_format_sensitivity.json`.

## Checks and limits

Twenty primary integrity checks pass, including fixed question identities,
source hashes, matching paired prompts and seeds, locked predictions, complete
answer coverage and untouched reserves. The primary letter-arm checker agrees
with the preceding v2 checker on all outcomes. Agreement did not certify semantic
correctness; both could reject the same valid selected option.

The format sensitivity is post-hoc and has a different target. Its initial
exact-text variant is retained as `format_audit_initial.json`; final parser code
hashes, 16 planted cases and unchanged primary hashes are recorded. Bounded
manual checks cover eight primary outcomes, eight unmapped outcomes and twelve
recovered outcomes, with selections recorded separately. They do not estimate
the remaining reference or parser error rate. Raw audit material stays on Modal.

All intervals resample 2,000 whole questions within subjects, keeping paired
instructions and repeated answers together. They condition on frozen heads and
calibrators, are pointwise, and exclude model-training variation. Known subjects,
normalized exact-match exclusions and historical source use limit generalization
claims. No repair was fitted or selected here.

## Next decision

The user has asked to stop reactive score repair and prioritize an explanation
of the apparent size difference. Subsequent official comparisons are indexed in [the current research entry](../../../RESEARCH_NOTES.md).
Fix a versioned correctness target and separate compliance metric first. The
1.7B-only intervention does not establish size-specific sensitivity. A same-item
8B control would test that explanation without fitting a repair; similar effects
in both solvers would weaken it. No such new run is launched here. The reserved
160 questions remain untouched for later method confirmation.

Hints, the subset baseline and the paused expansion remain deferred. A new
nonlinear final method remains pending. No additional GPU job is required for
the grading sensitivity already completed here.
