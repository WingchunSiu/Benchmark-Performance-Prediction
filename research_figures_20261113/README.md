# Research figures and proposed experiment refinements

November 13, 2026. The user asked whether the newly added ML drawing skill
suggested better experiments or more informative scientific figures.
The new locally available skill is
`/Users/michaelx/.codex/skills/scientific-figure-making/SKILL.md`.
Its design-theory, common-patterns and API references supply typography,
semantic palette, multi-panel and vector-export conventions. The experimental
interpretations below come from this project's recorded results.

These are working figure drafts and a research proposal, not a new empirical
study. No model, outcome label, dev/test identity or selected layer is changed.
No Modal job, solver generation or head refit is launched.

## Evidence figure

![Four research questions](figures/research_evidence.png)

**Draft caption.** Qwen3-1.7B pre-generation outcome prediction. (a) The original
2100-label final-layer pooled readout minus simple baselines on 600 covered-
subject test questions. Points show NLL differences; horizontal lines show
2000-draw paired question-bootstrap 95% intervals, conditional on fitted heads.
(b) Predicted minus official subject scores for the same readout. Blue circles
are the three covered subjects, each n=200; red triangles are the separate
cached biology/physics subject-shift diagnostic, each n=256. These are point
estimates. (c) Layer comparisons against the exact cached final-layer reference.
Gray diamonds show dev point differences; blue circles and lines show covered-
subject test differences and paired 95% intervals. C is selected per layer,
then depth is selected on dev. All three layers select the same reference C.
(d) The nested 600/1200/2100-label learning curve on the same fixed covered-
subject test. Arrows indicate increasing training-label budget. Both axes are
loss/error, so the preferred direction is down and left. These are point
estimates from one fixed nested training sample, not independent repeated fits.
All these dev/test questions have been studied before; the figure summarizes
existing exploratory/regression evidence rather than new confirmation data.

This presentation makes the contrast and reference explicit, puts sample counts
beside subject results, exposes signed mean-score error and keeps the outcome-
loss/aggregate-score distinction visible. It does not infer a cause from a
dev/test ordering difference or imply that the three learning-curve points
estimate a scaling exponent.

## Method information-flow figure

![Prediction and supervision](figures/method_information_flow.png)

**Draft caption.** The prediction path uses the exact question prompt, the
frozen answering model's last-token prefill representation, a training-fitted
scaler/readout and probability averaging. During training, historical questions
also receive full rollouts and official grading. Their binary outcomes supervise
the readout; only its parameters are optimized. At evaluation the readout and
scaler are frozen. Generated target answers and their outcomes are not predictor
inputs. The lower branch describes offline training supervision, not a
requirement to generate target answers before forecasting a new score.

The diagram describes the current method. Safety screening is a downstream
application idea and adds no trained safety component to this figure.

## Refine the next experiment by separating two sampling effects

The existing records motivate two distinct hypotheses. They remain untested:

1. **Development-selection sensitivity.** Hold the three fitted layer heads and
   their selected C values fixed. Resample the existing 180 dev questions within
   subject and report how often each fixed head is selected, along with paired
   dev-loss differences. This measures sensitivity to the observed dev questions.
   Selection frequencies are bootstrap frequencies, not posterior probabilities
   that a layer is best. They condition on the already fitted heads and original
   C selection. Keep every original test prediction and primary result unchanged.
2. **Training-sample sensitivity.** Fix block 28 and the current regularization.
   Refit the same head on a predeclared number of subject-stratified bootstrap
   samples of the 2100 training questions. Use the same rows, labels, features
   and transforms; do not add data or tune on test. Plot the dispersion of
   subject forecasts and NLL/score-error endpoints across refits. Report both
   refit variability and the existing conditional question-bootstrap intervals.

These two checks keep the main model family fixed and can use the cached Modal
features on CPUs. They separate dev sampling from training sampling. If changing
dev questions rarely changes the choice, then that observation directs attention
to the dev/test sampling relationship rather than unstable selection itself.
No such result has been measured in this figure-making step.

The next research decision can use these diagnostics before adding another
architecture or training collection. Do not choose a new main head by the
best-looking subgroup in these retrospective plots.

## Remaining figure refinements

- Future repeated-fit learning curves can show the individual fixed seeds and
  training-refit uncertainty; label how those differ from test-question intervals.
- Calibration plots should show bin counts, through marker area or a small
  count panel, alongside rate intervals. Keep bin definitions fixed and make
  sparse extreme-probability bins easy to identify.
- Keep method colors consistent across figures. Use marker shape and explicit
  labels for covered versus held-out subjects. Keep official score and prediction
  quantities in their original units.
- Use the full covered-domain comparison for the principal contrast; display
  all held-out subjects together in a separate transfer panel.

## Reproduction and verification

Run `build_figures.py` from this folder with the project's Python 3.11.
It reads only three existing local aggregate JSON files, records their SHA256
hashes in `manifest.json`, checks count/contrast/unit consistency and emits two
figure triplets: 300-dpi PNG, vector PDF and SVG with editable text. Statistical
quantities are reused from their original analyses; no new interval is invented.
The evidence figure is laid out at 7.2 inches wide for a full-width report figure.
Both figures were inspected as rendered PNGs. Publication placement and final
captions can be adjusted when the 5–6-page manuscript is assembled.
