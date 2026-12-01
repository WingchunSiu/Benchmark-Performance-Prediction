"""Build the aggregate-only relative-NLL table and exploratory figure."""
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'presolve-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / 'relative_nll.json').read_text())
C = DATA['cases']
MAIN = [
    ('midterm/all_data_final', 'Midterm 8B, nine groups', 'Midterm 8B'),
    ('current/mmlu_only/mmlu_covered', 'Current 1.7B, covered', '1.7B: covered'),
    ('current/mmlu_only/mmlu_subject_shift', 'Current 1.7B, subject shift', '1.7B: subject shift'),
    ('current/mmlu_only/mmlu_eight_subjects', 'Current 1.7B, eight subjects', '1.7B: eight subjects'),
    ('matched_scale/qwen8/test', 'Official 8B, covered, n2100', '8B: covered'),
    ('matched_scale/qwen8/shift', 'Official 8B, subject shift, n2100', '8B: subject shift'),
]


def pct(x):
    return f'{100*x:.2f}%'


def interval(x, multiplier=1):
    return '[' + ', '.join(f'{multiplier*v:+.3f}' for v in x) + ']'


text = '''### Baseline-relative NLL and net log-score gain — November 26

The user requested one baseline-relative scoring rule for midterm and current results. Use three explicitly named references, with original group weights and memberships unchanged:

1. **Training-rate constant:** the original frozen training prevalence. This is an available baseline without evaluation outcomes. Improvement can reflect both recognizing easy/hard groups and distinguishing questions within a group.
2. **Hindsight group-rate constant:** the observed success rate within each evaluation subject/panel. This retrospective reference gives the constant the correct prevalence for each group. Remaining improvement measures net question-specific log-score value after that advantage has been removed.
3. **Cross-fit group-rate constant:** the previously saved five-fold rate estimate, excluding the evaluated question. This checks sensitivity to estimating the group rate; it still uses evaluation-label access and is a diagnostic.

For each reference, compute `gain = macro NLL_constant − macro NLL_predictor`, `relative reduction = gain / macro NLL_constant`, and `gain in bits = gain / ln(2)`. First average questions within each group, then average groups equally, then take the ratio. Do not average per-group percentages. These bits quantify net predictive log-score improvement, including the effect of probability errors; they are not a direct estimate of mutual information, all available task information, or a representation ceiling. Positive means better than the named constant.

#### Unified point comparison

| Setting | Predictor NLL | Training constant NLL | Reduction vs training constant | Hindsight group constant NLL | Reduction vs group constant | Net group-relative gain (bits) |
|---|---:|---:|---:|---:|---:|---:|
'''
for key, label, _ in MAIN:
    v = C[key]; m = v['macro']; a = v['gains']['training_prior']; b = v['gains']['hindsight_group_rate']
    text += f"| {label} | {m['predictor_nll']:.4f} | {a['reference_nll']:.4f} | {pct(a['relative_reduction'])} | {b['reference_nll']:.4f} | {pct(b['relative_reduction'])} | {b['gain_bits']:+.4f} |\n"
text += '''
The latest 1.7B head uses 2,015 eligible training rows after the existing overlap audit. The older matched-size study uses 2,100 rows for each solver. In that strictly matched study, 1.7B covered NLL is 0.6195, training-constant reduction 10.45%, group-constant reduction 9.68%, and net group-relative gain 0.0957 bits. Its shift values are 0.6591, 6.27%, 3.09%, and 0.0303 bits. Both matched 1.7B rows and all midterm training variants are retained in the aggregate JSON. Historical versus official datasets and answering policies still differ; this is a common scoring language, not a controlled comparison of methods on identical tasks.

#### Paired uncertainty and rate-estimation sensitivity

Use 2,000 question resamples within each fixed group, preserving a question's repeated answers. Each bootstrap recomputes its hindsight group rate and entropy. Predictors and original training priors remain fixed. Cross-fit-rate intervals hold the existing cross-fit forecasts fixed, so they exclude rate-refitting variability. All intervals exclude predictor-training variability and are pointwise.

| Setting | Group-relative gain, nats [95% interval] | Group-relative gain, bits [95% interval] | Reduction vs cross-fit group rate |
|---|---:|---:|---:|
'''
for key, label, _ in MAIN:
    b = C[key]['gains']['hindsight_group_rate']; cf = C[key]['gains']['crossfit_group_rate']
    text += f"| {label} | {b['gain_nats']:+.4f} {interval(b['gain_nats_ci95'])} | {b['gain_bits']:+.4f} {interval(b['gain_bits_ci95'])} | {pct(cf['relative_reduction'])} |\n"
text += '''
The eight-subject result is close to zero: −0.72% against the hindsight rate and +1.41% against the cross-fit rate; both corresponding gain intervals include zero. Its within-subject AUROC remains 0.620. The measured interpretation is ranking signal whose net probability-score benefit is small and sensitive to group-rate estimation, rather than evidence that all question information is absent.

#### What this changes in our interpretation

- **Midterm's advantage is smaller after accounting for group prevalence.** Its 43.95% improvement over the training constant becomes 12.62% over the group-rate reference. The training constant predicts 91.8% success even on the AIME group, whose observed rate is 23.3%. Learning which groups are easy or hard is useful for capability evaluation, but differs from distinguishing their individual questions.
- **Covered-domain prediction is a substantive positive result in both periods.** Midterm, current 1.7B covered, and 8B covered improve on the hindsight group constant by 12.6%, 9.9%, and 14.3%, respectively; all three absolute-gain intervals are above zero. Raw NLL 0.305 versus 0.618 therefore does not imply a twofold loss of question-specific predictive value. In absolute log-score units, the corresponding gains are 0.064, 0.098 and 0.126 bits per question's binary outcome, with repeated outcomes averaged within question.
- **The main unresolved weakness is subject transfer.** Current 1.7B shift improves 3.7% over its group-rate reference; the eight-subject net improvement is approximately zero. The 8B shift value is 3.9%. Their hindsight-reference gain intervals include zero. The available training-constant comparisons are still positive: 7.1%, 4.0%, and 5.8%, respectively. Both statements matter: some forecasting value remains, while the additional within-group net benefit is less stable.
- **A loss difference is not pure ranking information.** The midterm word-only head has AUROC 0.791 but group-relative loss reduction −29.27%; probability errors offset its useful ranking. Mixed training has 9.42% group-relative reduction and final-layer full-data training has 12.62%. Keep AUROC and probability-scale diagnostics alongside NLL gains.

There is an exact arithmetic decomposition:

`training_constant_NLL − predictor_NLL = (training_constant_NLL − group_rate_NLL) + (group_rate_NLL − predictor_NLL)`.

For midterm this is `0.23940 = 0.19532 + 0.04408` nats. The first term is 81.6% of the total training-constant gap; for current 1.7B covered it is 8.7%. These fractions describe the gap between the two references, not a causal attribution of learned mechanisms. Report the available training baseline, the retrospective within-group diagnostic, and raw NLL together. Do not replace official results or promote any post-hoc diagnostic into a new method score.

[Protocol](relative_nll_protocol.json) · [CPU runner](relative_nll.py) · [All aggregates and group results](relative_nll.json) · [Figure/report builder](build_relative_nll_report.py)

All ten cases exactly reproduce the earlier point NLLs and constants. Source hashes are unchanged. This calculation used 13.3 seconds of remote CPU work, zero GPU, zero new answers, and zero predictor/calibrator fits. Remote results and source are under `execution/prediction_diagnostics_v1/relative_nll_v1` in the existing run. Raw arrays stay on Modal.

```sh
modal run experiments/task_information/full_task_history/relative_nll.py
python3 experiments/task_information/full_task_history/build_relative_nll_report.py
```

![Baseline-relative NLL and net log-score gain](figures/relative_nll.png)

'''
report = ROOT / 'RESULTS.md'; old = report.read_text()
heading = '### Baseline-relative NLL and net log-score gain — November 26'
next_heading = '### Updated interpretation and prior-experiment audit'
if heading in old:
    a = old.index(heading); b = old.index(next_heading, a)
    new = old[:a] + text + old[b:]
else:
    assert old.count(next_heading) == 1
    new = old.replace(next_heading, text + next_heading, 1)
report.write_text(new)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold'})
fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.5), layout='constrained')
y = np.arange(len(MAIN)); labels = [r[2] for r in MAIN]
ax = axes[0]
for shift, ref, color, label in [(-.16, 'training_prior', '#A9BAC5', 'Training-rate constant'),
                               (.16, 'hindsight_group_rate', '#257BA4', 'Hindsight group-rate constant')]:
    values = np.array([100 * C[key]['gains'][ref]['relative_reduction'] for key, _, _ in MAIN])
    ax.barh(y + shift, values, height=.29, color=color, label=label)
    for j, value in enumerate(values):
        ax.text(value + .8, j + shift, f'{value:.1f}%', va='center', fontsize=9)
ax.axvline(0, color='#39434A', lw=.7)
ax.set(title='A  Relative NLL reduction depends on the baseline', xlabel='NLL reduction (%)', yticks=y, yticklabels=labels, xlim=(-6, 53))
ax.invert_yaxis(); ax.legend(frameon=False, fontsize=9, loc='lower right')
ax.grid(axis='x', alpha=.12)
ax = axes[1]
values = np.array([C[key]['gains']['hindsight_group_rate']['gain_bits'] for key, _, _ in MAIN])
lo = np.array([C[key]['gains']['hindsight_group_rate']['gain_bits_ci95'][0] for key, _, _ in MAIN])
hi = np.array([C[key]['gains']['hindsight_group_rate']['gain_bits_ci95'][1] for key, _, _ in MAIN])
ax.errorbar(values, y, xerr=np.stack([values - lo, hi - values]), fmt='o', color='#257BA4', capsize=3, lw=1.6)
for j, value in enumerate(values):
    ax.annotate(f'{value:+.3f}', (value, j), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=9)
ax.axvline(0, color='#39434A', lw=.8, linestyle='--')
ax.set(title='B  Net gain beyond group prevalence', xlabel='Log-score gain per outcome (bits), with 95% interval', yticks=y,
       yticklabels=labels, xlim=(-.065, .18), ylim=(-.7, len(y)-.3))
ax.invert_yaxis(); ax.grid(axis='x', alpha=.12)
fig.suptitle('What do the frozen predictors add beyond a constant?', fontsize=15, fontweight='bold')
fig.supxlabel('Equal subject/panel weights. Hindsight group rates use evaluation labels for diagnosis; they are not deployable forecasts.\nPreviously inspected tasks; fixed-predictor question bootstrap. Latest 1.7B uses 2,015 training rows; paired-size references use 2,100.',
              fontsize=9, color='#4B5563')
figures = ROOT / 'figures'; figures.mkdir(exist_ok=True)
fig.savefig(figures / 'relative_nll.png', dpi=180)
fig.savefig(figures / 'relative_nll.svg')
plt.close(fig)
print('Updated RESULTS.md with unified comparisons, intervals, and figure.')
