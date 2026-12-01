"""Build an exploratory aggregate figure and the existing report's stability section."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
d = json.loads((ROOT / 'stability_results.json').read_text())
names = ['train_fixed_C', 'dev_only', 'train_reselect', 'joint']
labels = ['Train, fixed C', 'Dev selection only', 'Train + fixed dev', 'Train × dev']
colors = ['#197278', '#d28b24', '#547aa5', '#75507b']
base = d['baseline']

fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), layout='constrained')
sd = [100*d['arms'][name]['stability']['probability_sd_median'] for name in names]
axes[0].barh(np.arange(4), sd, color=colors, height=.58)
for i, value in enumerate(sd):
    axes[0].text(value+.12, i, f'{value:.2f}', va='center', fontsize=10)
axes[0].set(yticks=np.arange(4), yticklabels=labels, xlim=(0, 7.5),
            xlabel='Median per-question probability SD (percentage points)',
            title='Training samples move item predictions more')
axes[0].invert_yaxis()
for i, name in enumerate(names):
    v = d['averages'][name]
    x = v['delta_vs_baseline']['nll']
    lo, hi = v['paired_query_ci95']['nll']
    axes[1].errorbar(x, i, xerr=[[x-lo], [hi-x]], fmt='o', color=colors[i], capsize=4, ms=6)
axes[1].axvline(0, color='#5f6368', linestyle='--', linewidth=1)
axes[1].set(yticks=np.arange(4), yticklabels=labels, xlabel='Average-predictor NLL minus original baseline',
            title='Averaging does not improve the full-data fit')
axes[1].invert_yaxis()
axes[1].ticklabel_format(axis='x', style='plain', useOffset=False)
for ax in axes:
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', alpha=.15)
    ax.set_axisbelow(True)
fig.suptitle('1.7B fitting stability: 50 training draws × 200 development draws', fontsize=13)
fig.supxlabel('Right: paired-question 95% intervals conditional on the frozen averages. Original NLL = 0.6178.\nExisting official outcomes; no new answers or GPU computation.', fontsize=9)
(ROOT / 'figures').mkdir(exist_ok=True)
for extension in ['png', 'svg']:
    fig.savefig(ROOT / 'figures' / ('fitting_stability.' + extension), dpi=180)
plt.close(fig)

lines = [
'### Completed 1.7B fitting stability — November 27', '',
'**Decision:** retain the original full-data logistic predictor. The registered average does not improve covered-domain NLL or ranking. Stop expanding resampling/ensembling as the immediate improvement route. Continue iteration on 1.7B; 8B remains deferred by the user.', '',
'[Pre-fit hypotheses and controls](stability_protocol.json) · [Aggregate results](stability_results.json) · [Fit lock](stability_fit.json) · [Runner](fit_stability.py)', '',
'#### Frozen design and replay', '',
'Use the original 2,015 training questions (695 chemistry, 700 engineering, 620 math), 168 development questions (59/60/49), and 600 covered-domain regression questions (200 each). Preserve cached complete-official-prompt features, solver policy, official outcomes, train-only scaling, and the retained mean-loss penalty grid: C_reference = .0001/.001/.01, actual C = C_reference × 600/2015. This is the full-task-history baseline; the separate benchmark-specific grid uses reference_n=2015 and is not substituted.', '',
'Fit all three penalties to the original training data and each of 50 stratified question-bootstrap training sets: 153 CPU fits. Independently draw 200 stratified development bootstraps, then cross the 50×200 combinations for selection. Refit the scaler within each training resample. Preserve outcome imbalance within each subject rather than outcome-stratifying. All choices and uniform probability averages were saved and hashed before reading query outcomes. The baseline reproduces with maximum prediction error 6.83e-15 and development-loss error 4.32e-14.', '',
'Four controlled arms distinguish training-sample sensitivity at fixed C, development-only selection, training resampling with fixed original development selection, and their full crossing. Bootstrap multisets contain repeated questions; this is sensitivity around the empirical pools, not 50 independently collected datasets. The 600 queries were already inspected before this experiment.', '',
'#### Where variability comes from', '',
'| Arm | Item probability SD, median / p90 (pp) | Mean within-subject rank correlation with baseline | Lowest-quartile overlap | NLL across resamples, mean ± SD |',
'|---|---:|---:|---:|---:|']
for name, label in zip(names, labels):
    v = d['arms'][name]; s = v['stability']; m = v['metrics']['nll']
    lines.append(f"| {label} | {100*s['probability_sd_median']:.2f} / {100*s['probability_sd_p90']:.2f} | {s['within_subject_spearman']['mean']:.3f} | {100*s['lowest_quartile_overlap']['mean']:.1f}% | {m['mean']:.4f} ± {m['sd']:.4f} |")
f = d['factorial_probability_variance']['fraction']
nf = d['factorial_nll_variance']['fraction']
lines += ['',
f"The crossed per-question probability variance splits into training main effect **{100*f['training']:.1f}%**, development main effect **{100*f['development']:.1f}%**, and interaction **{100*f['interaction']:.1f}%**. These shares concern refit/selection-induced prediction variance, not fractions of total prediction error.", '',
'Development-only resampling retains the original C_reference=.001 in 178/200 draws (89%); the remaining 22 choose .0001, and none chooses .01. The alternative .0001 model has query NLL .6488 versus .6178 for the original choice. This occasional change creates larger NLL dispersion even though it changes item ranks much less than training resampling.', '',
f"Metric dependence matters: the factorial decomposition of **aggregate NLL variation** is {100*nf['training']:.1f}% training, {100*nf['development']:.1f}% development, and {100*nf['interaction']:.1f}% interaction. Thus the pre-fit prediction that training sampling dominates is supported for item probabilities/ranks, not uniformly for every metric.", '',
'#### Does averaging improve the original predictor?', '',
'| Predictor | Macro NLL | Within-subject AUROC | ΔNLL vs baseline [conditional 95% interval] | ΔAUROC [conditional 95% interval] |',
'|---|---:|---:|---:|---:|',
f"| Original full-data fit | {base['nll']:.4f} | {base['auroc']:.4f} | — | — |"]
for name, label in zip(names, labels):
    v = d['averages'][name]; m = v['metrics']; delta = v['delta_vs_baseline']; ci = v['paired_query_ci95']
    lines.append(f"| Average: {label} | {m['nll']:.4f} | {m['auroc']:.4f} | {delta['nll']:+.4f} [{ci['nll'][0]:+.4f}, {ci['nll'][1]:+.4f}] | {delta['auroc']:+.4f} [{ci['auroc'][0]:+.4f}, {ci['auroc'][1]:+.4f}] |")
lines += ['',
'The primary fixed-C average improves over its average bootstrap member (.6270→.6192), but not over the original full-data fit (.6178). Its NLL change is +.00134 [−.00019,+.00296], and AUROC change is −.00150 [−.00580,+.00237]. Probability averaging removes the measured member variance, as confirmed by the exact Brier decomposition, without producing held-out improvement over the original fit. Every registered average has a higher NLL point estimate. The dev-only, reselected-training and joint-average NLL intervals lie above zero.', '',
'The paired intervals resample evaluation questions 2,000 times within subjects, conditional on the frozen averages. The resampling standard deviations in the preceding table summarize fitting/selection variability. They are different uncertainty quantities and are not combined into a total population confidence interval.', '',
'#### Per-subject check', '',
'| Subject | Baseline NLL / AUROC | Fixed-C average NLL / AUROC |',
'|---|---:|---:|']
for g in sorted(base['groups']):
    a = base['groups'][g]; b = d['averages']['train_fixed_C']['groups'][g]
    lines.append(f"| {g} | {a['nll']:.4f} / {a['auroc']:.4f} | {b['nll']:.4f} / {b['auroc']:.4f} |")
lines += ['',
'Engineering has the weakest baseline ranking (.644), versus chemistry .717 and math .739. Averaging does not improve any subject NLL; chemistry AUROC ties the baseline and the other two decrease. The existing permitted-domain-head and layer experiments remain relevant precedents, rather than automatically becoming new proposals.', '',
'#### Compare predictions with results and update the explanation', '',
'- **Training sampling matters for individual predictions:** median probability SD is 5.84 pp and lowest-quartile overlap is about 80%. Development-only changes are smaller for item probabilities and ranks. The pre-fit directional expectation is supported for these measurements.',
'- **The current original penalty choice is stable and effective within the tested grid:** 89% of dev resamples retain it; no alternative penalty has better query NLL or AUROC in this registered comparison. Occasional stronger-penalty selection explains the dev-only loss jumps.',
'- **No averaging progress:** the forecast of at most modest gains is consistent with the data; the actual point estimates show no gain. Averaging recovers part of the degradation of bootstrap members but does not improve the original full-data head. Retain the original predictor and its established data/penalty rule.',
'- **Next decision:** lower the priority of more bagging, larger resampling counts, or selection-grid sweeps. The remaining question is which outcome-relevant information the 1.7B readout misses. A subsequent information/representation comparison needs a distinct hypothesis and controls beyond the completed layer, pooling, prefix and trajectory experiments. No second experiment or 8B work is launched by these results.', '',
'#### Verification and cost', '',
f"All {len(d['verification'])} artifact/numerical checks pass, including source immutability, baseline replay, selection replay, sklearn AUC parity, pre-outcome prediction locking, and both variance identities. Four local numerical tests pass. All 153 fits converge; maximum optimizer iterations = {d['execution']['max_optimizer_iterations']}.", '',
f"Measured remote fit work: {d['execution']['fit_seconds']:.1f} seconds; scoring: {d['execution']['evaluation_seconds']:.1f} seconds, on one 4-CPU worker. Startup/network overhead is additional. Zero GPU, zero new solver answers, zero new feature extraction. Raw resample identities, per-question forecasts, scalers and all fitted models remain at `{d['protocol']['destination']}`. Local files contain aggregates, code, protocol and the exploratory figure.", '',
'![1.7B fitting stability](figures/fitting_stability.png)', '']
report = ROOT / 'RESULTS.md'
text = report.read_text()
marker = '\n### Completed 1.7B fitting stability — November 27\n'
if marker in text:
    text = text.split(marker, 1)[0]
report.write_text(text.rstrip() + '\n\n' + '\n'.join(lines))
print(json.dumps({'report': str(report), 'figure': str(ROOT / 'figures/fitting_stability.png')}))
