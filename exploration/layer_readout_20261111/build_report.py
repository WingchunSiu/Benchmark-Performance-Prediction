"""Render local scientific figures from exported aggregate statistics only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EV = json.loads((HERE / 'evaluate.json').read_text())
FIT = json.loads((HERE / 'fit.json').read_text())
CONTROL = json.loads((HERE / 'extract.json').read_text())
VERIFY = json.loads((HERE / 'verify.json').read_text())
LAYERS = [14, 21, 28]
NAMES = {'cached_final': 'Original final layer', 'layer_14': 'Block 14',
         'layer_21': 'Block 21', 'layer_28': 'Block 28 (re-extracted)',
         'dev_selected': 'Dev-selected layer', 'domain_constant': 'Domain constant',
         'length': 'Length/counts', 'tfidf': 'TF-IDF'}
COLORS = {'cached_final': '#374151', 'layer_14': '#2878b5', 'layer_21': '#de8235',
          'layer_28': '#7b61a8', 'dev_selected': '#2878b5'}
OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                    'axes.spines.top': False, 'axes.spines.right': False,
                    'pdf.fonttype': 42, 'savefig.dpi': 180})


def save(fig, name):
    for extension in ['png', 'pdf']:
        fig.savefig(OUT / f'{name}.{extension}', bbox_inches='tight', facecolor='white')
    plt.close(fig)


fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
for split, color in [('train', '#8a8f98'), ('dev', '#de8235'), ('test', '#2878b5')]:
    values = [EV['suites']['test']['methods'][f'layer_{layer}']['nll'] if split == 'test'
              else FIT['selected'][f'layer_{layer}'][f'{split}_nll'] for layer in LAYERS]
    axes[0].plot(LAYERS, values, 'o-', color=color, label=split)
axes[0].axhline(EV['suites']['test']['methods']['cached_final']['nll'], color='#374151',
                ls=':', lw=1.3, label='Original final: test')
axes[0].set(xlabel='Decoder block (28 total)', ylabel='NLL', xticks=LAYERS,
            title='Same 2,100 labels and linear readout')
axes[0].legend(frameon=False, fontsize=9)
for suite, offset, color, label in [('test', -.08, '#2878b5', 'Covered subjects (600)'),
                                    ('shift', .08, '#de8235', 'Held-out subjects (512)')]:
    for i, layer in enumerate(LAYERS):
        v = EV['suites'][suite]['comparisons'][f'layer_{layer}']['nll']
        low, high = v['ci95']
        axes[1].hlines(i + offset, low, high, color=color, lw=1.6)
        axes[1].plot(v['change'], i + offset, 'o', color=color, label=label if i == 0 else None)
axes[1].axvline(0, color='#777', ls='--', lw=1)
axes[1].set(yticks=range(3), yticklabels=[f'Block {n}' for n in LAYERS],
            xlabel='NLL change versus original final (lower is better)', title='Paired question-bootstrap 95% intervals')
axes[1].invert_yaxis()
axes[1].legend(frameon=False, fontsize=9, loc='lower right')
for ax in axes:
    ax.grid(alpha=.15)
fig.suptitle(f'Qwen3-1.7B depth comparison: dev selects block {FIT["selected_layer"]}', y=1.03)
fig.text(.5, -.04, 'Previously studied official-protocol questions. All layers retained; intervals condition on fitted heads.',
         ha='center', fontsize=9)
fig.tight_layout()
save(fig, 'depth_comparison')

fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2))
for suite, ax, title in [('test', axes[0], 'Covered subjects: 600 questions'),
                        ('shift', axes[1], 'Held-out subjects: 512 questions')]:
    ax.plot([0, 1], [0, 1], '--', color='#aaa', lw=1)
    for name in ['cached_final', f'layer_{FIT["selected_layer"]}']:
        bins = EV['suites'][suite]['calibration'][name]
        xx = np.array([v['predicted'] for v in bins])
        yy = np.array([v['observed'] for v in bins])
        bounds = np.array([v['observed_wilson95'] for v in bins])
        ax.errorbar(xx, yy, yerr=np.maximum(0, np.array([yy - bounds[:, 0], bounds[:, 1] - yy])),
                    color=COLORS[name], marker='s' if name == 'cached_final' else 'o',
                    ms=4, alpha=.85, lw=1.1, label=NAMES[name])
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Mean predicted success', ylabel='Observed success', title=title)
    ax.grid(alpha=.15)
    ax.legend(frameon=False, fontsize=9)
fig.suptitle('Calibration: original versus the layer selected on development', y=1.03)
fig.text(.5, -.04, 'Fixed probability bins of width 0.1; bars are Wilson 95% intervals for each bin. Empty bins omitted.',
         ha='center', fontsize=9)
fig.tight_layout()
save(fig, 'calibration')

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True,
                         gridspec_kw={'width_ratios': [3, 2]})
for suite, ax, title in [('test', axes[0], 'Covered subjects (200 questions each)'),
                        ('shift', axes[1], 'Held-out subjects (256 questions each)')]:
    methods = EV['suites'][suite]['methods']
    cats = list(methods['cached_final']['categories'])
    x = np.arange(len(cats))
    for name, offset, marker in [('cached_final', -.18, 's'), ('layer_14', 0, 'o'), ('layer_21', .18, '^')]:
        ax.plot(x + offset, [100 * methods[name]['categories'][cat]['predicted'] for cat in cats],
                marker=marker, ls='none', ms=6, color=COLORS[name], label=NAMES[name])
    for i, cat in enumerate(cats):
        observed = 100 * methods['cached_final']['categories'][cat]['observed']
        ax.hlines(observed, i - .32, i + .32, color='black', lw=1.6,
                  label='Official observed score' if i == 0 else None)
    ax.set(xticks=x, xticklabels=[cat.capitalize() for cat in cats], ylabel='Success rate (%)', title=title)
    ax.grid(axis='y', alpha=.15)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, -.08), ncol=4, frameon=False, fontsize=9)
fig.suptitle('Every subject forecast: same official outcomes for every readout', y=1.03)
fig.tight_layout()
save(fig, 'subject_forecasts')

fig, ax = plt.subplots(figsize=(7.4, 4.2))
for layer in LAYERS:
    name = f'layer_{layer}'
    trials = FIT['trials'][name]
    xx, yy = [v['C_reference'] for v in trials], [v['dev_nll'] for v in trials]
    ax.semilogx(xx, yy, 'o-', color=COLORS[name], label=NAMES[name])
    chosen = FIT['selected'][name]
    ax.plot(chosen['C_reference'], chosen['dev_nll'], marker='o', ms=11,
            mfc='none', mec=COLORS[name], mew=1.5)
ax.set(xlabel='Reference C (actual C = reference C × 600 / 2100)',
       ylabel='Equal-subject development NLL', title='Model selection: 180 dev questions, 60 per subject')
ax.grid(alpha=.15)
ax.legend(frameon=False)
fig.tight_layout()
save(fig, 'development_selection')

lines = ['# 1.7B representation-layer results', '', EV['scope'], '',
         f'Development selects decoder block **{FIT["selected_layer"]}**. '
         'All candidate depths and the exact cached reference remain below.', '',
         'The backbone, official prompts, answer generation, verifier and all outcome labels are unchanged. '
         'No new solver rollout is used.', '']
order = ['cached_final', 'layer_14', 'layer_21', 'layer_28', 'dev_selected', 'domain_constant', 'length', 'tfidf']
for suite, label in [('test', 'Covered-domain test'), ('shift', 'Separate cached subject shift')]:
    lines += [f'## {label}', '', '| Readout | NLL | Brier | Within-subject AUROC | Score MAE, pp |',
              '|---|---:|---:|---:|---:|']
    for name in order:
        m = EV['suites'][suite]['methods'].get(name)
        if m is None:
            continue
        lines.append(f'| {NAMES[name]} | {m["nll"]:.6f} | {m["brier"]:.6f} | '
                     f'{m["macro_category_auroc"]:.4f} | {m["score_mae_pp"]:.3f} |')
    lines += ['', '| Candidate minus cached final | NLL change [95% interval] | Score-MAE change, pp [95% interval] |',
              '|---|---:|---:|']
    for name in ['layer_14', 'layer_21', 'layer_28', 'dev_selected']:
        v = EV['suites'][suite]['comparisons'][name]
        def cell(field, digits):
            a = v[field]
            return f'{a["change"]:+.{digits}f} [{a["ci95"][0]:+.{digits}f}, {a["ci95"][1]:+.{digits}f}]'
        lines.append(f'| {NAMES[name]} | {cell("nll", 5)} | {cell("score_mae_pp", 3)} |')
    lines += ['', '| Subject | Official score, % | Original final, % | Block 14, % | Block 21, % | Re-extracted final, % |',
              '|---|---:|---:|---:|---:|---:|']
    mm = EV['suites'][suite]['methods']
    for cat in mm['cached_final']['categories']:
        numbers = [100 * mm['cached_final']['categories'][cat]['observed']]
        numbers += [100 * mm[k]['categories'][cat]['predicted'] for k in ['cached_final', 'layer_14', 'layer_21', 'layer_28']]
        lines.append('| ' + cat + ' | ' + ' | '.join(f'{v:.2f}' for v in numbers) + ' |')
    lines += ['']
lines += ['## Development selection', '', '| Layer | Reference C | Actual C | Train NLL | Dev NLL | Selected C |',
          '|---|---:|---:|---:|---:|---|']
for layer in LAYERS:
    for trial in FIT['trials'][f'layer_{layer}']:
        selected = trial == FIT['selected'][f'layer_{layer}']
        lines.append(f'| {layer} | {trial["C_reference"]:g} | {trial["C_actual"]:g} | '
                     f'{trial["train_nll"]:.6f} | {trial["dev_nll"]:.6f} | {"yes" if selected else ""} |')
control = CONTROL['numerical_control']
lines += ['', '## Numerical and source checks', '',
          f'Final-feature mean cosine {control["mean_cosine"]:.9f}; '
          f'p99 absolute old-head logit difference {control["logit_abs_p99"]:.6g}; '
          f'absolute main-test mean probability difference {control["main_mean_probability_abs"]:.6g}.', '',
          f'Extraction: {CONTROL["seconds"]:.1f} seconds on {CONTROL["gpu"]}; '
          f'peak allocated memory {CONTROL["peak_allocated_bytes"] / 2**30:.2f} GiB.', '',
          f'{VERIFY["passed"]}/{VERIFY["total"]} remote checks pass. '
          'Original score and prediction metrics replay exactly. All referenced parent files retain their hashes.', '',
          'Intervals use 2,000 within-subject paired question draws and condition on fitted heads. '
          'The dev set and test suites have been studied before; these are exploratory regression results.', '',
          'Raw prompts, labels, arrays and fitted weights stay on Modal. Local outputs contain only aggregates and figures.', '',
          'Figures: [depth](figures/depth_comparison.png), [calibration](figures/calibration.png), '
          '[subject forecasts](figures/subject_forecasts.png), [dev selection](figures/development_selection.png).']
(HERE / 'RESULTS.md').write_text('\n'.join(lines) + '\n')

checks = {'remote_checks': VERIFY['all_passed'], 'all_anchor_replays': all(EV['anchor_replay'].values()),
          'selected_layer_dev_minimum': FIT['selected_layer'] == min(LAYERS, key=lambda n: (FIT['selected'][f'layer_{n}']['dev_nll'], -n)),
          'numerical_control': CONTROL['numerical_control']['passed']}
for suite, count in [('test', 600), ('shift', 512)]:
    for name, value in EV['suites'][suite]['methods'].items():
        checks[f'{suite}/{name}/count'] = value['questions'] == count
        checks[f'{suite}/{name}/mae'] = abs(value['score_mae_pp'] - np.mean([abs(v['bias_pp']) for v in value['categories'].values()])) < 1e-10
    for name, bins in EV['suites'][suite]['calibration'].items():
        checks[f'{suite}/{name}/calibration_count'] = sum(v['questions'] for v in bins) == count
for name in ['depth_comparison', 'calibration', 'subject_forecasts', 'development_selection']:
    checks[name + '/exports'] = all((OUT / f'{name}.{ext}').stat().st_size > 1000 for ext in ['png', 'pdf'])
checks = {k: bool(v) for k, v in checks.items()}
assert all(checks.values()), [k for k, v in checks.items() if not v]
result = {'checks': checks, 'passed': sum(checks.values()), 'total': len(checks), 'all_passed': all(checks.values())}
(HERE / 'local_verification.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({'local_checks': result['passed'], 'selected_layer': FIT['selected_layer'], 'figures': 4}))
