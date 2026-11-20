"""Research figures from existing aggregates. No refits or benchmark changes."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
FIGURES = ROOT / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)
INPUTS = {
    'layer_evaluation': PROJECT / 'experiments/coverage_readouts/layer_readout/evaluate.json',
    'layer_fit': PROJECT / 'experiments/coverage_readouts/layer_readout/fit.json',
    'learning_curve': PROJECT / 'experiments/coverage_readouts/training_scale/evaluation.json',
}
DATA = {k: json.loads(p.read_text()) for k, p in INPUTS.items()}
EV, FIT = DATA['layer_evaluation'], DATA['layer_fit']
BLUE, BLUE_LIGHT, RED, GRAY = '#0F4D92', '#3775BA', '#B64342', '#767676'

plt.rcParams.update({
    'font.family': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
    'font.size': 8.5, 'axes.titlesize': 9.5, 'axes.labelsize': 8.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.3,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 1, 'lines.linewidth': 1.5,
    'legend.frameon': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
})


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, name):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(FIGURES / f'{name}.{ext}', dpi=300, bbox_inches='tight',
                    pad_inches=.07, facecolor='white')
    plt.close(fig)


def panel(ax, letter, title):
    ax.set_title(title, loc='left', pad=10, fontweight='medium')
    ax.text(-.20, 1.065, letter, transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='bottom')
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#ececec', lw=.6)


fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
fig.subplots_adjust(left=.16, right=.98, top=.94, bottom=.10, wspace=.68, hspace=.72)

ax = axes[0, 0]
panel(ax, 'a', 'Information beyond baselines')
controls = [('domain_constant', 'Domain rate'), ('length', 'Length / counts'), ('tfidf', 'TF-IDF')]
for i, (name, label) in enumerate(controls):
    v = EV['suites']['test']['comparisons'][f'cached_final_vs_{name}']['nll']
    ax.hlines(i, *v['ci95'], color=BLUE, lw=1.7)
    ax.plot(v['change'], i, 'o', color=BLUE, ms=4)
ax.axvline(0, color=GRAY, ls='--', lw=1)
ax.set(yticks=range(3), yticklabels=[name for _, name in controls],
       xlabel=r'$\Delta$ NLL: prefill head $-$ baseline',
       xlim=(-.112, .006), xticks=[-.10, -.05, 0], ylim=(2.6, -.6))
ax.text(.03, .04, '600 covered-subject questions\nPaired 95% intervals',
        transform=ax.transAxes, fontsize=7.2, color='#4d4d4d')

ax = axes[0, 1]
panel(ax, 'b', 'Subject score bias')
group = [('test', 'chemistry'), ('test', 'engineering'), ('test', 'math'),
         ('shift', 'biology'), ('shift', 'physics')]
biases, labels = [], []
for i, (suite, cat) in enumerate(group):
    v = EV['suites'][suite]['methods']['cached_final']['categories'][cat]
    bias = v['bias_pp']
    biases.append(bias)
    labels.append(f'{cat.capitalize()} ({v["questions"]})')
    color = BLUE if suite == 'test' else RED
    ax.hlines(i, 0, bias, color=color, alpha=.4, lw=1)
    ax.plot(bias, i, 'o' if suite == 'test' else '^', color=color, ms=4.5)
ax.axvline(0, color=GRAY, ls='--', lw=1)
ax.axhline(2.5, color='#d9d9d9', lw=.8)
ax.set(yticks=range(5), yticklabels=labels, ylim=(4.6, -.6),
       xlim=(-15.5, 6), xticks=[-15, -10, -5, 0, 5],
       xlabel='Predicted $-$ official score (pp)')
ax.plot([], [], 'o', color=BLUE, label='Covered subjects')
ax.plot([], [], '^', color=RED, label='Held-out subjects')
ax.legend(loc='upper left', fontsize=6.8, handletextpad=.4, borderaxespad=.1)

ax = axes[1, 0]
panel(ax, 'c', 'Layer choice: dev versus test')
for i, layer in enumerate([14, 21, 28]):
    dev_delta = FIT['selected'][f'layer_{layer}']['dev_nll'] - FIT['cached_final_dev_nll']
    v = EV['suites']['test']['comparisons'][f'layer_{layer}']['nll']
    ax.plot(dev_delta, i - .12, 'D', color=GRAY, ms=3.6, label='Dev point estimate' if i == 0 else None)
    ax.hlines(i + .12, *v['ci95'], color=BLUE, lw=1.5)
    ax.plot(v['change'], i + .12, 'o', color=BLUE, ms=3.8, label='Test + paired 95% interval' if i == 0 else None)
ax.axvline(0, color=GRAY, ls='--', lw=1)
ax.set(yticks=range(3), yticklabels=['14 (dev choice)', '21', '28 (control)'],
       ylim=(2.8, -.65), xlim=(-.023, .023), xticks=[-.02, 0, .02],
       xlabel=r'$\Delta$ NLL versus cached final layer')
ax.legend(loc='lower left', fontsize=6.4, handletextpad=.3, labelspacing=.4)

ax = axes[1, 1]
panel(ax, 'd', 'Training size: two outcomes')
curve = DATA['learning_curve']['solvers']['qwen17']['sizes']
sizes = [600, 1200, 2100]
xx = [curve[str(n)]['pooled_linear']['nll'] for n in sizes]
yy = [curve[str(n)]['pooled_linear']['score_mae_pp'] for n in sizes]
for i in range(2):
    ax.annotate('', xy=(xx[i+1], yy[i+1]), xytext=(xx[i], yy[i]),
                arrowprops={'arrowstyle': '-|>', 'color': BLUE_LIGHT, 'lw': 1.4,
                            'shrinkA': 5, 'shrinkB': 5, 'mutation_scale': 9})
ax.scatter(xx, yy, s=25, color=BLUE, zorder=3)
for x, y, n, offset in zip(xx, yy, sizes, [(-35, -15), (6, 2), (5, 6)]):
    ax.annotate(f'n={n:,}', (x, y), xytext=offset, textcoords='offset points', fontsize=7.6)
ax.set(xlabel='Question-outcome NLL', ylabel='Subject-score MAE (pp)',
       xlim=(.615, .6385), ylim=(1.25, 2.52), xticks=[.62, .63], yticks=[1.5, 2, 2.5])
ax.text(.97, .04, 'Lower on both axes is better', ha='right',
        transform=ax.transAxes, color='#4d4d4d', fontsize=6.8)
save(fig, 'research_evidence')


# Native vector diagram: actual prediction path and offline-only supervision.
fig, ax = plt.subplots(figsize=(7.2, 3.05))
fig.subplots_adjust(left=.01, right=.99, bottom=.04, top=.94)
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis('off')


def box(x, y, width, height, text, fill='#f3f3f3', edge='#b9b9b9', size=8):
    patch = FancyBboxPatch((x-width/2, y-height/2), width, height,
                          boxstyle='round,pad=0.005,rounding_size=0.012',
                          facecolor=fill, edgecolor=edge, lw=1)
    ax.add_patch(patch)
    ax.text(x, y, text, ha='center', va='center', fontsize=size, linespacing=1.35)
    return patch


def arrow(start, end, color=GRAY, dashed=False, connection='arc3,rad=0'):
    patch = FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=7,
                            lw=1.1, color=color, linestyle='--' if dashed else '-',
                            connectionstyle=connection)
    ax.add_patch(patch)


ax.text(.02, .96, 'Prediction: only the prompt and its prefill representation',
        fontsize=9, color=BLUE, fontweight='medium')
nodes = [(.065, .76, .10, .18, 'Question\n$x_i$', '#f3f3f3'),
         (.245, .76, .17, .18, 'Frozen solver\nprefill', '#f3f3f3'),
         (.425, .76, .13, .18, 'Last prompt\nvector $h_i$', '#eaf1f8'),
         (.615, .76, .18, .18, 'Scaler + readout\n' + r'$q_\theta(h_i)$', '#dce9f6'),
         (.795, .76, .10, .18, 'Success\nprobability', '#eaf1f8'),
         (.945, .76, .09, .18, 'Mean\nscore', '#eaf1f8')]
for x, y, width, height, text, color in nodes:
    box(x, y, width, height, text, fill=color, edge=BLUE if x >= .4 else '#b9b9b9', size=7.7)
for a, b in zip(nodes[:-1], nodes[1:]):
    arrow((a[0]+a[2]/2+.01, .76), (b[0]-b[2]/2-.01, .76), color=BLUE)

background = FancyBboxPatch((.14, .09), .75, .39,
                            boxstyle='round,pad=.012,rounding_size=.015',
                            fc='#fff9f8', ec='#d7a4a0', lw=.9, linestyle='--')
ax.add_patch(background)
ax.text(.16, .425, 'Offline supervision: historical questions only',
        fontsize=8, color=RED, va='center')
box(.245, .255, .17, .15, 'Full answer\ngeneration', '#fff2ef', '#d7a4a0', 7.7)
box(.435, .255, .15, .15, 'Official grading\n(with reference)', '#fff2ef', '#d7a4a0', 7.7)
box(.60, .255, .10, .15, 'Outcome\n$y_i$', '#fff2ef', '#d7a4a0', 7.7)
box(.785, .255, .16, .15, 'Binary loss\n+ L2 penalty', '#fff2ef', '#d7a4a0', 7.7)
for start, end in [((.34, .255), (.35, .255)), ((.52, .255), (.54, .255)), ((.66, .255), (.695, .255))]:
    arrow(start, end, color=RED)
arrow((.065, .655), (.15, .255), color=RED, dashed=True, connection='angle,angleA=-90,angleB=180,rad=5')
arrow((.795, .655), (.795, .343), color=RED, dashed=True)
arrow((.71, .34), (.615, .655), color=RED, dashed=True,
      connection='arc3,rad=-.25')
ax.text(.60, .535, r'Update $\theta$ only', fontsize=7.5, color=RED, ha='center',
        bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1})
ax.text(.02, -.015, 'Solver weights stay frozen. The predictor and scaler are frozen at evaluation. '
        'Target answers are not inputs to the predictor.', fontsize=7.1, color='#4d4d4d')
save(fig, 'method_information_flow')

checks = {}
for suite, expected in [('test', 600), ('shift', 512)]:
    m = EV['suites'][suite]['methods']['cached_final']
    checks[f'{suite}/count'] = m['questions'] == expected
    for cat, v in m['categories'].items():
        checks[f'{suite}/{cat}/bias_units'] = abs(v['bias_pp'] - 100*(v['predicted']-v['observed'])) < 1e-10
for name, _ in controls:
    comp = EV['suites']['test']['comparisons'][f'cached_final_vs_{name}']['nll']
    methods = EV['suites']['test']['methods']
    checks[f'{name}/contrast_direction'] = abs(comp['change'] - methods['cached_final']['nll'] + methods[name]['nll']) < 1e-12
checks['learning_curve_same_full_budget'] = abs(xx[-1] - EV['suites']['test']['methods']['cached_final']['nll']) < 1e-12
checks['declared_dev_choice'] = FIT['selected_layer'] == 14
checks['both_endpoints_preserved'] = xx[-1] < xx[0] and yy[-1] > yy[0]
for name in ['research_evidence', 'method_information_flow']:
    checks[name + '/vector_and_raster'] = all((FIGURES/f'{name}.{ext}').stat().st_size > 1000
                                              for ext in ['png', 'pdf', 'svg'])
assert all(checks.values()), [name for name, value in checks.items() if not value]
manifest = {'date': '2026-11-13', 'scope': 'Presentation of existing aggregates; no new experiment, refit or official score change.',
            'inputs_sha256': {str(p.relative_to(PROJECT)): sha(p) for p in INPUTS.values()},
            'figure_size_inches': {'research_evidence': [7.2, 5.6], 'method_information_flow': [7.2, 3.05]},
            'formats': ['png (300 dpi)', 'pdf', 'svg (editable text)'],
            'checks': {k: bool(v) for k,v in checks.items()}, 'all_passed': True}
(ROOT/'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps({'figures': 2, 'checks': len(checks), 'all_passed': True}))
