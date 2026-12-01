"""Exploratory diagnostic figure from aggregates only; no raw data required."""
import json
import os
import tempfile
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'presolve-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
D = json.loads((ROOT / 'prediction_diagnostics.json').read_text())['cases']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'figure.facecolor': 'white'})
fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), layout='constrained')
keys = ['mmlu_covered', 'mmlu_subject_shift', 'mmlu_eight_subjects']
names = ['Covered subjects', 'Subject shift', 'Eight-subject test']
colors = ['#2379A8', '#D28A2E', '#6877B8']
M = [D['current/mmlu_only/' + k]['macro'] for k in keys]

ax = axes[0, 0]
for m, name, color in zip(M, names, colors):
    vals = [100 * q['observed'] for q in m['quartiles']]
    ax.plot(range(1, 5), vals, 'o-', label=name, color=color, lw=2)
    ax.annotate(f'{vals[0]:.0f}%', (1, vals[0]), xytext=(-8, -16), textcoords='offset points', color=color)
    ax.annotate(f'{vals[-1]:.0f}%', (4, vals[-1]), xytext=(8, -2), textcoords='offset points', color=color)
ax.set(title='A  Ranking contains useful but incomplete signal', xlabel='Prediction quartile within each subject', ylabel='Observed success (%)',
       xticks=[1, 2, 3, 4], xticklabels=['Lowest', 'Q2', 'Q3', 'Highest'], xlim=(.7, 4.6), ylim=(15, 85))
ax.legend(frameon=False, loc='upper left', fontsize=9)
ax.grid(axis='y', alpha=.15)

ax = axes[0, 1]
left = np.zeros(3)
cs = ['#ABC8D9', '#448AAF', '#C79551', '#D05E55', '#8A3C45']
labels = ['50–60%', '60–80%', '80–90%', '90–95%', '95–100%']
for i in range(5):
    vals = np.array([m['confidence_bands'][i]['loss_share'] * 100 for m in M])
    ax.barh(range(3), vals, left=left, color=cs[i], label=labels[i], height=.54)
    if i < 2:
        for j, v in enumerate(vals):
            ax.text(left[j] + v / 2, j, f'{v:.0f}%', ha='center', va='center', color='#172A3A' if i == 0 else 'white', fontweight='bold')
    left += vals
ax.set(title='B  Almost all loss comes from moderate confidence', xlabel='Share of total NLL (%)', yticks=range(3), yticklabels=names, xlim=(0, 100))
ax.invert_yaxis()
ax.legend(frameon=False, fontsize=8, ncol=3, loc='upper left', bbox_to_anchor=(0, -.16), title='Confidence = max(p, 1 − p)', title_fontsize=9)

ax = axes[1, 0]
x = np.arange(3)
for dx, vals, label, color in [(-.18, [m['nll'] for m in M], 'Frozen predictions', '#2379A8'),
                             (.18, [m['crossfit_calibration_nll'] for m in M], 'Cross-fit recalibration diagnostic', '#A3B7BF')]:
    bars = ax.bar(x + dx, vals, width=.34, color=color, label=label)
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
ax.set(title='C  Probability rescaling leaves most loss in place', ylabel='NLL (lower is better)', xticks=x, xticklabels=['Covered', 'Shift', 'Eight subjects'], ylim=(0, .82))
ax.legend(frameon=False, loc='upper left', fontsize=8)
ax.grid(axis='y', alpha=.12)

ax = axes[1, 1]
N = [D[k]['macro'] for k in ['midterm/all_data_final', 'matched_scale/qwen17/test', 'matched_scale/qwen8/test']]
for dx, vals, label, color in [(-.18, [m['evaluation_group_entropy'] for m in N], 'Hindsight group-rate constant', '#B5BCC2'),
                             (.18, [m['nll'] for m in N], 'Frozen predictor', '#2379A8')]:
    bars = ax.bar(x + dx, vals, width=.34, color=color, label=label)
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
ax.set(title='D  Midterm has a much lower prevalence baseline', ylabel='NLL (lower is better)', xticks=x,
       xticklabels=['Midterm 8B\n9 historical groups', 'Official 1.7B\n3 covered subjects', 'Official 8B\nSame 3 subjects'], ylim=(0, .84))
ax.legend(frameon=False, loc='upper left', fontsize=8)
ax.grid(axis='y', alpha=.12)
fig.suptitle('Frozen prediction diagnosis: separation, confidence, and the midterm comparison', fontsize=15, fontweight='bold')
fig.supxlabel('Equal weight per subject/group. Recalibration and group-rate constants use evaluation labels for diagnosis only.\nHistorical and official tasks/policies differ; no new answers or predictor training.', fontsize=9, color='#4B5563')
out = ROOT / 'figures'; out.mkdir(exist_ok=True)
fig.savefig(out / 'prediction_diagnostics.png', dpi=180)
fig.savefig(out / 'prediction_diagnostics.svg')
plt.close(fig)
