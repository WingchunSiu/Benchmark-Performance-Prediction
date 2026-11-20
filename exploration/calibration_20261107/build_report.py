"""Build tables and scientific figures from aggregate exports only."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE / 'figures'
GROUPS = {'gsm8k': 'GSM8K', 'math_level5': 'MATH level 5',
          'mmlu_math': 'MMLU math', 'mmlu_science': 'MMLU science'}
SOLVERS = {'qwen17': 'Qwen3-1.7B', 'qwen8': 'Qwen3-8B'}
METHODS = {'final_logistic': 'Representation head', 'final_logistic_calibrated': 'Representation + calibration',
           'length': 'Length/counts', 'length_calibrated': 'Length/counts + calibration',
           'tfidf': 'TF-IDF', 'tfidf_calibrated': 'TF-IDF + calibration',
           'training_constant': 'Training-rate constant', 'dev_rate_constant': 'Development-rate constant'}
COLORS = {'before': '#8C5A2B', 'after': '#216B8C', 'observed': '#39434C'}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for suffix in ['png', 'svg']:
        fig.savefig(FIG / f'{name}.{suffix}', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def pct(value):
    return f'{100 * value:.2f}%'


def ci(value, scale=1, decimals=4):
    return '[' + ', '.join(f'{scale * x:+.{decimals}f}' for x in value) + ']'


def plots(ev, fit):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    for ax, (group, label) in zip(axes.flat, GROUPS.items()):
        for name, shift, color, marker, interval_key in [
                ('final_logistic', -.09, COLORS['before'], 'o', 'forecast_error_ci95'),
                ('final_logistic_calibrated', .09, COLORS['after'], 'D', 'forecast_error_joint_ci95')]:
            rows = [ev['solvers'][s]['methods'][name]['groups'][group] for s in SOLVERS]
            y = np.array([r['forecast_error'] for r in rows]) * 100
            bounds = np.array([r[interval_key] for r in rows]) * 100
            ax.errorbar(np.arange(2) + shift, y,
                        yerr=np.maximum(0, np.vstack([y - bounds[:, 0], bounds[:, 1] - y])),
                        fmt=marker, color=color, capsize=4,
                        label='Original' if name == 'final_logistic' else 'Calibrated on math dev')
        ax.axhline(0, color='gray', linestyle='--', linewidth=1)
        ax.set_xticks([0, 1], ['1.7B', '8B']); ax.set_xlim(-.3, 1.3); ax.set_ylim(-11, 44)
        ax.set_title(label + ' | same 200 test questions'); ax.set_ylabel('Forecast minus observed (pp)')
        ax.grid(axis='y', alpha=.18)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Global calibration does not remove the 1.7B MMLU bias\n95% intervals: question sampling; calibrated intervals also include dev refits', fontsize=12)
    save(fig, 'forecast_errors')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
    short = ['Representation', 'Length/counts', 'TF-IDF']
    for ax, (solver, label) in zip(axes, SOLVERS.items()):
        methods = ev['solvers'][solver]['methods']; x = np.arange(3)
        before = [methods[m]['equal_group_nll'] for m in ['final_logistic', 'length', 'tfidf']]
        after = [methods[m + '_calibrated']['equal_group_nll'] for m in ['final_logistic', 'length', 'tfidf']]
        ax.bar(x - .18, before, .34, label='Original', color=COLORS['before'])
        ax.bar(x + .18, after, .34, label='Calibrated on math dev', color=COLORS['after'])
        for xx, yy in zip(np.r_[x - .18, x + .18], before + after):
            ax.text(xx, yy + .012, f'{yy:.3f}', ha='center', fontsize=8)
        ax.axhline(methods['training_constant']['equal_group_nll'], color='#555555', linestyle=':', linewidth=1.3, label='Training-rate constant')
        ax.axhline(methods['dev_rate_constant']['equal_group_nll'], color='#555555', linestyle='--', linewidth=1.3, label='Development-rate constant')
        ax.set_xticks(x, short); ax.set_ylim(0, .92 if solver == 'qwen17' else .54)
        ax.set_ylabel('Equal-group test NLL (lower is better)'); ax.set_title(label)
        ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    axes[0].legend(fontsize=8, loc='lower left')
    fig.suptitle('Give each head the same calibration labels\n260 mathematics dev questions; 800 fixed test questions; no new rollouts', fontsize=12)
    save(fig, 'method_comparison')

    fig, axes = plt.subplots(2, 2, figsize=(8.7, 8), sharex=True, sharey=True, layout='constrained')
    methods = ev['solvers']['qwen17']['methods']
    for ax, (group, label) in zip(axes.flat, GROUPS.items()):
        raw = methods['final_logistic']['groups'][group]['quartiles']
        after = methods['final_logistic_calibrated']['groups'][group]['quartiles']
        assert all(np.isclose(a['observed'], b['observed']) for a, b in zip(raw, after))
        y = np.array([r['observed'] for r in raw]) * 100
        bounds = np.array([r['observed_ci95'] for r in raw]) * 100
        ax.plot([0, 100], [0, 100], color='gray', linestyle='--', linewidth=1)
        for bins, color, marker, name in [(raw, COLORS['before'], 'o', 'Original'),
                                          (after, COLORS['after'], 'D', 'Calibrated on math dev')]:
            x = np.array([r['predicted'] for r in bins]) * 100
            ax.errorbar(x, y, yerr=np.maximum(0, np.vstack([y - bounds[:, 0], bounds[:, 1] - y])),
                        fmt=marker + '-', color=color, capsize=3, markersize=4, alpha=.85, label=name)
        for old, new, yy in zip(raw, after, y):
            ax.plot([old['predicted'] * 100, new['predicted'] * 100], [yy, yy], color='#888888', alpha=.5, linewidth=1)
        ax.set_xlim(0, 102); ax.set_ylim(0, 102); ax.set_aspect('equal', adjustable='box')
        ax.set_title(label); ax.grid(alpha=.15)
    for ax in axes[1]: ax.set_xlabel('Mean predicted success (%)')
    for ax in axes[:, 0]: ax.set_ylabel('Observed success (%)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=2, frameon=False)
    fig.suptitle('1.7B: same question quartiles, different probability scale\n50 questions and 100 answers per point; observed 95% question intervals', fontsize=12)
    save(fig, 'calibration_quartiles')


def main():
    ev = json.loads((HERE / 'evaluate.json').read_text()); fit = json.loads((HERE / 'fit.json').read_text())
    plots(ev, fit)
    lines = ['# Global calibration results', '',
             'A positive affine-logit transform is fitted on 260 existing mathematics development questions, with six outcomes each. The answering models, base heads, representations, questions and official labels remain fixed. Both model sizes and all three fitted heads get the same calibration opportunity.', '',
             'The original development set already selected base-head C, and these test results have previously been examined. This is an exploratory comparison on fixed data, not an untouched confirmation test. No MMLU labels enter calibration fitting.', '',
             '## Overall test results', '',
             '| Solver | Method | NLL | Brier | Unclipped NLL | Four-group score MAE |',
             '|---|---|---:|---:|---:|---:|']
    for solver, label in SOLVERS.items():
        for method, name in METHODS.items():
            r = ev['solvers'][solver]['methods'][method]
            lines.append(f"| {label} | {name} | {r['equal_group_nll']:.4f} | {r['equal_group_brier']:.4f} | {r['equal_group_unclipped_nll']:.4f} | {r['score_mae'] * 100:.2f} pp |")
    lines += ['', 'NLL and Brier use the preceding study\'s probability bounds [0.005,0.995]. Forecast means use raw probabilities without this metric clipping. All summaries weight the four groups equally. Unclipped NLL is computed stably from logits. Compare methods within each solver; raw NLL across solvers is not an equal-outcome-difficulty comparison.', '',
              '![Method comparison](figures/method_comparison.png)', '',
              '## Representation-head forecasts', '',
              '| Solver | Group | Original forecast | Calibrated forecast | Observed | Calibrated bias | Joint 95% bias sensitivity |',
              '|---|---|---:|---:|---:|---:|---|']
    for solver, label in SOLVERS.items():
        m = ev['solvers'][solver]['methods']
        for group, name in GROUPS.items():
            r = m['final_logistic']['groups'][group]; a = m['final_logistic_calibrated']['groups'][group]
            lines.append(f"| {label} | {name} | {pct(r['predicted'])} | {pct(a['predicted'])} | {pct(a['observed'])} | {a['forecast_error'] * 100:+.2f} pp | {ci(a['forecast_error_joint_ci95'],100,2)} pp |")
    lines += ['', 'Each group contains 200 questions and 400 answers. Joint intervals resample both calibration questions and test questions, preserving source/subject allocations and repeated outcomes. The original base head is fixed.', '',
              '![Forecast errors](figures/forecast_errors.png)', '',
              '## Development fitting', '',
              '| Solver | Head | Original dev mean | Calibrated dev mean | Dev observed | Original dev NLL | Calibrated dev NLL |',
              '|---|---|---:|---:|---:|---:|---:|']
    for solver, label in SOLVERS.items():
        for method, r in fit['solvers'][solver]['methods'].items():
            lines.append(f"| {label} | {METHODS[method]} | {pct(r['development_forecast_before'])} | {pct(r['development_forecast_after'])} | {pct(r['development_observed'])} | {r['development_fit_nll_before']:.4f} | {r['development_fit_nll_after']:.4f} |")
    lines += ['', 'These are fitting statistics. Lower development loss and matched development means are not held-out evidence. Equal question weights are fixed for calibration; the base-head C selection used a different, geometry-balanced development objective. There is no test-selected weighting alternative.', '',
              '## Paired frozen-calibrator comparisons', '',
              '| Solver | Candidate minus reference | NLL difference | 95% question interval | Score MAE difference, pp | 95% question interval, pp |',
              '|---|---|---:|---|---:|---|']
    for solver, label in SOLVERS.items():
        for name, r in ev['solvers'][solver]['paired_contrasts'].items():
            first, second = name.split('_minus_')
            lines.append(f"| {label} | {METHODS[first]} minus {METHODS[second]} | {r['equal_group_nll_difference']:+.4f} | {ci(r['equal_group_nll_difference_ci95'])} | {r['score_mae_difference'] * 100:+.2f} | {ci(r['score_mae_difference_ci95'],100,2)} |")
    lines += ['', 'Negative differences favor the candidate. These paired intervals use 2,000 test-question draws conditional on the fitted calibrators. They do not include calibration refitting. Separate joint-refit score/bias intervals are in the aggregate JSON and the forecast table above. All intervals are pointwise.', '',
              '## Ranking and calibration', '',
              'A strictly positive global slope preserves each head\'s ranking by construction; AUROC is unchanged in all four groups. The figure below uses the same question quartiles before and after correction. Both versions therefore share observed means and observed question intervals.', '',
              '![1.7B calibration quartiles](figures/calibration_quartiles.png)', '',
              '## Verification and scope', '',
              '- No GPU, model loading, new solver outcome, new feature extraction, or reference-label change.',
              '- All original method metrics replay exactly. Source artifacts and locked calibration predictions pass integrity checks.',
              '- All six point fits converge. All 3,000 bootstrap fits pass numerical acceptance; two return a non-success optimizer flag but satisfy the predeclared projected-gradient tolerance.',
              '- Test reuse and prior development selection limit confirmation claims. No new calibration form is selected from these results.',
              '- Raw arrays, fitted coefficients and bootstrap fits remain in `/runs/cs467-calibration-20261107-v1` on Modal.',
              '- See [FINDINGS.md](FINDINGS.md) for interpretation and [README.md](README.md) for the fixed design.', '']
    (HERE / 'RESULTS.md').write_text('\n'.join(lines))
    print('Wrote RESULTS.md and three PNG/SVG scientific figures.')


if __name__ == '__main__':
    main()
