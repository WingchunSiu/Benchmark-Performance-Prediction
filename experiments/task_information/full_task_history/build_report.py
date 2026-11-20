"""Aggregate-only tables and scientific figures; never selects or refits a model."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)


def read(name):
    return json.loads((HERE / name).read_text())


C = read('protocol.json')['execution_round']
E = read('evaluate.json')
V = read('verify_execution.json')
X = read('extract_text.json')
assert V['all_passed']
METHODS = C['methods']
SUITES = ['mmlu_covered', 'mmlu_subject_shift', 'mmlu_eight_subjects',
          'ifeval_queries', 'ifbench_queries', 'legacy_four_groups']
LABELS = {'rate': 'Training rate', 'solver_linear': 'Solver linear', 'full_task_tfidf': 'Full-task TF-IDF',
          'generic_text_linear': 'Generic text linear', 'outcome_text_linear': 'Outcome-trained text linear',
          'task_mlp': 'Task reader', 'task_history': 'Task + history', 'task_history_solver': 'Task + history + solver'}
SLABELS = ['MMLU-Pro\ncovered', 'MMLU-Pro\nsubject shift', 'MMLU-Pro\neight subjects',
           'IFEval', 'IFBench', 'Legacy math /\nknowledge']
COLORS = {'rate': '#767676', 'solver_linear': '#B64342', 'full_task_tfidf': '#42949E',
          'generic_text_linear': '#B58335', 'outcome_text_linear': '#3775BA',
          'task_mlp': '#9A4D8E', 'task_history': '#0F4D92', 'task_history_solver': '#4B8E4B'}
plt.rcParams.update({'font.family': ['DejaVu Sans', 'Helvetica', 'Arial'], 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 1, 'legend.frameon': False,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none', 'savefig.dpi': 300})


def save(fig, name):
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / (name + '.' + extension), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def mean(case, suite, method, metric):
    return E['means'][case][suite][method][metric]


def repetitions(case, suite, method, metric):
    return np.array([v['suites'][suite][metric] for v in E['metrics'][case][method]])


# Every normal method and every retained suite, in the two main fixed-data conditions.
fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.4))
matrices = []
for case in ['mmlu_only', 'mixed128']:
    matrices.append(np.array([[mean(case, s, m, 'nll') - mean(case, s, 'solver_linear', 'nll')
                               for s in SUITES] for m in METHODS]))
limit = max(.01, max(float(np.abs(a).max()) for a in matrices))
for ax, a, title in zip(axes, matrices, ['a  MMLU-Pro outcomes only', 'b  Add 128 labels from each IF suite']):
    im = ax.imshow(a, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
    for i in range(len(METHODS)):
        for j in range(len(SUITES)):
            ax.text(j, i, f'{a[i, j]:+.3f}', ha='center', va='center', fontsize=8.5,
                    color='white' if abs(a[i, j]) > limit * .6 else '#222')
    ax.set(xticks=range(len(SUITES)), xticklabels=['Covered', 'Subject\nshift', 'Eight\nsubjects', 'IFEval', 'IFBench', 'Legacy'], yticks=range(len(METHODS)),
           yticklabels=[LABELS[m] for m in METHODS], title=title)
    ax.axvline(4.5, color='white', lw=2)
    fig.colorbar(im, ax=ax, fraction=.035, pad=.03, label='NLL minus matched solver linear (lower is better)')
fig.suptitle('Question-difficulty prediction across all retained task suites', fontsize=14)
fig.text(.5, .015, 'First three columns: MMLU-Pro subsets. Legacy: historical custom protocol. Mean over three fixed fits.', ha='center', fontsize=9)
fig.tight_layout(rect=(0, .04, 1, .96), w_pad=2)
save(fig, 'full_comparison')


# Show all groups, rather than a favorable benchmark-level average.
fig, axes = plt.subplots(2, 4, figsize=(15.4, 8.0), sharex=True, sharey=True)
family_colors = {'mmlu_covered': '#0F4D92', 'mmlu_subject_shift': '#9A4D8E', 'mmlu_eight_subjects': '#42949E',
                 'ifeval_queries': '#B64342', 'ifbench_queries': '#B58335', 'legacy_four_groups': '#767676'}
markers = {'mmlu_covered': 'o', 'mmlu_subject_shift': '^', 'mmlu_eight_subjects': 's',
           'ifeval_queries': 'P', 'ifbench_queries': 'X', 'legacy_four_groups': 'D'}
for ax, method in zip(axes.ravel(), METHODS):
    ax.plot([0, 100], [0, 100], ls='--', color='#999', lw=1)
    for suite, label in zip(SUITES, SLABELS):
        reps = E['metrics']['mixed128'][method]
        groups = reps[0]['suites'][suite]['groups']
        x = [100 * groups[g]['actual'] for g in groups]
        y = [100 * np.mean([v['suites'][suite]['groups'][g]['predicted'] for v in reps]) for g in groups]
        ax.scatter(x, y, s=35, color=family_colors[suite], marker=markers[suite], label=label.replace('\n', ' '), alpha=.85)
    ax.set(title=LABELS[method], xlim=(-3, 103), ylim=(-3, 103), xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100])
    ax.grid(alpha=.12)
for ax in axes[-1]:
    ax.set_xlabel('Actual group success (%)')
for ax in axes[:, 0]:
    ax.set_ylabel('Predicted group success (%)')
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=9)
fig.suptitle('Score forecasts after adding both IF support sets', fontsize=14)
fig.tight_layout(rect=(0, .09, 1, .96), pad=1.5)
save(fig, 'group_score_forecasts')


# The same registered methods, budgets and seeds in both transfer directions.
fig, axes = plt.subplots(2, 3, figsize=(14.2, 8.2))
visible = ['rate', 'solver_linear', 'full_task_tfidf', 'task_mlp', 'task_history', 'task_history_solver']
for row, target in enumerate(['ifeval', 'ifbench']):
    suite = target + '_queries'
    budgets = [0, 8, 32, 128]
    cases = [f'leave_{target}_n{n}' for n in budgets]
    for col, (metric, ylabel) in enumerate([('nll', 'NLL (lower is better)'), ('auroc', 'Within-suite AUROC'),
                                           ('score_error_pp', 'Score error (percentage points)')]):
        ax = axes[row, col]
        for method in visible:
            values = np.array([repetitions(case, suite, method, metric) for case in cases])
            ax.plot(budgets, values.mean(1), 'o-', color=COLORS[method], label=LABELS[method], lw=1.6, ms=4)
            ax.fill_between(budgets, values.min(1), values.max(1), color=COLORS[method], alpha=.10)
        if metric == 'auroc':
            ax.axhline(.5, color='#999', ls=':', lw=1)
        ax.set_xscale('symlog', linthresh=8)
        ax.set(xticks=budgets, xticklabels=budgets, xlabel='Target-family labels',
               ylabel=ylabel, title=target.upper())
        ax.grid(alpha=.12)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=9)
fig.suptitle('Adapting to a new task source, with the original task suites retained', fontsize=14)
fig.text(.5, .065, 'Every fit also receives the same MMLU-Pro outcomes + 128 labels from the other IF suite. Bands: min–max over three fits, not confidence intervals.', ha='center', fontsize=8.5)
fig.tight_layout(rect=(0, .10, 1, .96), pad=1.5)
save(fig, 'adaptation_curves')


lines = ['# Task difficulty before full inference: complete-task and history comparison', '',
 '**Core question: given a task and a target model, estimate how difficult that task is for the model without completing its full inference.**', '',
 'This completed exploratory round reuses Qwen3-1.7B outcomes. It compares full-task representations and task-matched outcome memory with the established solver-state head across the retained mathematics, knowledge and instruction-following tasks. No new solver answer generation or per-query LLM API call.', '',
 '## Fixed design', '',
 '- Common eligible MMLU-Pro pool: 2,015 train and 168 source-dev questions. Prospective fit conflicts with retained legacy queries were excluded before fitting; all query tasks and original scores remain intact.',
 '- Fixed queries: 600 covered MMLU-Pro, 512 subject-shift MMLU-Pro, 660 eight-subject MMLU-Pro, 413 IFEval, 172 IFBench, and 800 historical custom-protocol math/knowledge questions. These suites were previously inspected; this is regression/development evidence.',
 '- The generic text encoder reads every complete serialized solver prompt. A rank-8 LoRA version learns from the same MMLU-Pro outcomes and selects its epoch on source dev only; it is then frozen for every support condition. Target IF labels never adapt this shared encoder.',
 '- Full-task TF-IDF retains single-character words and numbers. Small task readers receive source-trained text features, a 64-dimensional label-independent lexical projection, and temperature/output-limit/thinking features. The solver-fusion reader also receives its own prefill vector.',
 '- The history reader learns task-query/key representations and reads binary outcomes. Every training episode excludes its own canonical task from memory. Query tasks never enter training, development or history. A within-family history-label permutation at inference is reported as a separate reliance diagnostic.',
 '- Same permitted label pool and support identities for all methods. Each available training family has equal total loss weight; binary pass rates within families remain natural. Family IDs are used only for weighting, splitting and evaluation.',
 '- Source-only: MMLU-Pro labels. Mixed: add 128 IFEval + 128 IFBench labels. Adaptation: MMLU-Pro + 128 other-IF labels + 0/8/32/128 target labels. Three nested support orders/optimizer seeds; at 128 labels the three conditions share identities and the leave-target settings alias mixed128.',
 '- Selection uses only the same source dev. Every target support label counts; no target-dev/calibration labels are used. Reported means average three separate fits, not predictions from a larger union of support sets.', '',
 '## Full comparison', '',
 'Each cell is **NLL / within-group AUROC / group-score MAE in percentage points**. Lower NLL/MAE and higher AUROC are better. Subject/group weights are equal within a suite; different official and historical protocols remain separate.', '']
for case, title in [('mmlu_only', 'MMLU-Pro outcomes only'), ('mixed128', 'Add both 128-label IF support pools')]:
    lines += ['### ' + title, '', '| Method | ' + ' | '.join(s.replace('\n', ' ') for s in SLABELS) + ' |',
              '|---|' + '---:|' * len(SUITES)]
    for method in METHODS:
        values = [E['means'][case][s][method] for s in SUITES]
        lines.append('| ' + LABELS[method] + ' | ' + ' | '.join(f"{v['nll']:.3f} / {v['auroc']:.3f} / {v['score_mae_pp']:.1f}" for v in values) + ' |')
    lines += ['']
lines += ['## History reliance diagnostic', '',
 'Same trained weights; permute memory outcomes within each source family while preserving its pass rate. Cells are **normal NLL → permuted-history NLL**. This changes predictor evidence only; official solver tasks and outcomes stay fixed.', '',
 '| Condition / reader | ' + ' | '.join(s.replace('\n', ' ') for s in SLABELS) + ' |', '|---|' + '---:|' * len(SUITES)]
for case in ['mmlu_only', 'mixed128']:
    for method in ['task_history', 'task_history_solver']:
        lines.append('| ' + case + ' / ' + LABELS[method] + ' | ' + ' | '.join(
            f"{mean(case, s, method, 'nll'):.3f} → {mean(case, s, method + '_history_permuted', 'nll'):.3f}" for s in SUITES) + ' |')
lines += ['', '## Compute and verification', '',
 f"- Source task-encoder training: {X['summary']['fit_seconds']:.1f} seconds; selected epoch {X['summary']['selected_epoch']}/{C['outcome_encoder']['epochs']}; {X['summary']['trainable_parameters']:,} trainable parameters.",
 f"- Complete-prompt encoder component: {X['summary']['warm_ms_per_question']:.2f} ms/question on the fixed training-task timing set, A100, batch eight. Excludes loading/tokenization/network. Maximum input length: {X['summary']['max_prompt_tokens']:,} tokens; no truncation.",
 f"- {E['summary']['raw_prediction_vectors']} locked prediction vectors. All predictions precede query-label scoring in this round. {V['summary']['checks_passed']} verification checks pass; maximum metric replay difference {V['max_metric_replay_error']:.3g}.",
 '- Raw tasks, binary labels, responses, arrays, adapters, transforms and small-model weights remain on Modal volume `cs467-public-outcomes-20261023`, under `/runs/cs467-general-task-prediction-20261119-v1/execution`. Local outputs contain code, configuration, aggregate results and figures.',
 '- Original reported 8B results remain in their original studies. This round fits 1.7B-target predictors only.', '',
 '## Reproduction', '', '```sh',
 'bash experiments/task_information/full_task_history/run.sh', '```', '',
 'The registered training/scoring source is preserved for the frozen run. The wrapper uses a scalar-safe JSON verification exporter; model fits, predictions and metric formulas are unchanged.', '',
 '[Registered design](protocol.json) · [All methods, budgets and seed results](evaluate.json) · [Verification](verify_execution.json)', '',
 '## Interpretation', '',
 '- The source-only solver head remains strongest on the three MMLU-Pro comparisons: NLL 0.618 / 0.655 / 0.673. Adding full-task text and history gives 0.637 / 0.659 / 0.673 in the fusion reader; no overall replacement is selected.',
 '- Outcome training changes the text representation usefully in some shifts: generic text-linear subject-shift NLL falls from 1.509 to 0.805. It remains above solver-linear 0.655. Report both parts of this comparison.',
 '- Source-only fusion improves IFEval probability loss (0.679 to 0.622) and score error (11.66 to 5.94 pp), with AUROC 0.501. This gain concerns probability scale; per-question discrimination remains weak in that suite.',
 '- With both IF support pools, TF-IDF reaches IFBench NLL 0.416, versus solver-linear 0.540 and fusion 0.485. On the other retained suites, the same mixed training recipe has visible regressions. More source coverage does not give a uniform improvement here.',
 '- Explicit history has mixed effects relative to its task-reader control. Preserve the complete normal/permuted-memory table and adaptation curves; do not promote one favorable result as a general history-reader win.', '',
 '![All retained suites](figures/full_comparison.png)', '',
 '![Predicted and actual group scores](figures/group_score_forecasts.png)', '',
 '![Adaptation curves](figures/adaptation_curves.png)', '']
(HERE / 'RESULTS.md').write_text('\n'.join(lines))
print(json.dumps({'figures': 3, 'formats': ['png', 'pdf', 'svg'], 'normal_methods': len(METHODS),
                  'query_suites': len(SUITES), 'verification_passed': True}))
