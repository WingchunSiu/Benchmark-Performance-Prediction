"""Build aggregate report for the benchmark-specific nonlinear comparison."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / 'protocol.json').read_text())
F = json.loads((HERE / 'fit.json').read_text())
R = json.loads((HERE / 'results.json').read_text())
D = json.loads((HERE / 'diagnostics.json').read_text()) if (HERE / 'diagnostics.json').exists() else None
METHODS = [method['id'] for method in P['methods']]
SUITES = P['evaluation']['primary_suites']
MLP = next(entry for entry in R['candidate_macro'] if entry['method'] == 'mlp')
RDROP = next(entry for entry in R['candidate_macro'] if entry['method'] == 'rdrop_mlp')
LOGISTIC = next(entry for entry in R['candidate_macro'] if entry['method'] == 'logistic')


def diagnostic(method, suite):
    return next(cell for cell in D['cells'] if cell['method'] == method and cell['suite'] == suite)


def cell(method, suite):
    value = R['means'][method][suite]['specific']
    return f"{value['nll']:.3f} / {value['auroc']:.3f} / {value['score_mae_pp']:.2f}"


lines = [
    '# Benchmark-specific nonlinear success prediction',
    '',
    '**Question:** does R-Drop improve a matched midterm-style MLP within each benchmark, and can LightGBM provide a useful nonlinear tabular alternative? Ordinary MLP and logistic regression are matched controls, not new research claims.',
    '',
    '## Historical-overlap audit and scope',
    '',
    '- V1 reached data registration only; no fitting, predictions or query scoring. Its global and legacy components were removed before V2 because global/mixed histories, IF target-only/cross/adaptation, ordinary MLPs, bilinear, MoE and token readers were already covered.',
    '- V2 locked all 36 predictions before a post-lock scoring-container initialization error. V3 repeated the identical scientific protocol after that one scoring fix; no model, split, label, hyperparameter or metric condition changed.',
    '- R-Drop appeared only in an old design note and had never been implemented or launched. LightGBM has not been run in this project; related XGBoost results in the literature use external embeddings rather than solver states.',
    '- MMLU uses 2,015 train and 168 development outcomes. IFEval and IFBench each use 96/32, with three registered support orders. No target-model forward pass, answer generation or query-driven fitting.',
    '- Methods: L2 logistic regression; LightGBM on train-fitted 64-component PCA features; 256-unit ReLU MLP; the same MLP with two dropout forwards and symmetric Bernoulli-KL consistency (R-Drop).',
    '- Hyperparameters are selected only on seed-467 development outcomes per method and scope. Three final fits use the registered support orders/seeds. Query predictions are locked before outcomes are read.',
    '- All query suites were previously inspected. This is regression/development evidence, not fresh confirmation.',
    '',
    '## Development selection',
    '',
    '| Scope | Method | Selected configuration | Development NLL |',
    '|---|---|---|---:|',
]
for scope in P['fit_scopes']:
    for method in METHODS:
        selected = F['selections'][scope['id']][method]
        lines.append(f"| {scope['id']} | {method} | `{json.dumps(selected['selected'], sort_keys=True)}` | {selected['dev_nll']:.4f} |")
lines += [
    '',
    '## Macro official-suite results',
    '',
    'Each entry first averages group-macro NLL or score MAE over the five official suites per seed, then averages the three seeds. Lower is better.',
    '',
    '| Method | Macro NLL | Macro score MAE (pp) |',
    '|---|---:|---:|',
]
for entry in R['candidate_macro']:
    lines.append(f"| {entry['method']} | {entry['macro_official_nll']:.4f} | {entry['macro_official_score_mae_pp']:.2f} |")
lines += [
    '',
    '## Main findings',
    '',
    f"- **Logistic remains strongest overall:** {LOGISTIC['macro_official_nll']:.4f} macro NLL and {LOGISTIC['macro_official_score_mae_pp']:.2f} pp score MAE. LightGBM is the best nonlinear method by these registered aggregate metrics, but still trails logistic.",
    f"- **R-Drop does not improve the matched MLP overall:** macro NLL changes from {MLP['macro_official_nll']:.4f} to {RDROP['macro_official_nll']:.4f} ({RDROP['macro_official_nll'] - MLP['macro_official_nll']:+.4f}), and score MAE rises from {MLP['macro_official_score_mae_pp']:.2f} to {RDROP['macro_official_score_mae_pp']:.2f} pp. Seed- and suite-specific wins and losses are mixed.",
    '',
    '## MMLU-focused secondary aggregation',
    '',
    'Added after the user selected MMLU-like suites as the final-report priority. This is a post-hoc reporting slice, not the registered five-suite candidate-selection rule.',
    '',
    '| Method | MMLU macro NLL | MMLU macro score MAE (pp) | MMLU macro AUROC |',
    '|---|---:|---:|---:|',
]
for method in METHODS:
    values = [R['means'][method][suite]['specific'] for suite in SUITES[:3]]
    nll = sum(value['nll'] for value in values) / len(values)
    mae = sum(value['score_mae_pp'] for value in values) / len(values)
    auroc = sum(value['auroc'] for value in values) / len(values)
    lines.append(f'| {method} | {nll:.4f} | {mae:.2f} | {auroc:.3f} |')
lines += [
    '',
    'Under this MMLU-focused reporting slice, ordinary MLP is the best nonlinear method by NLL and essentially ties logistic on score MAE. R-Drop remains an unsuccessful consistency refinement on aggregate.',
    '',
    '## Per-suite results',
    '',
    'Cells are **NLL / group-macro AUROC / group score MAE (pp)**, averaged over three seeds. Lower NLL and MAE are better; higher AUROC is better.',
    '',
    '| Method | Suite | Benchmark-specific result |',
    '|---|---|---:|',
]
for method in METHODS:
    for suite in SUITES:
        lines.append(f'| {method} | {suite} | {cell(method, suite)} |')
if D is not None:
    lines += ['', '## Prediction diagnostics', '',
              '| Method | Suite | Prediction std by seed | Exact unique predictions by seed |',
              '|---|---|---|---|']
    for method in ['lightgbm', 'mlp', 'rdrop_mlp']:
        for suite in ['ifeval_queries', 'ifbench_queries']:
            cell = diagnostic(method, suite)
            stds = ', '.join(f"{seed['prediction_std']:.4f}" for seed in cell['seeds'])
            unique = ', '.join(str(seed['exact_unique']) for seed in cell['seeds'])
            lines.append(f'| {method} | {suite} | {stds} | {unique} |')
    lines += ['', 'LightGBM collapses to a constant on both instruction suites for every seed. Its instruction-suite NLL and score estimates therefore come from an average-rate forecast, not per-question discrimination. It does not collapse on the three MMLU suites.', '']
lines += [
    '',
    '## R-Drop refinement',
    '',
]
selected = R['selected_nonlinear_for_development']
lines += [
    f"R-Drop changes macro NLL from **{MLP['macro_official_nll']:.4f}** to **{RDROP['macro_official_nll']:.4f}** "
    f"(difference {RDROP['macro_official_nll'] - MLP['macro_official_nll']:+.4f}). Per-suite and per-seed bootstrap intervals are retained in `results.json`.",
    '',
    '## Development candidate and interpretation',
    '',
    f"The nonlinear candidate with the lowest macro official-suite NLL is **{selected['method']}** "
    f"(NLL {selected['macro_official_nll']:.4f}, score MAE {selected['macro_official_score_mae_pp']:.2f} pp). "
    f"The logistic reference is {LOGISTIC['macro_official_nll']:.4f}. This selection uses previously inspected regression suites and is not prospective confirmation. The NLL-based LightGBM candidate must be presented with its constant-instruction-prediction limitation, not as a validated universal per-question ranker.",
    '',
    '- R-Drop changes training consistency, not the available information. LightGBM tests nonlinear interactions in compressed features. Neither can create missing model-specific signal.',
    '- Every seed, group metric, refinement interval and development trial is preserved in the aggregate artifacts. The nonlinear candidate need not beat logistic regression.',
    '',
    '## Reproduction',
    '',
    '```sh',
    'bash experiments/task_information/benchmark_specific/run.sh',
    '```',
    '',
    '[Protocol](protocol.json) · [Development fits](fit.json) · [Aggregate results](results.json) · [Prediction diagnostics](diagnostics.json) · [Verification](verification.json)',
    '',
]
(HERE / 'RESULTS.md').write_text('\n'.join(lines))
print(f"Wrote {HERE / 'RESULTS.md'}")
