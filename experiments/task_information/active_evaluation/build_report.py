"""Build the aggregate active-evaluation report from exported results."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'results.json').read_text())
P = json.loads((HERE / 'protocol.json').read_text())
SUITES = list(P['suites']['primary'])
METHODS = [method['id'] for method in P['estimators']]


def predictor_entry(predictor, budget):
    return next(entry for entry in R['predictor_summary']
                if entry['predictor'] == predictor and entry['budget'] == budget)


def cell_entries(predictor, budget, suite):
    return [cell for cell in R['cells'] if cell['predictor'] == predictor
            and cell['budget'] == budget and cell['suite'] == suite]


def mean_rmse(predictor, budget, suite, method):
    entries = cell_entries(predictor, budget, suite)
    return sum(cell['methods'][method]['rmse_pp'] for cell in entries) / len(entries)


lines = [
    '# Active benchmark evaluation with a fixed predictor',
    '',
    '**Question:** at a fixed number of observed target-model outcomes, can prediction-assisted sampling estimate a complete finite benchmark score more accurately than ordinary random sampling? The new comparison is two-stage adaptive allocation; residual correction itself was already tested in the [October pilot](../../history/evaluation_efficiency/REPORT.md).',
    '',
    '## Fixed design',
    '',
    '- Reused locked Qwen3-1.7B predictions and saved official outcomes. No predictor fitting, new answer generation or GPU work. All suites are previously inspected regression evidence.',
    '- Five official suites contain 172–660 questions; the 800-question legacy custom-protocol suite is secondary. Budgets are 16/32/64/128 observed outcomes, with 32/64 primary and 5,000 shared sampling repetitions per cell.',
    '- Three predictor settings: source-only solver linear, mixed-support solver linear and mixed-support full-task TF-IDF. Mixed settings report three existing fits separately before averaging summaries.',
    '- Five estimators: random raw, random corrected, prediction-stratified raw, stratified corrected and two-stage adaptive corrected. The adaptive estimator uses half the budget for pilot allocation and half for residual-variance Neyman allocation, with fixed 0.5/0.5 stage weights.',
    '- Primary contrast: adaptive versus fixed stratified corrected RMSE. Replay Monte Carlo intervals quantify simulation error only. This pilot does not validate confidence intervals or net token/GPU savings.',
    '',
    '## Macro official-suite RMSE',
    '',
    'Values are percentage points; lower is better. Each official suite has equal weight in the macro mean.',
    '',
    '| Predictor | Labels | Random raw | Random corrected | Stratified raw | Stratified corrected | Adaptive corrected |',
    '|---|---:|---:|---:|---:|---:|---:|',
]
for predictor in P['predictors']:
    for budget in P['budgets']:
        entry = predictor_entry(predictor['id'], budget)
        values = [entry['methods'][method]['rmse_pp'] for method in METHODS]
        lines.append(f"| {predictor['id']} | {budget} | " + ' | '.join(f'{value:.3f}' for value in values) + ' |')
small_budget_regressions = []
for predictor in P['predictors']:
    entry = predictor_entry(predictor['id'], 16)
    small_budget_regressions.append(100 * (entry['methods']['adaptive_corrected']['rmse_pp']
                                           / entry['methods']['stratified_corrected']['rmse_pp'] - 1))
primary_stratified_gains = []
for predictor in P['predictors']:
    for budget in P['primary_budgets']:
        entry = predictor_entry(predictor['id'], budget)
        primary_stratified_gains.append(100 * (1 - entry['methods']['stratified_corrected']['rmse_pp']
                                               / entry['methods']['random_raw']['rmse_pp']))
lines += [
    '',
    '## Main findings',
    '',
    f"- **The registered adaptive gate fails for every predictor.** At 32/64 labels, adaptive allocation changes macro RMSE by −2.2% to −0.2% relative to fixed stratified correction; every change is a regression.",
    f"- **Small pilots are actively harmful here.** At 16 labels, adaptive RMSE is {min(small_budget_regressions):.1f}%–{max(small_budget_regressions):.1f}% worse than fixed stratified correction. Differences become small at 128 labels, but there is no adaptive benefit to justify the extra stage.",
    f"- **The nonadaptive predictor benefit is modest.** Fixed stratified correction improves over random raw by at most {max(primary_stratified_gains):.1f}% relative RMSE at the primary budgets. Some mixed-predictor random-correction cells are worse than random raw. At 32/64 labels, macro RMSE remains roughly 8/5 percentage points.",
    '- The result does not support expanding this allocation rule. It also does not establish that every possible prediction-assisted estimator is useless; it shows that the registered predictor-assisted gains are too small and the adaptive stage unhelpful on these retained suites.',
    '',
    '## Primary-budget results by suite',
    '',
    'Values average RMSE over the registered predictor fits. “Adaptive gain” is the RMSE reduction from fixed stratified corrected to adaptive corrected; negative values are regressions.',
    '',
    '| Predictor | Labels | Suite | N | Sampled | Random raw | Stratified corrected | Adaptive corrected | Adaptive gain |',
    '|---|---:|---|---:|---:|---:|---:|---:|---:|',
]
for predictor in P['predictors']:
    for budget in P['primary_budgets']:
        for suite in SUITES:
            cells = cell_entries(predictor['id'], budget, suite)
            random_raw = mean_rmse(predictor['id'], budget, suite, 'random_raw')
            stratified = mean_rmse(predictor['id'], budget, suite, 'stratified_corrected')
            adaptive = mean_rmse(predictor['id'], budget, suite, 'adaptive_corrected')
            lines.append(f"| {predictor['id']} | {budget} | {suite} | {cells[0]['n']} | {budget / cells[0]['n']:.1%} | "
                         f'{random_raw:.3f} | {stratified:.3f} | {adaptive:.3f} | {100 * (1 - adaptive / stratified):+.1f}% |')
lines += [
    '',
    '## Registered gate',
    '',
    '| Predictor | RMSE reduction at 32 | RMSE reduction at 64 | Adaptive no worse than random | Gate |',
    '|---|---:|---:|---|---|',
]
for entry in R['gate_by_predictor']:
    lines.append(f"| {entry['predictor']} | {100 * entry['adaptive_rmse_reduction_over_stratified'][0]:+.1f}% | "
                 f"{100 * entry['adaptive_rmse_reduction_over_stratified'][1]:+.1f}% | "
                 f"{entry['adaptive_no_worse_than_random']} | {'pass' if entry['passed'] else 'fail'} |")
lines += ['', f"**Overall registered gate: {'PASS' if R['continue_gate_passed'] else 'FAIL'}** "
                '(requires at least two predictor settings to pass).', '']
if R['continue_gate_passed']:
    lines += ['The registered replay supports further investigation of adaptive allocation. This is not yet evidence on untouched tasks, calibrated intervals or end-to-end inference savings. Any continuation must freeze a new hypothesis and count those costs.', '']
else:
    lines += ['The registered improvement threshold was not met. Do not sweep strata, shrinkage, stage weights, heads or allocation variants on these same query outcomes. Preserve the complete replay and treat adaptive allocation as unvalidated.', '']
lines += [
    '## Related methods and novelty boundary',
    '',
    '- [Stratified Prediction-Powered Inference](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c9fcd02e6445c7dfbad6986abee53d0d-Abstract.html) already combines predictions, stratification, sampled labels and valid inference.',
    '- [TS–Neyman](https://arxiv.org/html/2606.08418v1) already studies adaptive residual-variance allocation for model evaluation and reports that two-stage plug-in rules can be brittle under sparse pilots. Our fixed-stage estimator is a conservative registered comparison, not a claim to invent adaptive stratified estimation.',
    '- The research value here is therefore limited to whether solver-specific prefill predictions provide useful strata/residuals for capability evaluation on these task sources and budgets.',
    '',
    '## Interpretation boundaries',
    '',
    '- Random and stratified correction can tolerate systematic probability bias, but useful variance reduction still depends on residual variation. A weak predictor is not guaranteed to beat ordinary sampling.',
    '- Each replay estimates the mean of a fixed saved outcome vector. It does not measure new-rollout randomness, pass@K, benchmark-population generalization or fresh confirmation.',
    '- Label-count efficiency is not token efficiency. Full-prompt prefill is still required for every question, and adaptive sampling can select responses with different lengths.',
    '- The legacy suite and budgets 16/128 are retained in `results.json` as secondary size and protocol checks; no pooled score is formed across official and custom protocols.',
    '',
    '## Reproduction',
    '',
    '```sh',
    'bash experiments/task_information/active_evaluation/run.sh',
    '```',
    '',
    '[Protocol](protocol.json) · [Aggregate results](results.json) · [Verification](verification.json)',
    '',
]
(HERE / 'RESULTS.md').write_text('\n'.join(lines))
print(f"Wrote {HERE / 'RESULTS.md'}")
