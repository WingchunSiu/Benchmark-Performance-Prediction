"""Write complete numeric tables from verified aggregate artifacts."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'evaluation.json').read_text())
verification=json.loads((HERE/'verification.json').read_text())
lines=['# Results: official-protocol label coverage','',
       'MMLU-Pro predeclared category subset, not the full benchmark score. '+data['scope'],
       '', 'Both recipes have 600 binary outcome labels per solver. Predictor dev has '+
       '180 questions. Test has 256 biology + 256 physics questions. All test forecasts '+
       'were frozen before official test generation.','',
       '## Primary paired comparison','',
       'Negative mixed-minus-math NLL means improvement. Intervals resample test '+
       'questions within category and condition on the fitted heads.','',
       '| Solver | Mixed − math NLL | Paired 95% interval | Replication criterion for this solver |',
       '|---|---:|---:|---|']
for solver,v in data['primary'].items():
    lo,hi=v['paired_95_ci']
    lines.append(f"| {solver} | {v['mixed_minus_math_nll']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {'Met' if v['support_criterion_met'] else 'Not met'} |")
lines+=['','## All methods','',
        '| Solver | Recipe | Method | Test NLL | Brier | AUROC | Two-subject score MAE (pp) |',
        '|---|---|---|---:|---:|---:|---:|']
for solver,info in data['solvers'].items():
    for key,v in info['methods'].items():
        recipe,method=key.split('__'); o=v['overall']
        lines.append(f"| {solver} | {recipe} | {method} | {o['nll']:.4f} | {o['brier']:.4f} | {o['auroc']:.3f} | {v['macro_score_mae_pp']:.2f} |")
lines+=['','## Per-category feature-head forecasts','',
        '| Solver | Recipe | Category | Official score (%) | Forecast (%) | Error (pp) | NLL | AUROC |',
        '|---|---|---|---:|---:|---:|---:|---:|']
for solver,info in data['solvers'].items():
    for recipe in ['math_only','mixed']:
        for cat,v in info['methods'][recipe+'__final_logistic']['categories'].items():
            lines.append(f"| {solver} | {recipe} | {cat} | {100*v['observed']:.2f} | {100*v['predicted']:.2f} | {v['bias_pp']:+.2f} | {v['nll']:.4f} | {v['auroc']:.3f} |")
lines+=['','## Gains beyond the corresponding training-rate constant','',
        'Head-minus-constant NLL is better when negative. The final column asks '+
        'whether broader labels improve that gain, beyond their change to the base rate.','',
        '| Solver | Method | Math head − constant | Mixed head − constant | Change [95% interval] |',
        '|---|---|---:|---:|---:|']
for solver,info in data['solvers'].items():
    for method,v in info['coverage_comparison'].items():
        if method=='training_constant':continue
        lo,hi=v['change_in_head_minus_constant_95_ci']
        lines.append(f"| {solver} | {method} | {v['math_head_minus_constant_nll']:+.4f} | {v['mixed_head_minus_constant_nll']:+.4f} | {v['change_in_head_minus_constant_nll']:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
lines+=['','## Development selection','',
        'Same fixed C grids, unweighted binary logistic likelihood and shared '+
        'category-macro dev NLL selection. Complete candidate rows are in evaluation.json.','',
        '| Solver | Recipe | Method | Selected C | Macro dev NLL |',
        '|---|---|---|---:|---:|']
for solver,info in data['solvers'].items():
    for recipe,recipeinfo in info['fit']['recipes'].items():
        for method,v in recipeinfo['methods'].items():
            selected=next(row for row in v['dev_candidates'] if row['C']==v['selected_C'])
            lines.append(f"| {solver} | {recipe} | {method} | {v['selected_C']:g} | {selected['macro_dev_nll']:.4f} |")
lines+=['','## Official generation diagnostics','',
        'The source-category counts combine training and dev. Official extraction '+
        'fallbacks and length-limit endings are retained in all scores.','',
        '| Solver | Category | Questions | Correct | Official score (%) | Random extraction fallback | Length-limit endings | Generated tokens | Warm seconds |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
for solver,info in data['solvers'].items():
    for cat,v in info['official_generation'].items():
        lines.append(f"| {solver} | {cat} | {v['questions']} | {v['correct']} | {100*v['accuracy']:.2f} | {v['unparsed_random_fallback']} | {v['finish_reasons'].get('length',0)} | {v['generated_tokens']:,} | {v['seconds']:.1f} |")
lines+=['','## Integrity and artifacts','',
        f"Primary integrity checks: {verification['passed']}/{verification['total']}. "+
        'The unchanged author scorer is used, including both save_res calls. '+
        'Second-pass binary labels reproduce the author-returned counts and RNG state exactly.',
        '', 'Raw data and fitted artifacts stay in the Modal run recorded in protocol.json. '+
        'See DESIGN.md for pre-outcome decisions, diagnostics.json for descriptive '+
        'follow-up, and figures/ for the design, paired effects, score forecasts and reliability plots.','']
(HERE/'RESULTS.md').write_text('\n'.join(lines))
print('Wrote RESULTS.md')
