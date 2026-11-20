"""Render completed aggregate reports; raw records stay on Modal."""
import json
from pathlib import Path

p=Path(__file__).resolve().parent
r=json.loads((p/'fit.json').read_text());j=json.loads((p/'joint_tuned.json').read_text());g=json.loads((p/'grading.json').read_text())
methods=[('old_2396_logistic','Original 2,396 questions, logistic'),('expanded_4000_constant','4,000 questions, training-average baseline'),('expanded_4000_logistic','4,000 questions, logistic'),('text','4,000 questions, text baseline'),('expanded_4000_ridge','4,000 questions, ridge'),('expanded_4000_lms','4,000 questions, fixed-step LMS'),('expanded_4000_idbd','4,000 questions, IDBD')]
lines=['# Expanded same-solver data and IDBD results','',
 'Frozen Qwen3.5-9B. Predict final success from the initial question representation, before answering. The original and expanded training recipes use the same solver, answering policy, development set, and test set.','',
 '## Dataset','',
 '4,000 mathematics training questions: 2,396 retained audited questions plus 1,604 DeepMath questions. Each has two attempts. The 460 development and 760 test questions each have four attempts. Thinking is enabled; temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5, and 8,192 output tokens. SWE retains its published coding policy, with 795 valid scored attempts across 50 tasks.','',
 '| Mathematics split | Attempts scored | Success rate | Answers reaching token limit |','|---|---:|---:|---:|']
for role in ['train','dev_id','dev_ood','test_id','test_ood','test_external']:
 v=g['groups'][role];lines.append(f"| {role} | {v['answers']} | {100*v['success_rate']:.1f}% | {v['truncated']} |")
lines+=['',f"Scoring exceptions excluded: {g['excluded_unscored']}.",'',
 '## Mathematics prediction','',
 'Per-question error is the average absolute gap between a predicted probability and the observed success fraction across four answers. Values are percentage points. Log loss scores probability forecasts; lower is better.','']
for panel,title in [('test','All 760 test questions'),('external_aime','AIME: 60 questions from a source excluded from training'),('math_counting_probability','MATH counting/probability: 150 questions'),('deepmath','DeepMath: 200 new questions')]:
 lines += ['### '+title,'','| Method | Predicted mean | Actual mean | Per-question error | Log loss |','|---|---:|---:|---:|---:|']
 for name,label in methods:
  if panel not in r['math'][name]:continue
  v=r['math'][name][panel]
  if v.get('valid') is False:lines.append(f'| {label} | unstable training | — | — | — |');continue
  lines.append(f"| {label} | {100*v['predicted']:.1f}% | {100*v['observed']:.1f}% | {100*v['frequency_mae']:.2f} | {v['nll']:.4f} |")
 lines+=['']
lines+=['The counting/probability panel preserves the historical task split. Expanded DeepMath training covers some of these topics; AIME is the separate unseen-source evaluation.','',
 '## Code-task prediction','',
 'Use the unchanged five task folds. SWE-only and the primary joint logistic head both select regularization with three inner task folds. Joint supervision gives mathematics and code tasks equal total weight.','',
 '| Method | Predicted mean | Actual mean | Per-question error | Log loss |','|---|---:|---:|---:|---:|']
swe=[('Training-average baseline',r['swe']['swe_only_constant']),('Mathematics only, logistic',r['swe']['math_only_logistic']),('SWE only, logistic',r['swe']['swe_only_logistic']),('Mathematics + SWE, logistic with inner-fold selection',j['metrics']),('Mathematics + SWE, math-selected logistic settings',r['swe']['joint_logistic']),('Mathematics + SWE, math-selected IDBD settings',r['swe']['joint_idbd'])]
for name,v in swe:
 if v.get('valid') is False:lines.append(f'| {name} | unstable training | — | — | — |');continue
 lines.append(f"| {name} | {100*v['predicted']:.1f}% | {100*v['observed']:.1f}% | {100*v['frequency_mae']:.2f} | {v['nll']:.4f} |")
lines+=['','## Paired comparisons','',
 'Negative log-loss differences favor the first method. Intervals resample whole test questions/tasks.','',
 '| Comparison | Difference | 95% bootstrap interval |','|---|---:|---|']
for name,v in r['paired_math_comparisons'].items():lines.append(f"| {name} | {v['nll_difference']:.4f} | [{v['task_bootstrap95'][0]:.4f}, {v['task_bootstrap95'][1]:.4f}] |")
lines.append(f"| Joint logistic minus SWE-only logistic | {j['nll_difference_vs_swe_only']:.4f} | [{j['task_bootstrap95'][0]:.4f}, {j['task_bootstrap95'][1]:.4f}] |")
lines+=['','## Method and reproducibility','',
 'All heads use the same frozen final-layer representation. IDBD is the published linear squared-loss update with an adaptive learning rate per parameter. Fixed-step LMS and ridge share its squared-loss objective; logistic is the established primary method. Development labels select settings, with three example-order seeds for online methods. Scalar-equation and zero-meta-rate implementation checks pass.','',
 'Exact settings and all development trials: fit.json. Joint selection: joint_tuned.json. Collection and grading: manifest.json and grading.json. Data, rollout text, feature arrays and fitted heads remain in the Modal volume at /runs/cs467-math-swe-idbd-20261030-v1. See PROTOCOL.md for split and selection rules.','',
 'IDBD reference: https://cdn.aaai.org/AAAI/1992/AAAI92-027.pdf','']
(p/'RESULTS.md').write_text('\n'.join(lines))
print(p/'RESULTS.md')
