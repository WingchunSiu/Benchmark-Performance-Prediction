"""Render aggregate-only joint-outcome results without loading task-level data."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
r=json.loads((HERE/'evaluate_report.json').read_text());f=json.loads((HERE/'fit.json').read_text());v=json.loads((HERE/'verify.json').read_text())
methods={'logistic':'Logistic','mlp':'MLP','moe':'End-to-end MoE'}
fams=['mmlu','gpqa','cruxeval_output','mbpp_plus']
lines=['# Step 1: MoE, logistic, and MLP with joint success/failure supervision','',
'Completed: 2026-12-01. Frozen original Qwen3-1.7B, full task text, official execution and scoring; exactly the same inputs and label splits as the old joint comparison. This round is a regression comparison on previously inspected query panels.','',
'See the [checkpoint diagnostic](DEBUG.md) for training curves, gate/expert roles, and causes of GPQA overestimation: replay of 144 saved checkpoints, with 0 new training or labels.','',
'## Expectations and rationale','',
'The hypothesis is that knowledge and code questions may require different directions for success prediction. Logistic shares one direction; MoE allows multiple input-dependent directions, with final mixture BCE updating the gate and experts together. The per-example gradient is `dL/da_k=(p-y)/(p(1-p))*g_k*(p_k-p)`, so routing supervision comes from experts’ success/failure predictions on that question rather than question-set identity.','',
'Prior low-confidence expectation: full-budget primary MAE improves by 0–1.5pp over the old source-supervised mixture; no definite expectation of beating stronger independent heads, the original frozen combination, or MLP. Half/full-data curves check data sensitivity. This expectation is saved in [protocol.json](protocol.json); results do not overwrite prior predictions.','',
'## Main results at the same budget','',
'Full budget contains 2,439 purchased labels (2,207 train + 232 dev); half budget is 1,336 (1,104 train + the same 232 dev). There are 1,955 queries: MMLU 586, GPQA 447, CRUXEval 672, MBPP+ 250. GPQA has no training labels of its own, and each code set has 128 support labels; supervision conditions for zero-target-label transfer and code adaptation are preserved.','',
'The primary metric equally averages whole-group score errors across four question-set families, computing AE per seed before averaging. The primary selection rule uses dev score-estimation error; NLL selection is a fixed secondary comparison.','',
'| Label budget | Method | Dev-score-selected query MAE (pp) | Dev-NLL-selected query MAE (pp) |','|---|---|---:|---:|']
for budget in ['half','full']:
 for method,title in methods.items():
  aa=r['methods'][f'{budget}__{method}__score']['primary_mae_pp'];bb=r['methods'][f'{budget}__{method}__nll']['primary_mae_pp']
  lines.append(f'| {budget} | {title} | {aa:.3f} | {bb:.3f} |')

if f['choices']['full__moe__score']['epoch']==0:
 lines += ['', '**The primary selection rule chose MoE epoch0, the warm initialization before any updates. This column therefore does not reflect gains from joint training; also examine the actually trained NLL-selected results and supplementary trained-only diagnostic.**']
lines += ['', '## Predicted scores and errors by question-set family','',
'Full labels and dev-score selection below; predicted scores average predictions across three seeds, while AE averages the three seeds’ individual errors rather than computing error after averaging predictions. Parentheses show AE in pp.','',
'| Method | MMLU | GPQA | CRUXEval-output | MBPP+ |','|---|---:|---:|---:|---:|']
actual=r['methods']['full__logistic__score']['families']
lines.append('| Official query score | '+' | '.join(f'{actual[s]["actual_percent"]:.2f}%' for s in fams)+' |')
for method,title in methods.items():
 row=r['methods'][f'full__{method}__score']['families']
 lines.append('| '+title+' | '+' | '.join(f'{row[s]["predicted_percent"]:.2f}% ({row[s]["ae_pp"]:.2f})' for s in fams)+' |')
lines += ['', '## Uncertainty in primary comparisons','',
'Differences are former minus latter; negative values favor the former. Intervals use 2,000 paired task-bootstrap replicates stratified by original cohort/subject, conditional on fixed support and models; seed results are separate and are not treated as support randomness.','',
'| Comparison (full/score) | ΔMAE (pp) | Conditional 95% interval |','|---|---:|---:|']
for a,b in [('full__moe__score','full__logistic__score'),('full__moe__score','full__mlp__score'),('full__moe__score','reference__moe3_score'),('full__moe__score','reference__frozen_knowledge_code')]:
 q=r['paired'][a+'__minus__'+b];lines.append(f'| {a} − {b} | {q["delta_pp"]:.3f} | [{q["ci95"][0]:.3f}, {q["ci95"][1]:.3f}] |')
lines += ['', 'The original frozen knowledge-LR + code-pooled combination and source-supervised mixture are historical references; differences in methods, scalers, and training are retained. New full-data logistic predictions replayed the old matched-condition logistic results to avoid baseline implementation changes.','',
'## Dev selection and training diagnostics','',
'| Budget | Method | Score selection | Query MAE across three seeds (pp) |','|---|---|---|']
for budget in ['half','full']:
 for method,title in methods.items():
  c=f['choices'][f'{budget}__{method}__score'];ss=r['methods'][f'{budget}__{method}__score']['per_run_primary_mae_pp']
  choice=f'C_ref={c["c"]}' if method=='logistic' else f'{c["config"]}, epoch={c["epoch"]}'
  lines.append(f'| {budget} | {title} | {choice} | '+', '.join(f'{z:.3f}' for z in ss)+' |')
lines += ['', 'Parameter counts: '+', '.join(f'{name}={n:,}' for name,n in f['parameter_counts'].items())+'. MLP width 6 is an approximately parameter-matched candidate, while width 256 retains the original larger prediction head; MoE has 3 experts without prespecified domain identities.','',
'Warm initialization uses train-only pooled LR with fixed C plus independent perturbations; cold initialization is independently random. Both train on final success/failure loss over all training questions; configuration and epoch are selected by mean dev error across three seeds. Epoch0 is also a prespecified candidate; selecting it indicates that training did not improve the corresponding dev selection objective.','',
'## Data-scale diagnostic','',
'| Method | full − half MAE (pp) | Conditional 95% interval |','|---|---:|---:|']
for method,title in methods.items():
 q=r['paired'][f'full__{method}__score__minus__half__{method}__score'];lines.append(f'| {title} | {q["delta_pp"]:.3f} | [{q["ci95"][0]:.3f}, {q["ci95"][1]:.3f}] |')
lines += ['',
'Both budgets share the original full-train unlabeled standardization statistics, differing only in training-label count; dev is fixed. Neural methods train for 200 epochs, with more optimization steps per epoch at full budget; trajectories and early-stopping selections remain in fit.json. These curves diagnose data sensitivity under this registered training procedure; assess expansion alongside train/dev gaps, seed stability, and errors by question set.','',
'## Verification, cost, and artifacts','',
f'- {v["moe_training_trajectories_checked"]} MoE training trajectories were all checked for nonzero gate/expert gradients from BCE alone and actual parameter updates; synthetic gradient-formula and stable-loss checks passed.',
f'- {v["family_metric_cells"]} new per-seed/family metrics were independently recomputed; dev selection, seed-error aggregation, CPU weight replay, and original input hashes were checked.',
f'- New neural training runs: {f["summary"]["neural_trajectories"]}; logistic fits: {f["summary"]["logistic_fits"]}; fitting time: {f["seconds"]:.1f} seconds; evaluation time: {r["summary"]["seconds"]:.1f} seconds, excluding Modal startup. 0 new solver generations, scoring, or labels.',
'- Raw states, prediction vectors, and weights are stored only at `/work/joint_training` on the Modal work volume; local files contain code, protocol, aggregate results, and hashes. Source experiments and official scores are unchanged.',
'- Full per-cohort metrics, NLL/Brier/AUROC, all seeds, and routing diagnostics are in evaluate_report.json/fit.json; checks are in verify.json. Original evaluate.json is retained; reporting_amendment.json records corrections to constant/independent-head label summaries, leaving primary methods and paired differences unchanged.','',
'```sh','modal run experiments/task_information/benchmark_specific/score_confirmation/joint_training/run_training.py --stage pipeline','modal run experiments/task_information/benchmark_specific/score_confirmation/joint_training/diagnose_trained.py','python3 experiments/task_information/benchmark_specific/score_confirmation/joint_training/correct_aggregate_labels.py','python3 experiments/task_information/benchmark_specific/score_confirmation/joint_training/build_report.py','```','']
if (HERE/'trained_only_diagnostic.json').exists():
 d=json.loads((HERE/'trained_only_diagnostic.json').read_text())
 lines += ['## Supplement: allow only actually trained checkpoints','',
 f'After the primary selector chose epoch0, a supplementary explanatory diagnostic excluded epoch0 from the same saved checkpoints and selected using the same source-dev score-estimation error. No new fits or query-based selection. Selected {d["choice"]["config"]}, epoch{d["choice"]["epoch"]}, with query MAE **{d["primary_mae_pp"]:.3f} pp**. This diagnostic was added after observing epoch0 selection and does not replace the original primary result.','',
 'By question-set family: '+', '.join(f'{s}predicted {d["families"][s]["predicted_percent"]:.2f}%/AE{d["families"][s]["ae_pp"]:.2f}pp' for s in fams)+'.','',
 '## Updated expectations and current decision','',
 'This round did not obtain the expected score-estimation gains from joint training. Training did lower training BCE and update both gate and experts; dev scores and transfer predictions did not improve in parallel, and the primary selector fell back to initialization. Errors and seed variation for actually trained checkpoints are also fully retained.','',
 'Train/dev curves show rapid fitting of training data followed by declining dev probability quality. This occurs at both half and full budgets; current evidence prioritizes the match among capacity/regularization, independent task coverage, and transfer selection rather than a shortage of training epochs. Further data expansion should add useful independent coverage and give all methods equal new labels; the current scale is not treated as a ceiling for data or MoE.','',
 'For now, retain the original knowledge-logistic + code-pooled reference at 3.70pp. The next change should continue serving cross-question-set prediction and preregister how to distinguish data coverage, training variance, and source-dev selection effects. Persistent state reading remains a long-task extension; do not restart unsupported head scans.','']
(HERE/'RESULTS.md').write_text('\n'.join(lines))
print('Wrote aggregate-only RESULTS.md')
