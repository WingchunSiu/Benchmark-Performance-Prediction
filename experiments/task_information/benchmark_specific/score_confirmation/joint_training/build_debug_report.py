"""Summarize aggregate checkpoint diagnostics; task-level arrays stay on Modal."""
import hashlib, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
d = json.loads((HERE/'debug_components.json').read_text())
f = json.loads((HERE/'fit.json').read_text())
assert hashlib.sha256((HERE/'debug_components.py').read_bytes()).hexdigest() == d['runner_sha256']
rows = d['records']

def selected(cfg, epoch):
    return [r for r in rows if r['config']['id'] == cfg and r['epoch'] == epoch]

def avg(cfg, epoch, role, component, key):
    return float(np.mean([r['roles'][role][component][key] for r in selected(cfg,epoch)]))

def curve(cfg, epoch, role, key):
    return float(np.mean([z[role][key] for r in f['fits']['full']['moe'] if r['config']['id'] == cfg for z in r['trace'] if z['epoch'] == epoch]))

def pct(vals):
    return ', '.join(f'{v:.2f}' for v in vals)

# This is an exploratory diagnostic, not a publication figure.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
epochs = f['fits']['full']['moe'][0]['trace']
epochs = [r['epoch'] for r in epochs]
for cfg, name, color in [(0,'Warm', '#2864a5'), (3,'Cold','#c86130')]:
    for role, style in [('train','-'),('dev','--')]:
        axes[0].plot(epochs,[curve(cfg,e,role,'nll') for e in epochs],style,color=color,label=f'{name} {role}')
    for role, style, label in [('train','-','train'),('query_gpqa','--','GPQA')]:
        axes[1].plot(epochs,[np.mean([r['roles'][role]['gate_entropy'] for r in selected(cfg,e)]) for e in epochs],style,color=color,label=f'{name} {label}')
    values = np.array([[r['roles']['query_gpqa']['mixture']['predicted_percent'] for r in selected(cfg,e)] for e in epochs])
    axes[2].plot(epochs,values.mean(1),color=color,label=f'{name} forecast')
    axes[2].fill_between(epochs,values.min(1),values.max(1),color=color,alpha=.13)
actual = selected(0,0)[0]['roles']['query_gpqa']['mixture']['actual_percent']
axes[2].axhline(actual,color='#333333',ls=':',label=f'Actual {actual:.1f}%')
for ax,title,ylabel in zip(axes,['Train / dev loss','Routing sharpens early','GPQA forecast; bands = seed range'],['Macro NLL','Mean gate entropy','Predicted score (%)']):
    ax.set(xlabel='Epoch',ylabel=ylabel,title=title)
    ax.set_xscale('symlog',linthresh=5); ax.set_xlim(0,220)
    ax.set_xticks([0,5,25,200],[0,5,25,200]); ax.grid(alpha=.18); ax.legend(fontsize=8)
axes[1].set_ylim(0,1.15)
axes[2].set_ylim(0,100)
fig.savefig(HERE/'debug_curves.png',dpi=150); plt.close(fig)

lines = ['# Joint MoE: training, routing, and transfer diagnostics','',
'2026-12-01. Replayed 144 saved checkpoints and decomposed 72 in detail; 0 new training runs, answers, or labels. The following diagnoses causes after inspecting results; original primary comparisons and official scores retain their original values.','',
'**Main finding: overfitting and transfer routing amplify each other. A code expert receives almost no corrective gradient on knowledge training questions yet receives GPQA routing weight; its GPQA predictions have extrapolated to about 98%. Development selection based only on source-group mean scores has difficulty identifying this problem.**','',
'![Training, gate, and GPQA prediction curves](debug_curves.png)','',
'## 1. Training happened, but the useful phase was short','',
'Warm initializes from same-budget pooled LR plus small perturbations; below, weight_decay=.01, averaged over three seeds. NLL and score AE equally weight five source groups.','',
'| Epoch | Train NLL | Dev NLL | Dev score AE (pp) |','|---:|---:|---:|---:|']
for e in [0,5,10,25,50,200]:
    lines.append(f'| {e} | {curve(0,e,"train","nll"):.3f} | {curve(0,e,"dev","nll"):.3f} | {curve(0,e,"dev","score"):.2f} |')
lines += ['',
'Dev NLL improves at epoch 5; clear divergence begins by epoch 10. Cold and MLP show train/dev gaps in the same direction. The earliest save interval is 5 epochs, so current records can locate the change only within this interval.','',
'## 2. What the gate and experts actually learned','',
'For a Bernoulli mixture, let `g_k=gate`, `p_k=expert`, and `p=sum(g_k*p_k)`. After observing label y, that expert’s responsibility is','',
'`r_k = g_k p_k^y (1-p_k)^(1-y) / [p^y (1-p)^(1-y)]`.','',
'The corresponding logit gradients are `dL/da_k=g_k-r_k` and `dL/de_k=r_k(p_k-y)`. Training therefore requires only correct combined predictions; this loss does not guarantee expert semantics or behavior in new domains. When a class of training questions is barely routed to an expert, its corrective signal on that class also approaches zero.','',
'Observed results show stable code/knowledge separation alongside seed differences. For the selected early warm model, code gate entropy is near 0, MMLU about 0.21, and GPQA about 0.67 (uniform three-way routing is 1.10). Expert prediction disagreement outside their respective routing coverage grows with training.','',
'The most severe GPQA overestimate comes from cold/.01/epoch25, the supplementary trained-only score selection. The table identifies the **code expert with the most training responsibility**; expert indices do not correspond across seeds.','',
'| Seed | Expert index | Code share of this expert’s training responsibility | Its predicted GPQA score | GPQA mean gate weight on it | Final GPQA prediction |','|---:|---:|---:|---:|---:|---:|']
for r in selected(3,25):
    c=r['most_code_responsibility_expert']; k=c['index']; v=r['roles']['query_gpqa']
    lines.append(f'| {r["seed"]} | {k} | {100*c["code_fraction_of_its_responsibility"]:.2f}% | {100*v["expert_mean"][k]:.2f}% | {100*v["gate_mean"][k]:.2f}% | {v["mixture"]["predicted_percent"]:.2f}% |')
without=avg(3,25,'query_gpqa','without_most_code_trained_expert','predicted_percent')
lines += ['',
f'Actual GPQA is {actual:.2f}%. These code experts receive almost all training correction from 192 code questions, with little contribution from the other knowledge questions, yet receive about 39% mean gate weight on GPQA. Diagnostically removing this expert and renormalizing the remaining gates lowers the three-seed mean prediction from 65.49% to **{without:.2f}%**. Overestimation is greatly reduced, while extrapolation by the remaining experts is still high.','',
'Another control shows that the gate itself matters: uniformly mixing the early warm model’s trained experts on CRUX would predict 61.29%; the learned gate lowers this to 34.93%, versus an actual 34.38%. The repair therefore needs to address both out-of-distribution routing and expert constraints. Expert removal is an intervention to locate the cause and does not count as a new method score.','',
'## 3. Current development selection is unstable and does not simulate deployment transfer','',
'Training BCE uses per-question labels; dev score AE retains only each group’s `|mean(p-y)|`. Within-group overestimates and underestimates can cancel, and permuting per-question predictions within a group does not change it. The 232 dev labels ultimately form only five group means, two with 32 labels each. For a 32-question sample with success rate near half, the simple-random-sampling standard error is about 9pp.','',
'| Candidate | Dev score AE (pp) | Dev NLL | Query score MAE (pp) |','|---|---:|---:|---:|',
f'| Warm/.1/epoch5 | {curve(1,5,"dev","score"):.3f} | {curve(1,5,"dev","nll"):.3f} | 7.109 |',
f'| Cold/.01/epoch25 | {curve(3,25,"dev","score"):.3f} | {curve(3,25,"dev","nll"):.3f} | 12.276 |','',
'Across 1,000 source-grouped paired resamples of the same dev questions, score selection returns to warm initialization 38.7% of the time, selects warm epoch 5 25.7%, and cold epoch 25 16.8%; selections spread across other epochs too. NLL selection stays at warm epoch 5 in 81.0%. The fixed cold25 versus warm5 score-difference 95% interval is [-2.36,+2.76]pp, while cold’s worse NLL persists in every resample. Intervals reflect only sampling variation in these dev questions, excluding uncertainty from changing the training set.','',
'The primary objective remains query score-estimation error. This motivates improving transfer development sets and selection stability rather than changing the primary objective to NLL; per-question NLL can identify candidates that already clearly overfit.','',
'## 4. GPQA differs substantially from training questions in the current representation','',
'Using 2048-dimensional features after the same frozen scaler, compute Euclidean distance from each question to its nearest training question; training questions exclude themselves.','',
'| Data | Median nearest-training-question distance |','|---|---:|']
for name,label in [('train','Train'),('dev','Source dev'),('query_mmlu','MMLU query'),('query_gpqa','GPQA query'),('query_cruxeval_output','CRUX query'),('query_mbpp_plus','MBPP query')]:
    lines.append(f'| {label} | {d["geometry"][name]["nearest_train_distance_quantiles"][1]:.2f} |')
lines += ['',
'Source dev largely continues train’s geometric coverage; GPQA is farther away. Distance describes differences in the current representation and does not directly attribute proportions to question semantics or prompts. Combined with expert extrapolation and the routing intervention, the current explanation is that same-domain dev fails to expose transfer errors in time.','',
'## 5. Neural-model regularization was not aligned with the strong baseline','',
'The current LR objective can be written as `weighted_mean_BCE + lambda/2 * ||w||²`, where `lambda=1/(C*n)=1/(.0001*2015)=4.96`, with no intercept penalty. AdamW decay is an update rule and its numeric value cannot be equated directly with this lambda.','',
'During actual training, warm’s total three-expert weight norm grows from about 0.17 to about 0.70 at epoch 5 and about 8.78 at epoch 200. The strongest current decay=1.0 alone produces about 8.6% shrinkage over the first 5 epochs/90 steps; the two smaller settings produce about 0.09% and 0.90%. Observed weight growth and train/dev divergence support prioritizing explicit regularization and update magnitude.','',
'Equal weighting of five source groups gives 192 code training labels 40% of BCE weight; each code question has about 7.3 times an engineering question’s weight. The Kish weight-concentration metric is 987.6 (2,207 total rows), describing information concentration after weighting rather than the number of independent questions. This weighting rule is the same for all methods; routed code experts still have very little actual question coverage.','',
'## Priorities and testable expectations','',
'1. **First constrain departure from the strong baseline.** On the same data, compare explicit L2, smaller updates, or constrained residuals with LR as the shared component; fix a minimal comparison before fitting. Expect a smaller train/dev gap, delayed expert saturation and hard routing, and less seed disagreement on GPQA. If source dev improves but transfer bias remains, continue addressing coverage.','2. **Make development tasks simulate unseen question sets.** Add independent task sources and hold out whole task types for dev; keep official query identities isolated. All methods continue using the same label budget, selecting by cross-task score MAE with NLL helping exclude clear overfitting. Expect development selection to better anticipate unseen-task error rather than fit the existing five means more precisely.','3. **Add independent coverage.** Code experts are supervised almost entirely by 192 questions, and GPQA-related representations lack coverage. Adding related but independent question groups is more direct than repeating existing trajectories; give LR, MLP, and MoE the same additional budget.','',
'These three follow-up actions are ordered by the located problems; this round completes diagnosis only, without adding training branches.','',
'## Reproduction and verification','',
'- Original frozen code, input, and parent-experiment hash checks passed. The maximum dev-score replay difference across 144 checkpoints was 0.0000033pp; maximum NLL difference for epoch≤25 was about 1.5e-7. For late saturated models, CPU/GPU float32 replay had maximum NLL difference 0.000355; original curves retain original GPU records.','- Component probabilities and responsibilities use float64/log-space; correlations for zero-variance experts are null. Original per-question arrays, predictions, and weights remain only on Modal.','- [Diagnostic protocol](debug_protocol.json), [aggregate data](debug_components.json), [run code](debug_components.py). Successful Modal run `ap-JDnHcy8oZ0XWpS6ZMBYqA6`; checkpoint replay and bootstrap took about 12.1 seconds, excluding startup.','',
'```sh','modal run experiments/task_information/benchmark_specific/score_confirmation/joint_training/debug_components.py','python3 experiments/task_information/benchmark_specific/score_confirmation/joint_training/build_debug_report.py','```','']
(HERE/'DEBUG.md').write_text('\n'.join(lines))
print('Wrote DEBUG.md and exploratory debug_curves.png')
