"""Rebuild tables and scientific figures using exported aggregates only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text())
C=read('protocol.json');EV=read('evaluation.json');FITS=read('fits.json');VERIFY=read('verification.json')
BASE=read('../official_coverage_20261107/evaluation.json')
METHODS=C['new_methods'];CELLS=[(s,r) for s in C['solvers'] for r in C['recipes']]
NAMES={'final_logistic':'Original linear','training_constant':'Train-rate constant','length':'Length/counts',
       'tfidf':'TF-IDF','prior_linear_residual':'Prior linear correction','prior_mlp_residual':'Prior MLP',
       'prior_bilinear':'Prior bilinear','fixed_gate':'Fixed gate','moe':'Learned gate (MoE)'}
COLORS={'fixed_gate':'#777F88','moe':'#276CAF'}
OUT=HERE/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                    'axes.spines.right':False,'savefig.dpi':180,'pdf.fonttype':42})
def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(OUT/f'{name}.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig)
def draw(ax,y,point,bounds,color):
    ax.hlines(y,*bounds,color=color,lw=1.8);ax.vlines(bounds,y-.045,y+.045,color=color,lw=1.2)
    ax.scatter(point,y,color=color,s=36,zorder=3)
def label(s,r):return f"{'1.7B' if s=='qwen17' else '8B'} / {'math-only' if r=='math_only' else 'mixed'}"
def bounds(v):return f'[{v[0]:+.4f}, {v[1]:+.4f}]'

rows=[('fixed_gate','Fixed gate − original linear','#777F88'),
      ('moe','MoE − original linear','#276CAF'),
      ('moe_vs_fixed_gate','MoE − fixed gate','#D56E28'),
      ('moe_vs_prior_bilinear','MoE − prior bilinear','#7D5CA5')]
fig,axes=plt.subplots(1,2,figsize=(11.5,3.8),sharey=True)
for i,(kind,name,color) in enumerate(rows):
    v=EV['macro'][kind];key='nll_change_vs_linear' if kind in METHODS else 'nll_change'
    draw(axes[0],i,v[key],v['nll_change_ci95'],color)
    draw(axes[1],i,v['score_mae_change_pp'],v['score_mae_change_ci95_pp'],color)
for ax in axes:ax.axvline(0,color='#4B5560',ls='--',lw=1);ax.grid(axis='x',alpha=.15)
axes[0].set_yticks(range(len(rows)),[v[1] for v in rows]);axes[0].invert_yaxis()
axes[0].set_xlabel('Change in NLL (lower is better)');axes[1].set_xlabel('Change in subject-score MAE, pp (lower is better)')
fig.suptitle('Two-expert readout: macro effect over all four conditions',fontsize=13,y=1.02)
fig.text(.5,-.055,'Two solvers × two recipes; fixed primary seed. Paired 95% question-bootstrap intervals.\n512 cached questions per solver; exploratory regression comparison.',ha='center',fontsize=9)
fig.tight_layout();save(fig,'macro_comparison')

fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharey=True)
for i,(s,r) in enumerate(CELLS):
    for j,kind in enumerate(METHODS):
        v=EV['solvers'][s]['recipes'][r]['comparisons'][kind];y=i+(j-.5)*.22
        draw(axes[0],y,v['nll_change_vs_linear'],v['nll_change_ci95'],COLORS[kind])
        draw(axes[1],y,v['score_mae_change_pp'],v['score_mae_change_ci95_pp'],COLORS[kind])
for ax in axes:
    ax.axvline(0,color='#4B5560',ls='--',lw=1);ax.axhline(1.5,color='#4B5560',ls=':',alpha=.5);ax.grid(axis='x',alpha=.15)
axes[0].set_yticks(range(4),[label(s,r) for s,r in CELLS]);axes[0].invert_yaxis()
axes[0].set_xlabel('NLL change vs original linear');axes[1].set_xlabel('Subject-score MAE change, pp')
handles=[plt.Line2D([0],[0],marker='o',color=COLORS[k],label=NAMES[k]) for k in METHODS]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.02),ncol=2,frameon=False)
fig.suptitle('Every solver and training recipe',fontsize=13,y=1.02)
fig.tight_layout();save(fig,'all_conditions')

fig,axes=plt.subplots(2,2,figsize=(10.5,6.3))
for ax,(s,r) in zip(axes.flat,CELLS):
    for kind in METHODS:
        detail=FITS[s]['recipes'][r][kind];trace=detail['selected_primary_curve'];v=detail['primary_trial']
        ax.plot([p['epoch'] for p in trace],[p['dev_macro_nll'] for p in trace],color=COLORS[kind],label=NAMES[kind])
        ax.scatter(v['best_epoch'],v['dev_macro_nll'],s=25,color=COLORS[kind])
    parent=BASE['solvers'][s]['fit']['recipes'][r]['methods']['final_logistic']
    baseline=next(v['macro_dev_nll'] for v in parent['dev_candidates'] if v['C']==parent['selected_C'])
    ax.axhline(baseline,color='#343B42',ls='--',lw=1,label='Original linear')
    ax.set_title(label(s,r));ax.set_xlabel('Epoch');ax.set_ylabel('Development NLL');ax.grid(alpha=.15)
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.025),ncol=3,frameon=False)
fig.suptitle('Development selection at chosen regularization, fixed primary seed',fontsize=13,y=1.02)
fig.tight_layout();save(fig,'development_curves')

fig,axes=plt.subplots(1,2,figsize=(10.5,4.6),sharey=True)
for i,(s,r) in enumerate(CELLS):
    routing=EV['solvers'][s]['recipes'][r]['routing_diagnostics']['moe']
    for j,role in enumerate(['train','dev','test']):
        v=routing[role]['all'];y=i+(j-1)*.19;color=['#777F88','#D56E28','#276CAF'][j]
        axes[0].scatter(v['gate_first_std'],y,color=color,s=32,label=role if i==0 else None)
        axes[1].scatter(v['dynamic_mixing_rms'],y,color=color,s=32)
axes[0].set_yticks(range(4),[label(s,r) for s,r in CELLS]);axes[0].invert_yaxis()
axes[0].set_xlabel('Standard deviation of first gate weight');axes[1].set_xlabel('RMS logit change due to dynamic mixing')
for ax in axes:ax.grid(axis='x',alpha=.15);ax.set_xlim(left=0)
axes[0].legend(frameon=False,loc='upper right',fontsize=9)
fig.suptitle('Learned routing: variation and contribution to the correction',fontsize=13,y=1.02)
fig.text(.5,-.03,'Selected primary models. Train: 600 questions; dev: 180; test: 512.\nDynamic mixing compares each fitted model with its own experts averaged uniformly.',ha='center',fontsize=9)
fig.tight_layout();save(fig,'routing_diagnostics')

lines=['# Two-expert readout: complete results','',EV['scope'],'',
       'The frozen answering model, prompt features and official outcomes are unchanged. '+
       'Both heads reuse the exact prior 64-D projection. Fitting uses Modal CPUs; no new outcomes or GPUs.','',
       '## Macro changes','',
       'Uniform average over two solvers and two training recipes. Negative is better. '+
       'Primary seed is fixed in advance. Paired intervals condition on the fitted heads.','',
       '| Comparison | NLL change [95% interval] | Subject-score MAE change, pp [95% interval] |',
       '|---|---:|---:|']
for kind,name,_ in rows:
    v=EV['macro'][kind];key='nll_change_vs_linear' if kind in METHODS else 'nll_change'
    lines.append(f"| {name} | {v[key]:+.4f} {bounds(v['nll_change_ci95'])} | {v['score_mae_change_pp']:+.4f} {bounds(v['score_mae_change_ci95_pp'])} |")
lines+=['','## All methods and conditions','',
        '| Solver / recipe | Method | NLL | Brier | AUROC | Subject-score MAE, pp |',
        '|---|---|---:|---:|---:|---:|']
for s,r in CELLS:
    for method in C['base_methods']+['prior_'+k for k in C['reference_methods']]+METHODS:
        v=EV['solvers'][s]['recipes'][r]['methods'][method]
        lines.append(f"| {label(s,r)} | {NAMES[method]} | {v['nll']:.4f} | {v['brier']:.4f} | {v['auroc']:.3f} | {v['score_mae_pp']:.2f} |")
lines+=['','## Subject forecasts','',
        '| Solver / recipe | Subject | Actual, % | Original linear, % | Fixed gate, % | MoE, % |',
        '|---|---|---:|---:|---:|---:|']
for s,r in CELLS:
    mm=EV['solvers'][s]['recipes'][r]['methods']
    for cat in C['test_categories']:
        ps=[100*mm[k]['categories'][cat]['predicted'] for k in ['final_logistic']+METHODS]
        lines.append(f"| {label(s,r)} | {cat} | {100*mm['final_logistic']['categories'][cat]['observed']:.2f} | "+' | '.join(f'{p:.2f}' for p in ps)+' |')
lines+=['','## Development choices and seed variation','',
        'Lambda minimizes mean best-positive-epoch development NLL over the three seeds. '+
        'Every trial is in fits.json; all selected seeds are in evaluation.json.','',
        '| Solver / recipe | Head | Parameters | Lambda | Best epoch (primary) | Dev NLL (primary) | Test NLL mean ± SD | Test score MAE mean ± SD, pp |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
for s,r in CELLS:
    for kind in METHODS:
        detail=FITS[s]['recipes'][r][kind];v=detail['primary_trial']
        st=EV['solvers'][s]['recipes'][r]['training_seed_stability'][kind]
        lines.append(f"| {label(s,r)} | {NAMES[kind]} | {v['parameters']} | {detail['selected_lambda']} | {v['best_epoch']} | {v['dev_macro_nll']:.4f} | {st['mean']['nll']:.4f} ± {st['sample_std']['nll']:.4f} | {st['mean']['score_mae_pp']:.2f} ± {st['sample_std']['score_mae_pp']:.2f} |")
lines+=['','## Macro effects for every seed','',
        '| Head | Seed | NLL change vs original | Score MAE change, pp |','|---|---:|---:|---:|']
for kind in METHODS:
    for seed,v in EV['macro'][kind]['seed_macro_changes'].items():
        lines.append(f"| {NAMES[kind]} | {seed} | {v['nll']:+.4f} | {v['score_mae_pp']:+.4f} |")
lines+=['','## Routing diagnostics','',
        'Expert indices are arbitrary. These aggregates describe the primary fitted models. '+
        'Dynamic-mixing RMS compares the fitted gate with uniform weights on its own fitted experts; '+
        'the separately trained fixed-gate control remains the performance comparison.','',
        '| Solver / recipe | Role | Questions | Mean gate 1 | Gate 1 SD | Entropy, nats | Max gate >0.9 | Expert gap RMS | Correction RMS | Dynamic-mixing RMS |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for s,r in CELLS:
    diag=EV['solvers'][s]['recipes'][r]['routing_diagnostics']
    for role in ['train','dev','test']:
        v=diag['moe'][role]['all']
        lines.append(f"| {label(s,r)} | {role} | {v['questions']} | {v['gate_mean'][0]:.3f} | {v['gate_first_std']:.3f} | {v['gate_entropy_nats']:.3f} | {v['fraction_max_gate_above_point9']:.3f} | {v['expert_gap_rms']:.4f} | {v['correction_rms']:.4f} | {v['dynamic_mixing_rms']:.4f} |")
lines+=['','## Runtime and integrity','',
        f"Worker elapsed times, including per-trial commits: 1.7B {FITS['qwen17']['fit_seconds']:.1f}s; 8B {FITS['qwen8']['fit_seconds']:.1f}s. "+
        'Four CPUs per worker, two workers maximum. These are pipeline times, not solver-generation times.','',
        f"{VERIFY['passed']}/{VERIFY['total']} verification checks pass. "+
        f"{len(EV['source_baseline_checks'])} original-baseline metric checks and {len(EV['prior_head_checks'])} prior-head metric checks pass. "+
        'Source artifacts remain unchanged. Every selected checkpoint reproduces its predictions. '+
        'The exact parent projection and arrays are reused. Source labels alone are used in fitting.','',
        'All four conditions and all selected seeds are reported. This completes the fixed two-expert attempt; '+
        'no expert-count or temperature search follows automatically.','']
(HERE/'RESULTS.md').write_text('\n'.join(lines))

checks={}
for kind in METHODS:
    for metric,target in [('nll','nll_change_vs_linear'),('score_mae_pp','score_mae_change_pp')]:
        dd=[EV['solvers'][s]['recipes'][r]['methods'][kind][metric]-EV['solvers'][s]['recipes'][r]['methods']['final_logistic'][metric] for s,r in CELLS]
        checks[kind+'/'+metric]=bool(abs(np.mean(dd)-EV['macro'][kind][target])<1e-12)
for pair,(left,right) in C['extra_pairs'].items():
    for metric,target in [('nll','nll_change'),('score_mae_pp','score_mae_change_pp')]:
        dd=[EV['solvers'][s]['recipes'][r]['methods'][left][metric]-EV['solvers'][s]['recipes'][r]['methods'][right][metric] for s,r in CELLS]
        checks[pair+'/'+metric]=bool(abs(np.mean(dd)-EV['macro'][pair][target])<1e-12)
checks['all_48_trials']=sum(len(v['trials']) for s in FITS.values() for r in s['recipes'].values() for v in r.values())==48
checks['moe_260_parameters']=2*(64*2+2)==C['architecture']['moe_parameters']
checks['fixed_gate_130_parameters']=64*2+2==C['architecture']['fixed_gate_parameters']
checks['all_fixed_gates_uniform']=all(abs(role['all']['gate_mean'][0]-.5)<1e-14 and role['all']['dynamic_mixing_rms']<1e-14 for s,r in CELLS for role in EV['solvers'][s]['recipes'][r]['routing_diagnostics']['fixed_gate'].values())
assert all(checks.values()),checks
(HERE/'aggregate_checks.json').write_text(json.dumps({'checks':checks,'passed':sum(checks.values()),'total':len(checks),'all_passed':True},indent=2)+'\n')
print(json.dumps({'report':'RESULTS.md','figures':4,'aggregate_checks':len(checks)},indent=2))
