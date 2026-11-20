"""Tables and scientific figures from aggregate artifacts only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
CONFIG=json.loads((HERE/'protocol.json').read_text())
EV=json.loads((HERE/'evaluation.json').read_text())
FITS=json.loads((HERE/'fits.json').read_text())
VERIFY=json.loads((HERE/'verification.json').read_text())
BASE=json.loads((HERE.parent/'official_coverage_20261107/evaluation.json').read_text())
METHODS=['linear_residual','mlp_residual','bilinear']
NAMES={'final_logistic':'Original linear','training_constant':'Train-rate constant','length':'Length/counts','tfidf':'TF-IDF',
       'linear_residual':'Linear correction','mlp_residual':'Matched MLP','bilinear':'Bilinear interactions'}
COLORS={'linear_residual':'#777F88','mlp_residual':'#276CAF','bilinear':'#D56E28'}
OUT=HERE/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                    'axes.spines.right':False,'savefig.dpi':180,'pdf.fonttype':42})


def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(OUT/f'{name}.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig)


def draw_interval(ax,y,point,bounds,color):
    ax.hlines(y,bounds[0],bounds[1],color=color,lw=1.8)
    ax.vlines(bounds,y-.045,y+.045,color=color,lw=1.2)
    ax.scatter(point,y,color=color,s=40,zorder=3)


fig,axes=plt.subplots(1,2,figsize=(11,3.5),sharey=True)
for i,kind in enumerate(METHODS):
    value=EV['macro'][kind]
    draw_interval(axes[0],i,value['nll_change_vs_linear'],value['nll_change_ci95'],COLORS[kind])
    draw_interval(axes[1],i,value['score_mae_change_pp'],value['score_mae_change_ci95_pp'],COLORS[kind])
for ax in axes:
    ax.axvline(0,color='#4B5560',ls='--',lw=1);ax.grid(axis='x',alpha=.15)
axes[0].set_yticks(range(3),[NAMES[k] for k in METHODS]);axes[0].invert_yaxis()
axes[0].set_xlabel('Change in NLL vs original linear\n← lower is better')
axes[1].set_xlabel('Change in subject-score MAE (pp)\n← lower is better')
axes[0].set_title('Question-outcome probability quality');axes[1].set_title('Subject-score forecast accuracy')
fig.suptitle('Nonlinear readout: macro effect across all four fixed conditions',fontsize=13,y=1.04)
fig.text(.5,-.08,'Two solvers × two training recipes; fixed primary seed. Paired 95% question-bootstrap intervals.\nCached official outcomes: exploratory regression comparison.',ha='center',fontsize=9)
fig.tight_layout();save(fig,'macro_comparison')

cells=[(s,r) for s in CONFIG['solvers'] for r in CONFIG['recipes']]
fig,axes=plt.subplots(1,2,figsize=(11,4.9),sharey=True)
for i,(solver,recipe) in enumerate(cells):
    rows=EV['solvers'][solver]['recipes'][recipe]['comparisons']
    for j,kind in enumerate(METHODS):
        y=i+(j-1)*.21;value=rows[kind]
        draw_interval(axes[0],y,value['nll_change_vs_linear'],value['nll_change_ci95'],COLORS[kind])
        draw_interval(axes[1],y,value['score_mae_change_pp'],value['score_mae_change_ci95_pp'],COLORS[kind])
for ax in axes:
    ax.axvline(0,color='#4B5560',ls='--',lw=1);ax.axhline(1.5,color='#4B5560',ls=':',alpha=.5);ax.grid(axis='x',alpha=.15)
labels=[f"{'1.7B' if s=='qwen17' else '8B'} / {'math-only' if r=='math_only' else 'mixed'}" for s,r in cells]
axes[0].set_yticks(range(4),labels);axes[0].invert_yaxis()
axes[0].set_xlabel('NLL change vs original linear');axes[1].set_xlabel('Subject-score MAE change (pp)')
handles=[plt.Line2D([0],[0],marker='o',color=COLORS[k],label=NAMES[k],lw=1.2) for k in METHODS]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.04),ncol=3,frameon=False,fontsize=9)
fig.suptitle('Complete regression comparison: every solver and training recipe',fontsize=13,y=1.02)
fig.tight_layout();save(fig,'all_conditions')

fig,axes=plt.subplots(2,2,figsize=(11,6.5),sharex=False,sharey=False)
for ax,(solver,recipe) in zip(axes.flat,cells):
    for kind in METHODS:
        detail=FITS[solver]['recipes'][recipe][kind];trace=detail['selected_primary_curve']
        xx=[p['epoch'] for p in trace];dy=[p['dev_macro_nll'] for p in trace]
        ax.plot(xx,dy,color=COLORS[kind],label=NAMES[kind],lw=1.5)
        best=detail['primary_trial'];ax.scatter(best['best_epoch'],best['dev_macro_nll'],color=COLORS[kind],s=25,zorder=3)
    parent=BASE['solvers'][solver]['fit']['recipes'][recipe]['methods']['final_logistic']
    baseline=next(v['macro_dev_nll'] for v in parent['dev_candidates'] if v['C']==parent['selected_C'])
    ax.axhline(baseline,color='#343B42',ls='--',lw=1,label='Original linear dev NLL')
    ax.set_title(f"{'1.7B' if solver=='qwen17' else '8B'} / {'math-only' if recipe=='math_only' else 'mixed'}")
    ax.set_xlabel('Epoch');ax.set_ylabel('Macro development NLL');ax.grid(alpha=.15)
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.035),ncol=4,fontsize=9,frameon=False)
fig.suptitle('Development selection: selected regularization, fixed primary seed',fontsize=13,y=1.02)
fig.tight_layout();save(fig,'development_curves')

def bounds(values):return f"[{values[0]:+.4f}, {values[1]:+.4f}]"


lines=['# Results: low-rank nonlinear success readout','',EV['scope'],'',
    'The answering model, prompt, feature position, outcomes and scoring remain those '+
    'of the pinned official source run. Only small residual heads are fitted. All raw '+
    'arrays, labels and fitted weights stay on Modal. No new solver outcomes or GPUs.','',
    '## Macro comparison against the unchanged original linear head','',
    'Uniform mean paired changes over the four fixed solver/recipe conditions; '+
    'negative is better. Primary seed '+str(EV['primary_seed'])+'. Shared question draws '+
    'keep recipes and solvers paired. Intervals condition on fitted models.','',
    '| Added head | NLL change [95% interval] | Subject-score MAE change, pp [95% interval] |',
    '|---|---:|---:|']
for kind in METHODS:
    v=EV['macro'][kind]
    lines.append(f"| {NAMES[kind]} | {v['nll_change_vs_linear']:+.4f} {bounds(v['nll_change_ci95'])} | {v['score_mae_change_pp']:+.4f} {bounds(v['score_mae_change_ci95_pp'])} |")
v=EV['macro']['bilinear_vs_mlp']
lines+=['',f"Bilinear minus size-matched MLP: NLL {v['nll_change']:+.4f} {bounds(v['nll_change_ci95'])}; "+
        f"score MAE {v['score_mae_change_pp']:+.4f} pp {bounds(v['score_mae_change_ci95_pp'])}.",'',
        '## Full method table','',
        '| Solver | Recipe | Method | NLL | Brier | AUROC | Subject-score MAE, pp |',
        '|---|---|---|---:|---:|---:|---:|']
for solver,recipe in cells:
    for method in CONFIG['base_methods']+METHODS:
        v=EV['solvers'][solver]['recipes'][recipe]['methods'][method]
        lines.append(f"| {solver} | {recipe} | {NAMES[method]} | {v['nll']:.4f} | {v['brier']:.4f} | {v['auroc']:.3f} | {v['score_mae_pp']:.2f} |")
lines+=['','## Per-subject original and new forecasts','',
        '| Solver | Recipe | Subject | Actual (%) | Original linear (%) | Linear correction (%) | Matched MLP (%) | Bilinear (%) |',
        '|---|---|---|---:|---:|---:|---:|---:|']
for solver,recipe in cells:
    methods=EV['solvers'][solver]['recipes'][recipe]['methods']
    for cat in CONFIG['test_categories']:
        actual=methods['final_logistic']['categories'][cat]['observed']
        ps=[methods[k]['categories'][cat]['predicted']*100 for k in ['final_logistic']+METHODS]
        lines.append(f"| {solver} | {recipe} | {cat} | {100*actual:.2f} | "+' | '.join(f'{x:.2f}' for x in ps)+' |')
lines+=['','## Development choices','',
        'Lambda minimizes mean best-positive-checkpoint dev NLL over the three fixed seeds. '+
        'The primary prediction uses the predeclared first seed. All trial summaries are in fits.json.','',
        '| Solver | Recipe | Head | Parameters | Lambda | Primary best epoch | Primary dev NLL | Primary train NLL |',
        '|---|---|---|---:|---:|---:|---:|---:|']
for solver,recipe in cells:
    for kind in METHODS:
        value=FITS[solver]['recipes'][recipe][kind];v=value['primary_trial']
        lines.append(f"| {solver} | {recipe} | {NAMES[kind]} | {v['parameters']} | {value['selected_lambda']} | {v['best_epoch']} | {v['dev_macro_nll']:.4f} | {v['train_nll']:.4f} |")
lines+=['','## Training-seed stability','',
        'Mean and sample standard deviation over all three selected-lambda seeds; no best-seed selection.','',
        '| Solver | Recipe | Head | NLL mean ± SD | Score MAE mean ± SD, pp |',
        '|---|---|---|---:|---:|']
for solver,recipe in cells:
    for kind in METHODS:
        v=EV['solvers'][solver]['recipes'][recipe]['training_seed_stability'][kind]
        lines.append(f"| {solver} | {recipe} | {NAMES[kind]} | {v['mean']['nll']:.4f} ± {v['sample_std']['nll']:.4f} | {v['mean']['score_mae_pp']:.2f} ± {v['sample_std']['score_mae_pp']:.2f} |")
lines+=['','## Macro effects for every training seed','',
        '| Head | Seed | Macro NLL change vs original | Macro score MAE change, pp |',
        '|---|---:|---:|---:|']
for kind in METHODS:
    for seed,v in EV['macro'][kind]['seed_macro_changes'].items():
        lines.append(f"| {NAMES[kind]} | {seed} | {v['nll']:+.4f} | {v['score_mae_pp']:+.4f} |")
lines+=['','## Runtime and integrity','',
        f"Fitting pipeline elapsed per CPU worker: 1.7B {FITS['qwen17']['fit_seconds']:.1f}s, "+
        f"8B {FITS['qwen8']['fit_seconds']:.1f}s, including projection and per-trial commits. "+
        'These are CPU pipeline times, not solver runtimes or a complete billing estimate.',
        '',f"Verification: {VERIFY['passed']}/{VERIFY['total']} checks pass. "+
        'All original source baseline metrics are reproduced; source artifacts remain unchanged. '+
        'Selected saved head checkpoints reproduce their predictions. Fitting reads only source-category labels, '+
        'and all selection/prediction locks precede evaluation access to cached test labels.',
        '', 'The test outcomes already existed and informed the project direction. '+
        'This is a complete bounded nonlinear comparison on the regression suite. '+
        'Independent confirmation has not been run.','']
(HERE/'RESULTS.md').write_text('\n'.join(lines))

checks={}
for kind in METHODS:
    ds=[];ms=[]
    for solver,recipe in cells:
        v=EV['solvers'][solver]['recipes'][recipe]['methods']
        ds.append(v[kind]['nll']-v['final_logistic']['nll']);ms.append(v[kind]['score_mae_pp']-v['final_logistic']['score_mae_pp'])
    checks[kind+'/macro_nll']=bool(abs(np.mean(ds)-EV['macro'][kind]['nll_change_vs_linear'])<1e-12)
    checks[kind+'/macro_score_mae']=bool(abs(np.mean(ms)-EV['macro'][kind]['score_mae_change_pp'])<1e-12)
checks['all_four_conditions']=len(cells)==4
checks['parameters_bilinear']=2*64*8+8==1032
checks['parameters_mlp']=64*16+16+16+1==1057
assert all(checks.values())
(HERE/'aggregate_checks.json').write_text(json.dumps({'checks':checks,'passed':sum(checks.values()),'total':len(checks),'all_passed':all(checks.values())},indent=2)+'\n')
print(json.dumps({'report':'RESULTS.md','figures':3,'aggregate_checks':len(checks),'macro':EV['macro']},indent=2))
