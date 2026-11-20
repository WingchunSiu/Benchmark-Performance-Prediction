"""Fixed learning-curve tables and figures from aggregate exports only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
def read(n):return json.loads((HERE/n).read_text())
C=read('protocol.json');EV=read('evaluation.json');FITS=read('fits.json');COLLECTION=read('collection.json');VERIFY=read('verification.json')
SIZES=C['sizes'];METHODS=C['methods'];SOLVERS=list(C['solvers'])
NAMES={'pooled_linear':'Pooled linear','domain_soft':'Domain experts + frozen gate','domain_hard':'Known-domain experts',
       'pooled_domain_intercepts':'Shared slopes + domain offsets','global_constant':'Global constant','domain_constant':'Domain constants',
       'length':'Length/counts','tfidf':'TF-IDF'}
SN={'qwen17':'Qwen3-1.7B','qwen8':'Qwen3-8B'}
COLORS={'pooled_linear':'#276CAF','domain_soft':'#D56E28','domain_constant':'#777F88','length':'#7D5CA5','tfidf':'#35956A'}
OUT=HERE/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                    'savefig.dpi':180,'pdf.fonttype':42})
def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(OUT/f'{name}.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig)
def bounds(v):return f'[{v[0]:+.4f}, {v[1]:+.4f}]'
def average(n,method,field):return float(np.mean([EV['solvers'][s]['sizes'][str(n)][method][field] for s in SOLVERS]))

fig,axes=plt.subplots(1,2,figsize=(11.4,4.5))
for method in ['pooled_linear','domain_soft','domain_constant','length','tfidf']:
    for ax,field in zip(axes,['nll','score_mae_pp']):
        strong=method in ['pooled_linear','domain_soft']
        ax.plot(SIZES,[average(n,method,field) for n in SIZES],marker='o',color=COLORS[method],lw=2 if strong else 1,
                ls='-' if strong else ':',label=NAMES[method])
for ax in axes:ax.set_xticks(SIZES);ax.set_xlabel('Training labels per solver');ax.grid(alpha=.15)
axes[0].set_ylabel('Macro test NLL');axes[1].set_ylabel('Macro subject-score MAE (pp)')
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.08),ncol=3,frameon=False,fontsize=9)
fig.suptitle('Training-sample learning curve: same fixed test questions',fontsize=13,y=1.02)
fig.tight_layout();save(fig,'learning_curve')

fig,axes=plt.subplots(2,2,figsize=(10.5,6.5))
for i,s in enumerate(SOLVERS):
    for j,field in enumerate(['nll','score_mae_pp']):
        ax=axes[i,j]
        for method in ['pooled_linear','domain_soft']:
            ax.plot(SIZES,[EV['solvers'][s]['sizes'][str(n)][method][field] for n in SIZES],marker='o',color=COLORS[method],label=NAMES[method])
        ax.set_title(SN[s]);ax.set_xticks(SIZES);ax.set_xlabel('Training labels');ax.set_ylabel('Test NLL' if field=='nll' else 'Subject-score MAE, pp');ax.grid(alpha=.15)
handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.025),ncol=2,frameon=False)
fig.suptitle('Both solvers retained at every fixed training size',fontsize=13,y=1.02)
fig.tight_layout();save(fig,'per_solver_curves')

fig,axes=plt.subplots(2,2,figsize=(10.5,6.5))
for i,s in enumerate(SOLVERS):
    for j,method in enumerate(['pooled_linear','domain_soft']):
        ax=axes[i,j]
        for split,color,style in [('train','#777F88','--'),('dev','#D56E28','-'),('test','#276CAF','-')]:
            values=[EV['solvers'][s]['sizes'][str(n)][method]['nll'] if split=='test' else FITS[s]['sizes'][str(n)][split+'_nll'][method] for n in SIZES]
            ax.plot(SIZES,values,marker='o',color=color,ls=style,label=split)
        ax.set_title(SN[s]+' / '+NAMES[method]);ax.set_xticks(SIZES);ax.set_xlabel('Training labels');ax.set_ylabel('NLL');ax.grid(alpha=.15)
handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.025),ncol=3,frameon=False)
fig.suptitle('Observed train/development/test loss versus data size',fontsize=13,y=1.02)
fig.tight_layout();save(fig,'fit_generalization_curves')

fig,axes=plt.subplots(2,2,figsize=(10.5,6.5))
for i,s in enumerate(SOLVERS):
    for method,key in [('pooled_linear','pooled_linear'),('domain_soft','experts')]:
        yy=[FITS[s]['sizes'][str(n)]['selected'][key]['C_reference'] for n in SIZES]
        axes[i,0].plot(SIZES,yy,marker='s' if method=='pooled_linear' else 'o',markersize=7 if method=='pooled_linear' else 4,
                       color=COLORS[method],lw=2.4 if method=='pooled_linear' else 1.4,label=NAMES[method]);axes[i,0].set_yscale('log')
    pooled=[FITS[s]['sizes'][str(n)]['capacity']['pooled_linear']['local_effective_df'] for n in SIZES]
    expert=np.array([[FITS[s]['sizes'][str(n)]['capacity'][cat]['local_effective_df'] for cat in C['categories']] for n in SIZES])
    axes[i,1].plot(SIZES,pooled,marker='o',color=COLORS['pooled_linear'],label='Pooled readout')
    axes[i,1].plot(SIZES,expert.mean(axis=1),marker='o',color=COLORS['domain_soft'],label='Mean expert readout')
    axes[i,1].fill_between(SIZES,expert.min(axis=1),expert.max(axis=1),color=COLORS['domain_soft'],alpha=.15)
    axes[i,0].set_title(SN[s]+': selected reference C');axes[i,1].set_title(SN[s]+': local IRLS capacity')
    axes[i,0].set_ylabel('Reference C (average-loss penalty grid)');axes[i,1].set_ylabel('Local effective df per success head')
    for ax in axes[i]:ax.set_xticks(SIZES);ax.set_xlabel('Total training labels');ax.grid(alpha=.15)
handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.04),ncol=2,frameon=False,fontsize=9)
fig.suptitle('Regularization and local capacity with fixed representations',fontsize=13,y=1.02)
fig.text(.5,-.085,'Right: expert curve is the per-head mean; shading is the range across three domains.\nEach expert receives one third of the total training labels shown on the x-axis.',ha='center',fontsize=9)
fig.tight_layout();save(fig,'regularization_capacity')

selected=[('pooled_linear__2100_vs_600','Pooled: 2100 − 600','#276CAF'),
          ('domain_soft__2100_vs_600','Domain experts: 2100 − 600','#D56E28'),
          ('moe_vs_pooled__600','MoE − pooled at 600','#777F88'),
          ('moe_vs_pooled__2100','MoE − pooled at 2100','#7D5CA5')]
fig,axes=plt.subplots(1,2,figsize=(11,3.8),sharey=True)
for i,(key,name,color) in enumerate(selected):
    v=EV['macro'][key]
    for ax,field,ci_field in [(axes[0],'nll_change','nll_change_ci95'),(axes[1],'score_mae_change_pp','score_mae_change_ci95_pp')]:
        lo,hi=v[ci_field];ax.hlines(i,lo,hi,color=color,lw=1.8);ax.vlines([lo,hi],i-.045,i+.045,color=color,lw=1.2);ax.scatter(v[field],i,color=color,s=36)
for ax in axes:ax.axvline(0,color='#4B5560',ls='--',lw=1);ax.grid(axis='x',alpha=.15)
axes[0].set_yticks(range(4),[v[1] for v in selected]);axes[0].invert_yaxis()
axes[0].set_xlabel('NLL change (lower is better)');axes[1].set_xlabel('Subject-score MAE change, pp (lower is better)')
fig.suptitle('Fixed larger-data comparisons: paired question uncertainty',fontsize=13,y=1.02)
fig.text(.5,-.06,'Two solvers × three covered domains. Same 600 test questions per solver.\n95% intervals condition on fitted heads and fixed nested training identities.',ha='center',fontsize=9)
fig.tight_layout();save(fig,'primary_changes')

lines=['# Fixed training-sample learning curve: results','',EV['scope'],'',
       'The answering models, feature transforms, gate and evaluation questions are unchanged. '+
       'Only correctness-label training size and development-selected readout coefficients change. '+
       'The 600-label anchor reuses exact saved predictors; larger sizes use nested 400/700-per-domain prefixes.','',
       '## Macro method table','',
       '| Training labels | Method | NLL | Subject-score MAE, pp |','|---:|---|---:|---:|']
for n in SIZES:
    for method in METHODS:lines.append(f"| {n} | {NAMES[method]} | {average(n,method,'nll'):.4f} | {average(n,method,'score_mae_pp'):.2f} |")
lines+=['','## Primary paired changes','',
        '| Comparison | NLL change [95% interval] | Score-MAE change, pp [95% interval] |','|---|---:|---:|']
for key,name,_ in selected:
    v=EV['macro'][key];lines.append(f"| {name} | {v['nll_change']:+.4f} {bounds(v['nll_change_ci95'])} | {v['score_mae_change_pp']:+.4f} {bounds(v['score_mae_change_ci95_pp'])} |")
lines+=['','## Every solver and method','',
        '| Solver | Labels | Method | Train NLL | Dev NLL | Test NLL | Brier | AUROC | Score MAE, pp |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
for s in SOLVERS:
    for n in SIZES:
        for method in METHODS:
            v=EV['solvers'][s]['sizes'][str(n)][method];f=FITS[s]['sizes'][str(n)]
            lines.append(f"| {SN[s]} | {n} | {NAMES[method]} | {f['train_nll'][method]:.4f} | {f['dev_nll'][method]:.4f} | {v['nll']:.4f} | {v['brier']:.4f} | {v['auroc']:.3f} | {v['score_mae_pp']:.2f} |")
lines+=['','## Per-domain forecasts for the two main methods','',
        '| Solver | Labels | Domain | Actual, % | Pooled forecast, % | Mixture forecast, % | Pooled NLL | Mixture NLL |',
        '|---|---:|---|---:|---:|---:|---:|---:|']
for s in SOLVERS:
    for n in SIZES:
        mm=EV['solvers'][s]['sizes'][str(n)]
        for cat in C['categories']:
            a=mm['pooled_linear']['categories'][cat];b=mm['domain_soft']['categories'][cat]
            lines.append(f"| {SN[s]} | {n} | {cat} | {100*a['observed']:.2f} | {100*a['predicted']:.2f} | {100*b['predicted']:.2f} | {a['nll']:.4f} | {b['nll']:.4f} |")
lines+=['','## Selected regularization and local capacity','',
        'Reference C represents the same average-loss penalty at every size. Actual C=C_reference*n_reference/n. '+
        'The pooled/control reference is 600 labels; an expert reference is 200. '+
        'The gate and all transforms are frozen. Local df is a conditional IRLS diagnostic.','',
        '| Solver | Labels | Head | Reference C | Actual C | Local df | Training failures |','|---|---:|---|---:|---:|---:|---:|']
for s in SOLVERS:
    for n in SIZES:
        f=FITS[s]['sizes'][str(n)]
        for head in ['pooled_linear']+C['categories']:
            key='pooled_linear' if head=='pooled_linear' else 'experts';h=f['capacity'][head];sel=f['selected'][key]
            lines.append(f"| {SN[s]} | {n} | {head} | {sel['C_reference']} | {sel['C_actual']:.8g} | {h['local_effective_df']:.2f} | {h['failures']} |")
lines+=['','## Separate cached subject-shift diagnostic','',
        'The original biology/physics outcomes stay separate from the covered-domain learning curve.','',
        '| Solver | Labels | Method | NLL | Score MAE, pp |','|---|---:|---|---:|---:|']
for s in SOLVERS:
    for n in SIZES:
        for method in ['pooled_linear','domain_soft']:
            v=EV['solvers'][s]['cached_shift'][str(n)][method]
            lines.append(f"| {SN[s]} | {n} | {NAMES[method]} | {v['nll']:.4f} | {v['score_mae_pp']:.2f} |")
lines+=['','## New official training-label collection','',
        '| Solver | Domain | New questions | Successes | Unparsed fallback | Length-limit endings | Warm seconds |',
        '|---|---|---:|---:|---:|---:|---:|']
for s,value in COLLECTION.items():
    for cat,g in value['generation'].items():lines.append(f"| {SN[s]} | {cat} | {g['questions']} | {g['correct']} | {g['unparsed_random_fallback']} | {g['finish_reasons'].get('length',0)} | {g['seconds']:.1f} |")
lines+=['','## Integrity and interpretation','',
        f"{VERIFY['passed']}/{VERIFY['total']} verification checks pass; {len(EV['anchor_checks'])} anchor-vector/metric checks reproduce the original results. "+
        'Official labels are retained. Every size is reported, with no test-based size selection. '+
        'The same question draws are used across methods, sizes and solvers. Intervals condition on the fitted heads '+
        'and fixed nested training sample; they do not resample training pools. All raw data and weights remain on Modal.','']
(HERE/'RESULTS.md').write_text('\n'.join(lines))

checks={}
for method in METHODS:
    for large,small in [(1200,600),(2100,600),(2100,1200)]:
        key=f'{method}__{large}_vs_{small}'
        for field,target in [('nll','nll_change'),('score_mae_pp','score_mae_change_pp')]:
            change=average(large,method,field)-average(small,method,field)
            checks[key+'/'+field]=bool(abs(change-EV['macro'][key][target])<1e-12)
for n in SIZES:
    for field,target in [('nll','nll_change'),('score_mae_pp','score_mae_change_pp')]:
        checks[f'moe_vs_pooled/{n}/{field}']=bool(abs(average(n,'domain_soft',field)-average(n,'pooled_linear',field)-EV['macro'][f'moe_vs_pooled__{n}'][target])<1e-12)
for s in SOLVERS:
    checks[s+'/all_sizes_and_methods']=set(EV['solvers'][s]['sizes'])==set(map(str,SIZES)) and all(set(v)==set(METHODS) for v in EV['solvers'][s]['sizes'].values())
    checks[s+'/fixed_test_observed_scores']=all(EV['solvers'][s]['sizes'][str(n)]['pooled_linear']['categories'][cat]['observed']==EV['solvers'][s]['sizes']['600']['pooled_linear']['categories'][cat]['observed'] for n in SIZES for cat in C['categories'])
    checks[s+'/gate_frozen']=all(f['gate_unchanged'] for f in FITS[s]['sizes'].values())
checks['all_2200_new_training_outcomes']=sum(g['questions'] for value in COLLECTION.values() for g in value['generation'].values())==2200
assert all(checks.values()),checks
(HERE/'aggregate_checks.json').write_text(json.dumps({'checks':checks,'passed':sum(checks.values()),'total':len(checks),'all_passed':True},indent=2)+'\n')
print(json.dumps({'report':'RESULTS.md','learning_figures':5,'sizing_figures':2,'aggregate_checks':len(checks)},indent=2))
