"""Rebuild research tables and plots from aggregate exports only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text())
C=read('protocol.json');EV=read('evaluation.json');SOLVERS=read('solvers.json');VERIFY=read('verification.json')
BASELINE=read('baseline_intervals.json') if (HERE/'baseline_intervals.json').exists() else None
NAMES={'global_constant':'Global constant','domain_constant':'Domain constants','length':'Length/counts','tfidf':'TF-IDF',
       'pooled_linear':'Pooled linear','pooled_domain_intercepts':'Shared slopes + domain offsets',
       'domain_hard':'Domain experts: known domain','domain_soft':'Domain experts: learned gate'}
SOLVER_NAMES={'qwen17':'Qwen3-1.7B','qwen8':'Qwen3-8B'}
PAIRS={'soft_vs_pooled':('domain_soft','pooled_linear'),'hard_vs_pooled':('domain_hard','pooled_linear'),
       'hard_vs_intercepts':('domain_hard','pooled_domain_intercepts'),
       'soft_vs_domain_constant':('domain_soft','domain_constant'),'soft_vs_hard':('domain_soft','domain_hard')}
COLORS={'pooled_linear':'#777F88','pooled_domain_intercepts':'#7D5CA5','domain_hard':'#D56E28','domain_soft':'#276CAF'}
OUT=HERE/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                    'savefig.dpi':180,'pdf.fonttype':42})
def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(OUT/f'{name}.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig)
def bounds(v):return f'[{v[0]:+.4f}, {v[1]:+.4f}]'
def draw(ax,y,value,interval,color):
    ax.hlines(y,*interval,color=color,lw=1.8);ax.vlines(interval,y-.045,y+.045,color=color,lw=1.2)
    ax.scatter(value,y,color=color,s=35,zorder=3)

rows=[('soft_vs_pooled','Learned-gate experts − pooled linear','#276CAF'),
      ('hard_vs_pooled','Known-domain experts − pooled linear','#D56E28'),
      ('hard_vs_intercepts','Known-domain experts − shared slopes/offsets','#7D5CA5'),
      ('soft_vs_domain_constant','Learned-gate experts − domain constants','#777F88')]
fig,axes=plt.subplots(1,2,figsize=(12.1,4),sharey=True)
for i,(key,name,color) in enumerate(rows):
    v=EV['macro'][key];draw(axes[0],i,v['nll_change'],v['nll_change_ci95'],color)
    draw(axes[1],i,v['score_mae_change_pp'],v['score_mae_change_ci95_pp'],color)
axes[0].set_yticks(range(len(rows)),[v[1] for v in rows]);axes[0].invert_yaxis()
for ax in axes:ax.axvline(0,color='#4B5560',ls='--',lw=1);ax.grid(axis='x',alpha=.15)
axes[0].set_xlabel('NLL change (lower is better)');axes[1].set_xlabel('Subject-score MAE change, pp (lower is better)')
fig.suptitle('Domain-partitioned expert training: complete macro comparison',fontsize=13,y=1.02)
fig.text(.5,-.05,'Two solvers × three domains; 200 new test questions per domain.\nPaired 95% question-bootstrap intervals, conditional on fitted heads.',ha='center',fontsize=9)
fig.tight_layout();save(fig,'macro_comparison')

fig,axes=plt.subplots(1,2,figsize=(11.5,4.5),sharey=True)
for ax,(s,sv) in zip(axes,EV['solvers'].items()):
    xx=np.arange(3)
    for j,kind in enumerate(['pooled_linear','pooled_domain_intercepts','domain_hard','domain_soft']):
        ps=[100*sv['methods'][kind]['categories'][cat]['predicted'] for cat in C['categories']]
        ax.scatter(xx+(j-1.5)*.095,ps,s=38,color=COLORS[kind],label=NAMES[kind])
    observed=[100*sv['methods']['pooled_linear']['categories'][cat]['observed'] for cat in C['categories']]
    ax.scatter(xx,observed,color='#20262C',marker='*',s=95,label='Official observed score',zorder=4)
    ax.set_xticks(xx,[cat.capitalize() for cat in C['categories']]);ax.set_title(SOLVER_NAMES[s]);ax.grid(axis='y',alpha=.15)
    ax.set_ylim(0,100);ax.set_xlim(-.35,2.35);ax.set_ylabel('Success rate (%)')
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.07),ncol=3,frameon=False,fontsize=9)
fig.suptitle('Fresh question test: score forecasts for every domain and solver',fontsize=13,y=1.02)
fig.tight_layout();save(fig,'score_forecasts')

fig,axes=plt.subplots(2,2,figsize=(10.5,6.5))
for i,s in enumerate(C['solvers']):
    fit=SOLVERS[s]['fit'];ax=axes[i,0]
    for key,color,name in [('expert_trials','#D56E28','Separate experts'),('metadata_trials','#7D5CA5','Shared slopes + offsets')]:
        trace=fit[key];ax.semilogx([v['C'] for v in trace],[v['dev_macro_nll'] for v in trace],marker='o',color=color,label=name)
    ax.axhline(fit['dev_nll']['pooled_linear'],ls='--',color='#777F88',label='Original pooled')
    ax.set_title(SOLVER_NAMES[s]+': outcome-head selection');ax.set_xlabel('Inverse regularization C');ax.set_ylabel('Development NLL');ax.grid(alpha=.15)
    trace=fit['gate_trials'];ax=axes[i,1]
    ax.semilogx([v['C'] for v in trace],[v['dev_macro_cross_entropy'] for v in trace],marker='o',color='#276CAF')
    ax.set_title(SOLVER_NAMES[s]+': domain-gate selection');ax.set_xlabel('Inverse regularization C');ax.set_ylabel('Domain cross entropy');ax.grid(alpha=.15)
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.025),ncol=3,frameon=False,fontsize=9)
fig.suptitle('Development choices fixed before new test outcomes',fontsize=13,y=1.02)
fig.tight_layout();save(fig,'development_selection')

fig,axes=plt.subplots(1,2,figsize=(9.7,4.2))
for ax,(s,sv) in zip(axes,EV['solvers'].items()):
    routing=sv['routing'];matrix=np.array([routing['by_domain'][cat]['mean_gate_weights'] for cat in C['categories']])
    im=ax.imshow(matrix,vmin=0,vmax=1,cmap='Blues')
    for i in range(3):
        for j in range(3):ax.text(j,i,f'{matrix[i,j]:.3f}',ha='center',va='center',color='white' if matrix[i,j]>.6 else '#20262C')
    ax.set_xticks(range(3),[v.capitalize() for v in C['categories']],rotation=20,ha='right')
    ax.set_yticks(range(3),[v.capitalize() for v in C['categories']]);ax.set_xlabel('Expert');ax.set_ylabel('Actual question domain')
    ax.set_title(f"{SOLVER_NAMES[s]}: gate accuracy {100*routing['accuracy']:.1f}%")
fig.suptitle('Mean learned-gate weights on all new test questions',fontsize=13,y=1.02)
fig.tight_layout();save(fig,'domain_routing')

if BASELINE:
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.7),sharey=True)
    for i,(kind,v) in enumerate(BASELINE['macro'].items()):
        draw(axes[0],i,v['nll_change'],v['nll_change_ci95'],'#276CAF')
        draw(axes[1],i,v['score_mae_change_pp'],v['score_mae_change_ci95_pp'],'#276CAF')
    axes[0].set_yticks(range(4),[NAMES[k] for k in BASELINE['macro']]);axes[0].invert_yaxis()
    for ax in axes:ax.axvline(0,color='#4B5560',ls='--',lw=1);ax.grid(axis='x',alpha=.15)
    axes[0].set_xlabel('Pooled linear − control: NLL');axes[1].set_xlabel('Pooled linear − control: score MAE, pp')
    fig.suptitle('Frozen prompt features versus simple controls on new questions',fontsize=13,y=1.02)
    fig.text(.5,-.07,'Lower is better. Paired 95% question-bootstrap intervals.\nAdditional uncertainty analysis of the same fixed predictions; no refitting.',ha='center',fontsize=9)
    fig.tight_layout();save(fig,'pooled_vs_simple_controls')

lines=['# Domain-partitioned experts: complete results','',EV['scope'],'',
       'Each expert sees only its own 200 training outcomes. The pooled baseline sees exactly their 600-question union. '+
       'All methods share the original full-vector feature transform. New test: 200 questions per domain per solver.','',
       '## Overall method table','',
       '| Solver | Method | NLL | Brier | AUROC | Mean within-domain AUROC | Subject-score MAE, pp |',
       '|---|---|---:|---:|---:|---:|---:|']
for s,sv in EV['solvers'].items():
    for kind in C['methods']:
        v=sv['methods'][kind]
        lines.append(f"| {SOLVER_NAMES[s]} | {NAMES[kind]} | {v['nll']:.4f} | {v['brier']:.4f} | {v['auroc']:.3f} | {v['macro_category_auroc']:.3f} | {v['score_mae_pp']:.2f} |")
lines+=['','## Macro paired changes','',
        'Equal weight for the two solvers and three domains. Negative is better. '+
        'The learned-gate versus pooled-linear comparison is primary.','',
        '| Comparison | NLL change [95% interval] | Score-MAE change, pp [95% interval] |','|---|---:|---:|']
for key,(left,right) in PAIRS.items():
    v=EV['macro'][key]
    lines.append(f"| {NAMES[left]} − {NAMES[right]} | {v['nll_change']:+.4f} {bounds(v['nll_change_ci95'])} | {v['score_mae_change_pp']:+.4f} {bounds(v['score_mae_change_ci95_pp'])} |")
if BASELINE:
    lines+=['','## Additional pooled-versus-simple baseline intervals','',BASELINE['scope'],'',
            '| Pooled linear minus control | NLL change [95% interval] | Score-MAE change, pp [95% interval] |','|---|---:|---:|']
    for kind,v in BASELINE['macro'].items():
        lines.append(f"| {NAMES[kind]} | {v['nll_change']:+.4f} {bounds(v['nll_change_ci95'])} | {v['score_mae_change_pp']:+.4f} {bounds(v['score_mae_change_ci95_pp'])} |")
lines+=['','## Every solver, domain and method','',
        '| Solver | Domain | Method | Official score, % | Predicted, % | Bias, pp | NLL | AUROC |',
        '|---|---|---|---:|---:|---:|---:|---:|']
for s,sv in EV['solvers'].items():
    for cat in C['categories']:
        for kind in C['methods']:
            v=sv['methods'][kind]['categories'][cat]
            lines.append(f"| {SOLVER_NAMES[s]} | {cat} | {NAMES[kind]} | {100*v['observed']:.2f} | {100*v['predicted']:.2f} | {v['bias_pp']:+.2f} | {v['nll']:.4f} | {v['auroc']:.3f} |")
lines+=['','## Development selection and training budget','',
        '| Solver | Expert C (shared) | Gate C | Metadata-control C | Gate parameters | Total expert parameters | Pooled parameters |',
        '|---|---:|---:|---:|---:|---:|---:|']
for s,sv in SOLVERS.items():
    v=sv['fit'];lines.append(f"| {SOLVER_NAMES[s]} | {v['selected_expert_C']} | {v['selected_gate_C']} | {v['selected_metadata_C']} | {v['gate_parameters']} | {v['expert_parameters']} | {v['pooled_parameters']} |")
lines+=['','The original pooled/length/TF-IDF heads are reused unchanged. '+
        'Each new head C uses a five-value grid. Expert C is selected from own-domain NLL, averaged over domains. '+
        'Gate C uses domain classification cross entropy, without correctness-label fitting. '+
        'All development candidates are in solvers.json. The known-domain route and the metadata controls receive official domain identity at inference; '+
        'the learned route receives only the prefill vector.','',
        '## Official generation and grading','',
        '| Solver | Domain | Questions | Official correct | Score, % | Unparsed official fallback | Length-limit endings | Generated tokens | Warm seconds |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
for s,sv in SOLVERS.items():
    for cat,g in sv['generation'].items():
        lines.append(f"| {SOLVER_NAMES[s]} | {cat} | {g['questions']} | {g['correct']} | {100*g['accuracy']:.2f} | {g['unparsed_random_fallback']} | {g['finish_reasons'].get('length',0)} | {g['generated_tokens']} | {g['seconds']:.1f} |")
lines+=['','All official scores are retained. The pinned author code and exact prompt-token checks are reused. '+
        'Both solvers have all predictions frozen before any new answer is generated. '+
        'The verification replays the official returned second-pass labels, including its random-extraction fallback.','',
        '## Separate cached subject-shift diagnostic','',
        'Previously studied biology/physics outcomes. This table is separate from the new question test. '+
        'Only the learned route and methods that do not require domain metadata are applied.','',
        '| Solver | Method | NLL | Subject-score MAE, pp |','|---|---|---:|---:|']
for s,sv in EV['cached_shift'].items():
    for kind,v in sv['methods'].items():lines.append(f"| {SOLVER_NAMES[s]} | {NAMES[kind]} | {v['nll']:.4f} | {v['score_mae_pp']:.2f} |")
lines+=['','## Integrity and storage','',
        f"{VERIFY['passed']}/{VERIFY['total']} artifact, overlap, chronology, scoring and checkpoint checks pass. "+
        'The exact original pooled/simple predictions reproduce on source records. '+
        'All new test stems differ from tracked reservations and prior official records. '+
        'Raw records, prompts, arrays, answers and weights stay on Modal; only aggregates, code and figures are exported.','']
(HERE/'RESULTS.md').write_text('\n'.join(lines))

checks={}
for key,(left,right) in PAIRS.items():
    for field,target in [('nll','nll_change'),('score_mae_pp','score_mae_change_pp')]:
        values=[sv['methods'][left][field]-sv['methods'][right][field] for sv in EV['solvers'].values()]
        checks[key+'/'+field]=bool(abs(np.mean(values)-EV['macro'][key][target])<1e-12)
if BASELINE:
    for kind in BASELINE['macro']:
        for field,target in [('nll','nll_change'),('score_mae_pp','score_mae_change_pp')]:
            values=[sv['methods']['pooled_linear'][field]-sv['methods'][kind][field] for sv in EV['solvers'].values()]
            checks['pooled_vs_'+kind+'/'+field]=bool(abs(np.mean(values)-BASELINE['macro'][kind][target])<1e-12)
checks['all_1200_new_outcomes']=sum(g['questions'] for s in SOLVERS.values() for g in s['generation'].values())==1200
checks['same_600_training_questions']=all(s['fit']['train_questions']==600 and s['fit']['expert_training_counts']==C['reuse_training'] for s in SOLVERS.values())
checks['all_methods_and_domains_reported']=all(set(s['methods'])==set(C['methods']) and all(set(m['categories'])==set(C['categories']) for m in s['methods'].values()) for s in EV['solvers'].values())
assert all(checks.values()),checks
(HERE/'aggregate_checks.json').write_text(json.dumps({'checks':checks,'passed':sum(checks.values()),'total':len(checks),'all_passed':True},indent=2)+'\n')
print(json.dumps({'tables':'RESULTS.md','figures':5 if BASELINE else 4,'aggregate_checks':len(checks)},indent=2))
