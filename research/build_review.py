"""Macro review from saved aggregates only. No fitting, rollout or label changes."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
EXP=PROJECT/'experiments'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


rows=[]
public=read(EXP/'history/public_outcomes/latest_metrics.json')['strata']['all']['methods']
simple=['constant','tfidf','domain_prior','subject_prior']
best=min(simple,key=lambda k:public[k]['nll'])
rows.append({'id':'historical_public','label':'Historical public MMLU + TriviaQA',
    'protocol':'Historical public acceptance labels; familiar-source held-out questions',
    'head':'frozen','nll':public['frozen']['nll'],'baseline_nll':public[best]['nll'],
    'baseline_nll_method':best,'score_mae_pp':None,'baseline_score_mae_pp':None,
    'source':'experiments/history/public_outcomes/latest_metrics.json'})

old=read(EXP/'controlled_math/four_group_eval/evaluate.json')['metrics']
simple=['training_constant','length','tfidf']
best=min(simple,key=lambda k:old[k]['equal_group_nll'])
best_score=min(simple,key=lambda k:old[k]['equal_group_mean_absolute_forecast_error'])
rows.append({'id':'historical_fixed800','label':'Historical fixed 8B: four-group suite',
    'protocol':'Archived custom generation/scoring protocol; fixed head and new questions',
    'head':'final_logistic','nll':old['final_logistic']['equal_group_nll'],
    'baseline_nll':old[best]['equal_group_nll'],'baseline_nll_method':best,
    'score_mae_pp':100*old['final_logistic']['equal_group_mean_absolute_forecast_error'],
    'baseline_score_mae_pp':100*old[best_score]['equal_group_mean_absolute_forecast_error'],
    'baseline_score_method':best_score,'source':'experiments/controlled_math/four_group_eval/evaluate.json'})

swe=(EXP/'history/swe_prediction/RESULTS.md').read_text()
section=swe.split('## New tasks, 40 training tasks per fold')[1].split('## Learning curve')[0]
table={}
for line in section.splitlines():
    if line.startswith('|'):
        parts=[s.strip() for s in line.strip('|').split('|')]
        if len(parts)==7:
            try:table[parts[0]]=float(parts[4])
            except ValueError:pass
simple=['Training-rate constant','Prompt-length features','Question-text TF-IDF','Repository-rate baseline']
best=min(simple,key=table.get)
rows.append({'id':'swe_new_task','label':'Historical SWE: new-task CV (50 tasks)',
    'protocol':'Historical public agent outcomes; task-fold validation; distinct task target',
    'head':'Final layer 32 linear head','nll':table['Final layer 32 linear head'],
    'baseline_nll':table[best],'baseline_nll_method':best,
    'score_mae_pp':None,'baseline_score_mae_pp':None,
    'source':'experiments/history/swe_prediction/RESULTS.md'})

official=read(EXP/'coverage_readouts/official_coverage/evaluation.json')
for solver,short in [('qwen17','1.7B'),('qwen8','8B')]:
    methods=official['solvers'][solver]['methods']
    for recipe,label in [('math_only','math-only'),('mixed','mixed')]:
        head=methods[recipe+'__final_logistic']
        simple=[recipe+'__'+k for k in ['training_constant','length','tfidf']]
        best=min(simple,key=lambda k:methods[k]['overall']['nll'])
        best_score=min(simple,key=lambda k:methods[k]['macro_score_mae_pp'])
        rows.append({'id':solver+'_'+recipe,'label':f'Official MMLU-Pro: {short} / {label}',
            'protocol':'Pinned author protocol; predeclared biology/physics subsets',
            'head':recipe+'__final_logistic','nll':head['overall']['nll'],
            'baseline_nll':methods[best]['overall']['nll'],'baseline_nll_method':best,
            'score_mae_pp':head['macro_score_mae_pp'],
            'baseline_score_mae_pp':methods[best_score]['macro_score_mae_pp'],
            'baseline_score_method':best_score,
            'source':'experiments/coverage_readouts/official_coverage/evaluation.json'})

for r in rows:
    r['nll_reduction_percent']=100*(r['baseline_nll']-r['nll'])/r['baseline_nll']
    r['score_mae_reduction_pp']=(r['baseline_score_mae_pp']-r['score_mae_pp']) if r['score_mae_pp'] is not None else None

checks={
    'all_official_cells_included':len([r for r in rows if r['id'].startswith('qwen')])==4,
    'historical_positive_and_negative_settings_included':rows[0]['nll']<rows[0]['baseline_nll'] and rows[2]['nll']>rows[2]['baseline_nll'],
    'old_suite_uses_stronger_than_constant_baseline':rows[1]['baseline_nll_method']=='length',
    'official_nll_point_wins':sum(r['nll']<r['baseline_nll'] for r in rows[3:])==3,
    'official_score_point_wins':sum(r['score_mae_pp']<r['baseline_score_mae_pp'] for r in rows[3:])==1,
    'source_paths_exist':all((PROJECT/r['source']).exists() for r in rows),
    'finite_metrics':all(np.isfinite(r['nll']) and np.isfinite(r['baseline_nll']) for r in rows)
}
assert all(checks.values())
result={'purpose':'Descriptive audit of existing evidence; no new performance test',
    'baseline_rule':'Best observed simple baseline per row and metric, a retrospective comparison envelope, not a deployed selector',
    'interpretation':'Point comparisons only. Distinct protocols and reused data are not pooled. Recipes share test outcomes.',
    'rows':rows,'checks':{k:bool(v) for k,v in checks.items()},
    'sources_sha256':{r['source']:sha(PROJECT/r['source']) for r in rows}}
(HERE/'evidence.json').write_text(json.dumps(result,indent=2)+'\n')

lines=['# Descriptive baseline comparison','',result['baseline_rule']+'.',
    'Within each row the predictor and baselines use the same labels and test membership. '+result['interpretation'],
    '', '| Setting | Head NLL | Best simple NLL | Head score MAE (pp) | Best simple score MAE (pp) |',
    '|---|---:|---:|---:|---:|']
for r in rows:
    s=f"{r['score_mae_pp']:.2f}" if r['score_mae_pp'] is not None else '—'
    b=f"{r['baseline_score_mae_pp']:.2f}" if r['baseline_score_mae_pp'] is not None else '—'
    lines.append(f"| {r['label']} | {r['nll']:.4f} | {r['baseline_nll']:.4f} | {s} | {b} |")
lines+=['','The historical public and SWE rows do not report the same macro subject-score MAE metric. '+
        'SWE per-task frequency MAE is a different target and is not substituted for it.',
        '', '## Sources','']
for r in rows:
    lines.append(f"- {r['label']}: [{r['source']}](../{r['source']}); NLL comparator: {r['baseline_nll_method']}.")
(HERE/'evidence_table.md').write_text('\n'.join(lines)+'\n')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':180})
fig,axes=plt.subplots(1,2,figsize=(13,5.5),sharey=True,gridspec_kw={'width_ratios':[1,1]})
ys=np.arange(len(rows))
for i,r in enumerate(rows):
    color='#267A69' if r['nll_reduction_percent']>0 else '#BC5D3A'
    axes[0].barh(i,r['nll_reduction_percent'],height=.5,color=color)
    v=r['nll_reduction_percent'];axes[0].text(v+(0.45 if v>=0 else -.45),i,f'{v:+.1f}%',va='center',ha='left' if v>=0 else 'right',fontsize=9)
    v=r['score_mae_reduction_pp']
    if v is None:axes[1].text(.2,i,'Metric not reported here',va='center',fontsize=9,color='#69717A')
    else:
        axes[1].barh(i,v,height=.5,color='#267A69' if v>0 else '#BC5D3A')
        axes[1].text(v+(.14 if v>=0 else -.14),i,f'{v:+.2f}',va='center',ha='left' if v>=0 else 'right',fontsize=9)
for ax in axes:
    ax.axvline(0,color='#4B5560',lw=1);ax.axhline(2.5,color='#4B5560',lw=1,ls=':');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
axes[0].set_yticks(ys,[r['label'] for r in rows]);axes[0].invert_yaxis()
axes[0].set(xlim=(-14,19),xlabel='NLL reduction versus best simple baseline (%)',title='Question-outcome probability loss')
axes[1].set(xlim=(-5,6),xlabel='Score MAE reduction versus best simple baseline (pp)',title='Mean absolute subject-score error')
fig.suptitle('Frozen representations: value and limits relative to simple baselines',fontsize=14,y=1.0)
fig.text(.5,-.025,'Positive is better. Point estimates from separate studies; no pooled result or independent-replication count.\nHistorical rows use their recorded custom/public targets. Bottom four rows retain every official-protocol recipe.',ha='center',fontsize=9)
fig.tight_layout();out=HERE/'figures';out.mkdir(exist_ok=True)
for ext in ['png','pdf']:fig.savefig(out/f'baseline_overview.{ext}',bbox_inches='tight',facecolor='white')
print(json.dumps({'checks':checks,'official_point_wins':{'nll':'3/4','score_mae':'1/4'},
    'historical_fixed800_nll_reduction_percent':rows[1]['nll_reduction_percent']},indent=2))
