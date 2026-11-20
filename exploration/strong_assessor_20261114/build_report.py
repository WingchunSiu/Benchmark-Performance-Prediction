"""Render aggregate-only pilot results; never load raw prompts or predictions."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parent
E=json.loads((R/'evaluate.json').read_text());I=json.loads((R/'infer.json').read_text())
OUT=R/'figures';OUT.mkdir(exist_ok=True)
names={'cached_linear':'Solver-state linear','global_constant':'Global rate','domain_constant':'Domain rate',
       'tfidf':'TF-IDF','direct':'Strong LLM: direct','history':'Strong LLM: with history'}
colors={'cached_linear':'#4D4D4D','direct':'#0F4D92','history':'#42949E'}
plt.rcParams.update({'font.family':['Arial','Helvetica','DejaVu Sans'],'font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.linewidth':.9,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none'})
exports=[]
def save(fig,name):
    for ext in ['png','pdf','svg']:
        p=OUT/f'{name}.{ext}';fig.savefig(p,dpi=300,bbox_inches='tight',facecolor='white');exports.append(str(p.relative_to(R)))
    plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(11.3,3.6),layout='constrained')
contrast=[('direct_vs_cached_linear','Direct − linear'),('history_vs_cached_linear','History − linear'),('history_vs_direct','History − direct')]
for ax,measure,title in zip(axes[:2],['nll','score_mae_pp'],['a  Probability forecast loss','b  Subject-score error']):
    for i,(key,label) in enumerate(contrast):
        v=E['comparisons'][key][measure];ax.hlines(i,*v['ci95'],color='#0F4D92',lw=1.8);ax.plot(v['change'],i,'o',color='#0F4D92',ms=5)
    ax.axvline(0,color='#888',ls='--',lw=.8);ax.invert_yaxis();ax.grid(axis='x',alpha=.12)
    ax.set(yticks=range(3),yticklabels=[x[1] for x in contrast],title=title,
           xlabel='ΔNLL ↓' if measure=='nll' else 'ΔMAE (percentage points) ↓')
ax=axes[2]
for method,color in colors.items():
    v=E['methods'][method];ax.scatter(v['macro_auroc'],v['nll'],s=45,c=color,label=names[method])
ax.set(xlabel='Within-subject AUROC ↑',ylabel='Equal-subject NLL ↓',title='c  Ranking and probability accuracy');ax.legend(fontsize=8,loc='upper left');ax.grid(alpha=.12)
fig.suptitle('GPT-6.1 Sol (high): direct forecasting and training-history context',fontsize=12)
fig.supxlabel('Retrospective pilot · 8 subjects × 10 questions · paired question-bootstrap 95% intervals',fontsize=9)
save(fig,'assessor_comparison')

subjects=list(E['methods']['cached_linear']['subjects']);xx=np.arange(len(subjects))
fig,ax=plt.subplots(figsize=(10.8,4.0),layout='constrained')
actual=[100*E['methods']['cached_linear']['subjects'][s]['observed'] for s in subjects]
ax.scatter(xx,actual,color='#111',marker='x',s=65,lw=1.8,label='Official observed score',zorder=4)
for j,(method,color) in enumerate(colors.items()):
    yy=[100*E['methods'][method]['subjects'][s]['predicted'] for s in subjects]
    offset=(j-1)*.13;ax.scatter(xx+offset,yy,s=35,c=color,label=names[method],zorder=3)
    ax.vlines(xx+offset,np.minimum(actual,yy),np.maximum(actual,yy),color=color,lw=.8,alpha=.5)
ax.set(xticks=xx,xticklabels=[s.replace('computer science','Computer\nscience').capitalize() for s in subjects],
       ylim=(-3,103),ylabel='Success rate (%)',title='Subject forecasts: 10 questions per subject in this diagnostic pilot')
ax.grid(axis='y',alpha=.15);ax.legend(ncol=2,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.16))
save(fig,'subject_scores')

lines=['# Strong assessor: complete pilot results','',E['scope'],'',
       '| Method | NLL ↓ | Score MAE (pp) ↓ | Brier ↓ | Within-subject AUROC ↑ |','|---|---:|---:|---:|---:|']
for name,v in E['methods'].items():lines.append(f"| {names[name]} | {v['nll']:.5f} | {v['score_mae_pp']:.2f} | {v['brier']:.5f} | {v['macro_auroc']:.4f} |")
lines+=['','## Paired comparisons','','| Comparison | ΔNLL [95% CI] | Δscore MAE (pp) [95% CI] |','|---|---:|---:|']
for key,v in E['comparisons'].items():
    values=[f"{v[k]['change']:+.5f} [{v[k]['ci95'][0]:+.5f}, {v[k]['ci95'][1]:+.5f}]" for k in ['nll','score_mae_pp']]
    lines.append(f"| {key} | {' | '.join(values)} |")
lines+=['',E['uncertainty'],'','## API usage','','| Condition | Estimated USD | Mean request seconds | Mean output tokens | Mean reasoning tokens | Fallbacks |','|---|---:|---:|---:|---:|---:|']
for name,v in E['cost'].items():lines.append(f"| {names[name]} | {v['estimated_usd_uncached']:.3f} | {v['mean_latency_seconds']:.2f} | {v['mean_output_tokens']:.1f} | {v['mean_reasoning_tokens']:.1f} | {v['fallbacks']} |")
lines+=['','Costs conservatively charge all input at uncached standard rates. They are API usage estimates, not an invoice; request times include network/service latency.',
        '',f"All {len(E['checks'])} integrity checks pass. No new official solver response or changed grade.",'',
        'Raw requests/responses and per-question arrays remain on Modal. Local figures use subject aggregates only.']
(R/'RESULTS.md').write_text('\n'.join(lines)+'\n')
assert all(E['checks'].values())
assert E['methods']['cached_linear']['n']==80
assert I['summary']['requests']==160
assert all((R/f).stat().st_size>1000 for f in exports)
(R/'report_verification.json').write_text(json.dumps({'all_passed':True,'figures':exports,'questions':80,'requests':160},indent=2)+'\n')
print(json.dumps({'all_passed':True,'exports':len(exports)}))
