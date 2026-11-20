"""Local report and scientific figures from aggregate exports only."""
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R=Path(__file__).resolve().parent
def read(n):return json.loads((R/n).read_text())
E=read('evaluate.json');F=read('fit_readers.json');L=read('fit_linear.json');X=read('extract.json');V=read('verify.json');K=read('lock.json')
OUT=R/'figures';OUT.mkdir(exist_ok=True)
NAMES={'cached_linear':'Last-token linear','semantic_linear':'Semantic encoder','hybrid_linear':'Combined encoders',
       'last_reader':'Last-token MLP','mean_reader':'Mean token reader','attention_reader':'Attention reader',
       'domain_constant':'Domain rate','global_constant':'Global rate','length':'Length/counts','tfidf':'TF-IDF','fresh_linear':'Re-extracted linear','dev_selected':'Dev-selected'}
COLORS={'cached_linear':'#4D4D4D','semantic_linear':'#42949E','hybrid_linear':'#9A4D8E',
        'last_reader':'#767676','mean_reader':'#B58335','attention_reader':'#0F4D92'}
METHODS=list(COLORS)
plt.rcParams.update({'font.family':['Arial','Helvetica','DejaVu Sans'],'font.size':9,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,
                     'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':300})
exports=[]
def save(fig,name):
    for ext in ['png','pdf','svg']:
        p=OUT/f'{name}.{ext}';fig.savefig(p,bbox_inches='tight',facecolor='white');exports.append(str(p.relative_to(R)))
    plt.close(fig)

fresh=E['suites']['fresh_all'];fig,axes=plt.subplots(2,2,figsize=(9.4,7.1),layout='constrained')
contrasts=[('semantic_vs_cached','Semantic − last linear'),('hybrid_vs_cached','Combined − last linear'),
           ('attention_vs_last','Attention − last MLP'),('attention_vs_mean','Attention − mean reader')]
ax=axes[0,0]
for i,(key,label) in enumerate(contrasts):
    v=fresh['comparisons'][key]['nll'];lo,hi=v['ci95']
    ax.hlines(i,lo,hi,color='#0F4D92',lw=1.8);ax.plot(v['change'],i,'o',color='#0F4D92',ms=5)
ax.axvline(0,color='#999',ls='--',lw=.8);ax.set(yticks=range(4),yticklabels=[x[1] for x in contrasts],
    xlabel='NLL difference (negative favors first method)',title='a  Predeclared contrasts on 660 new questions')
ax.invert_yaxis();ax.grid(axis='x',alpha=.12)
ax=axes[0,1]
for name in METHODS:
    v=fresh['methods'][name];ax.scatter(v['nll'],v['score_mae_pp'],color=COLORS[name],s=32,label=NAMES[name])
ax.set(xlabel='Equal-subject NLL ↓',ylabel='Subject-score MAE (pp) ↓',title='b  Question forecasts and score forecasts')
ax.legend(fontsize=7.5,loc='best');ax.grid(alpha=.12)
ax=axes[1,0]
keys=['fresh_covered','fresh_shift','cached_covered','cached_shift'];xx=np.arange(len(keys))
for name in ['semantic_linear','hybrid_linear','attention_reader']:
    ax.plot(xx,[E['suites'][s]['methods'][name]['nll']-E['suites'][s]['methods']['cached_linear']['nll'] for s in keys],'o-',ms=4,lw=1.2,label=NAMES[name],color=COLORS[name])
ax.axhline(0,color='#777',ls='--',lw=.8)
ax.set(xticks=xx,xticklabels=['Fresh\ncovered (100)','Fresh\nshift (560)','Cached\ncovered (600)','Cached\nshift (512)'],
       ylabel='ΔNLL versus last-token linear ↓',title='c  Gains and losses across the four suites')
ax.axvline(1.5,color='#ccc',ls=':',lw=1);ax.grid(axis='y',alpha=.12)
ax=axes[1,1]
costs={'cached_linear':X['solver']['benchmark_ms_per_question'],
       'semantic_linear':X['semantic']['benchmark_ms_per_question'],
       'hybrid_linear':X['solver']['benchmark_ms_per_question']+X['semantic']['benchmark_ms_per_question']}
for name in ['cached_linear','semantic_linear','hybrid_linear']:
    ax.scatter(costs[name],fresh['methods'][name]['nll'],color=COLORS[name],s=45,label=NAMES[name])
    ax.annotate(NAMES[name],(costs[name],fresh['methods'][name]['nll']),xytext=(0,8),textcoords='offset points',ha='center',fontsize=7.5)
ax.margins(x=.3,y=.3);ax.set(xlabel='Warm encoder component (ms/question) ↓',ylabel='Fresh equal-subject NLL ↓',
       title='d  Same 64 prompts, A100, batch size 8');ax.grid(alpha=.12)
fig.suptitle('What should a zero-generation outcome predictor observe?',fontsize=13)
fig.get_layout_engine().set(h_pad=.14,w_pad=.15)
save(fig,'information_channels')

fig,axes=plt.subplots(1,2,figsize=(9.3,3.6),layout='constrained')
reader_contrasts=[('selected_vs_cached','Last-token MLP − linear'),
                  ('mean_vs_cached','Mean reader − linear'),
                  ('attention_vs_cached','Attention reader − linear'),
                  ('attention_vs_mean','Attention reader − mean')]
ax=axes[0]
for i,(key,label) in enumerate(reader_contrasts):
    v=fresh['comparisons'][key]['nll'];lo,hi=v['ci95']
    ax.hlines(i,lo,hi,color='#0F4D92',lw=1.6)
    ax.plot(v['change'],i,'o',color='#0F4D92',ms=5)
ax.axvline(0,color='#777',ls='--',lw=.8)
ax.set(yticks=range(len(reader_contrasts)),yticklabels=[v[1] for v in reader_contrasts],
       xlabel='ΔNLL (negative favors first method)',title='a  Paired question-bootstrap 95% intervals')
ax.invert_yaxis();ax.grid(axis='x',alpha=.12)
ax=axes[1]
for j,seed in enumerate([467,468,469]):
    yy=[E['seed_results'][f'{mode}_seed{seed}']['fresh_all']['nll'] for mode in ['last','mean','attention']]
    ax.plot(np.arange(3)+(j-1)*.08,yy,'o',ms=5,label=f'Seed {seed}',color=['#4292C6','#55A868','#9E77B5'][j])
for i,mode in enumerate(['last','mean','attention']):
    ax.plot(i,fresh['methods'][mode+'_reader']['nll'],'D',color='#222',ms=5,label='Probability ensemble' if i==0 else None)
ax.axhline(fresh['methods']['cached_linear']['nll'],color='#777',ls='--',lw=.9,label='Last-token linear')
ax.set(xticks=range(3),xticklabels=['Last-token\nMLP','Mean\nreader','Attention\nreader'],
       ylabel='Fresh equal-subject NLL ↓',title='b  All fixed training seeds and ensembles')
ax.legend(fontsize=7,loc='upper right');ax.margins(x=.25,y=.2);ax.grid(axis='y',alpha=.12)
fig.suptitle('Token readers: small average differences, larger seed variation',fontsize=12)
save(fig,'reader_comparison')

subjects=list(fresh['methods']['cached_linear']['subjects']);base=fresh['methods']['cached_linear']['subjects']
bias=np.array([[fresh['methods'][name]['subjects'][cat]['bias_pp'] for cat in subjects] for name in METHODS])
delta=np.array([[fresh['methods'][name]['subjects'][cat]['nll']-base[cat]['nll'] for cat in subjects] for name in METHODS])
fig,axes=plt.subplots(2,1,figsize=(10.2,6.5),layout='constrained')
for ax,a,title,label in [(axes[0],bias,'a  Predicted minus official subject score','Bias (pp)'),
                         (axes[1],delta,'b  Probability loss relative to last-token linear','ΔNLL')]:
    lim=max(float(abs(a).max()),1e-5);im=ax.imshow(a,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):ax.text(j,i,f'{a[i,j]:+.1f}' if label=='Bias (pp)' else f'{a[i,j]:+.3f}',ha='center',va='center',fontsize=8,color='white' if abs(a[i,j])>.65*lim else '#222')
    ax.set(yticks=range(len(METHODS)),yticklabels=[NAMES[n] for n in METHODS],
           xticks=range(len(subjects)),xticklabels=[s.replace('computer science','Computer\nscience').capitalize()+f"\n(n={base[s]['n']})" for s in subjects],title=title)
    fig.colorbar(im,ax=ax,fraction=.025,pad=.02,label=label)
fig.suptitle('All eight new subjects; no subject-specific method selection',fontsize=12)
save(fig,'subject_errors')

fig,axes=plt.subplots(1,3,figsize=(10.3,3.2),sharey=True,layout='constrained')
for mode,ax in zip(['last','mean','attention'],axes):
    v=F['selected'][mode]
    for i,entry in enumerate(v['seeds']):
        trace=entry['trace'];line,=ax.plot([t['epoch'] for t in trace],[t['dev_nll'] for t in trace],lw=1,alpha=.85,label=f"Seed {entry['seed']}")
        selected=entry['selected_epoch'];ax.plot(selected,entry['dev_nll'],'o',ms=4,color=line.get_color())
    ax.axhline(L['dev_nll']['cached_linear'],ls='--',color='#777',lw=.8)
    ax.set(title=f'{NAMES[mode+"_reader"]}\nDecay {v["weight_decay"]}',xlabel='Training epoch',ylabel='Development NLL' if mode=='last' else '')
    ax.grid(alpha=.12)
axes[0].legend(fontsize=7);fig.suptitle('Development-selected checkpoints; all three training seeds',fontsize=12)
save(fig,'development_selection')

fig,ax=plt.subplots(figsize=(9.2,3.3));ax.set(xlim=(0,10),ylim=(0,3.5));ax.axis('off')
def box(x,y,w,text,color):
    p=FancyBboxPatch((x,y),w,.58,boxstyle='round,pad=0.05',fc='white',ec=color,lw=1.3);ax.add_patch(p)
    ax.text(x+w/2,y+.29,text,ha='center',va='center',fontsize=8.5,color='#222')
def arrow(x,y,xx,yy,color='#888'):
    ax.annotate('',xy=(xx,yy),xytext=(x,y),arrowprops={'arrowstyle':'->','color':color,'lw':1})
box(.1,1.45,1.45,'Exact official\nprompt','#4D4D4D')
box(2.2,2.45,2.0,'Frozen 1.7B\nsolver prefill','#0F4D92')
box(2.2,.45,2.0,'Frozen 0.6B\nsemantic encoder','#42949E')
box(5.,2.65,2.2,'Last vector → linear','#4D4D4D')
box(5.,1.65,2.2,'All target tokens\n→ small reader','#0F4D92')
box(5.,.45,2.2,'Semantic vector\n→ linear','#42949E')
box(8.,1.45,1.8,'Success probability\n→ mean score','#4D4D4D')
arrow(1.55,1.9,2.15,2.7);arrow(1.55,1.6,2.15,.75)
arrow(4.25,2.8,4.95,2.9);arrow(4.25,2.6,4.95,1.95);arrow(4.25,.74,4.95,.74)
for y in [2.94,1.94,.74]:arrow(7.25,y,7.95,1.75)
ax.text(5.,.02,'Same 2,100 official training outcomes. Zero generated answer tokens at prediction.',ha='center',fontsize=9)
save(fig,'method_diagram')

lines=['# Information-channel experiment results','',
       'Qwen3-1.7B, unchanged official MMLU-Pro protocol. Fresh category subsets; equal subject weights.',
       f"Development selected **{NAMES[K['selected']]}** before fresh outcomes were generated.",'',
       '## All methods and suites','',
       '| Suite | Method | NLL ↓ | Score MAE (pp) ↓ | Brier ↓ | Within-subject AUROC ↑ |',
       '|---|---|---:|---:|---:|---:|']
for suite,v in E['suites'].items():
    for name,m in v['methods'].items():
        lines.append(f"| {suite} | {NAMES.get(name,name)} | {m['nll']:.5f} | {m['score_mae_pp']:.3f} | {m['brier']:.5f} | {m['macro_auroc']:.4f} |")
lines+=['','## Fresh paired comparisons','','| Contrast | ΔNLL [95% CI] | Δscore MAE (pp) [95% CI] |','|---|---:|---:|']
for key,v in fresh['comparisons'].items():
    vals=[]
    for measure in ['nll','score_mae_pp']:
        a=v[measure];vals.append(f"{a['change']:+.5f} [{a['ci95'][0]:+.5f}, {a['ci95'][1]:+.5f}]")
    lines.append(f"| {key} | {' | '.join(vals)} |")
lines+=['','Intervals resample questions within each named subject, conditional on fitted heads. They do not include full training or research-selection uncertainty.',
        '','## Development and compute','','| Method | Dev NLL | Parameters per neural head |','|---|---:|---:|']
for name in METHODS:
    score=L['dev_nll'].get(name,F['selected'].get(name.replace('_reader',''),{}).get('ensemble_dev_nll'))
    lines.append(f"| {NAMES[name]} | {score:.5f} | {F['parameters'].get(name,'—')} |")
lines+=['',f"Encoder component timings: solver {X['solver']['benchmark_ms_per_question']:.3f} ms/question; semantic {X['semantic']['benchmark_ms_per_question']:.3f} ms/question. Same 64 prompts, warm A100, batch size 8. Loading, tokenization, network and transfers are excluded. Combined cost sums both encoder components.",
        '',f"All {V['passed']}/{V['total']} remote integrity checks passed.",
        '','Raw questions, responses, features and weights remain on Modal. No predictor sees the target question\'s reference answer or generated answer; official few-shot demonstrations remain in the prompt.']
(R/'RESULTS.md').write_text('\n'.join(lines)+'\n')
checks={'all_remote_checks':V['all_passed'],'fresh_n_660':fresh['methods']['cached_linear']['n']==660,
        'fresh_eight_subjects':len(subjects)==8,'seed_count_three':all(len(v['seeds'])==3 for v in F['selected'].values()),
        'all_exports_nonempty':all((R/p).stat().st_size>1000 for p in exports),
        'same_latency_question_ids':X['solver']['benchmark_ids_sha256']==X['semantic']['benchmark_ids_sha256']}
assert all(checks.values()),checks
(R/'local_verification.json').write_text(json.dumps({'checks':checks,'all_passed':True,'exports':exports,
    'aggregate_sha256':{n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['evaluate.json','fit_readers.json','fit_linear.json','extract.json','verify.json','lock.json']}},indent=2)+'\n')
print(json.dumps({'checks':checks,'figures':len(exports)}))
