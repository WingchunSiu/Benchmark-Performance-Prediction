"""Publication-style figures from aggregate results only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
OUT = HERE/'figures'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'savefig.dpi':180,'pdf.fonttype':42})
BLUE='#2468AD'; ORANGE='#D66B27'; GREY='#454F59'


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',facecolor='white')
    plt.close(fig)


def design():
    fig,ax=plt.subplots(figsize=(11,4.0)); ax.set(xlim=(0,11),ylim=(0,4)); ax.axis('off')
    def box(x,y,w,h,text,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.12',
                                   facecolor=color,edgecolor='none',alpha=.12))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=11,color=GREY)
    box(.2,2.25,2.7,1.1,'Math-only labels\n600 math',BLUE)
    box(.2,.55,2.7,1.1,'Mixed labels\n200 math + 200 chemistry\n+ 200 engineering',ORANGE)
    box(4,1.35,2.35,1.15,'Same feature rule\nSame head + dev\nFreeze forecasts',GREY)
    box(7.65,1.35,2.9,1.15,'Held-out subjects\n256 biology + 256 physics\nOfficial outcomes',GREY)
    for start,end in [((3.05,2.8),(3.85,2.05)),((3.05,1.1),(3.85,1.8)),((6.5,1.95),(7.5,1.95))]:
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=16,lw=1.5,color=GREY))
    ax.text(.15,3.75,'Does broader label coverage improve predictions on unseen subjects?',fontsize=13,weight='bold')
    ax.text(5.5,.05,'Run separately for Qwen3-1.7B and Qwen3-8B; 600 training labels per recipe and solver.',ha='center',fontsize=10)
    save(fig,'study_design')


def results():
    data=json.loads((HERE/'evaluation.json').read_text()); checks={}
    methods=['final_logistic','length','tfidf','training_constant']
    labels=['Prompt features','Length/counts','TF-IDF','Train-rate constant']
    fig,axes=plt.subplots(1,2,figsize=(10.7,3.6),sharex=True,sharey=True)
    for ax,(solver,title) in zip(axes,[('qwen17','Qwen3-1.7B'),('qwen8','Qwen3-8B')]):
        rows=data['solvers'][solver]['coverage_comparison']; y=np.arange(4)
        for i,m in enumerate(methods):
            v=rows[m]; effect=v['mixed_minus_math_nll']; low,high=v['paired_95_ci']
            ax.errorbar(effect,i,xerr=[[effect-low],[high-effect]],fmt='o',capsize=4,
                        color=BLUE if i==0 else GREY,ms=7 if i==0 else 5)
            raw=data['solvers'][solver]['methods']
            checks[solver+'/'+m+'/delta']=abs(effect-(raw['mixed__'+m]['overall']['nll']-raw['math_only__'+m]['overall']['nll']))<1e-10
        ax.axvline(0,color=GREY,lw=1,ls='--'); ax.set_yticks(y,labels)
        ax.set_title(title); ax.set_xlabel('Mixed − math-only test NLL\n← mixed improves'); ax.grid(axis='x',alpha=.15)
    axes[0].invert_yaxis()
    fig.suptitle('Effect of broader training labels at the same label budget',fontsize=13,y=1.02)
    fig.text(.5,-.06,'512 held-out questions per solver; paired 95% question-bootstrap intervals. Fixed fitted heads.',ha='center',fontsize=9)
    fig.tight_layout(); save(fig,'coverage_effect')

    fig,axes=plt.subplots(1,2,figsize=(10.7,3.8),sharey=True)
    for ax,(solver,title) in zip(axes,[('qwen17','Qwen3-1.7B'),('qwen8','Qwen3-8B')]):
        rows=data['solvers'][solver]['methods']; cats=['biology','physics']; x=np.arange(2)
        obs=[100*rows['math_only__final_logistic']['categories'][c]['observed'] for c in cats]
        ax.bar(x-.25,obs,.24,label='Official score',color=GREY,alpha=.8)
        for shift,recipe,color,label in [(0,'math_only',BLUE,'Math-only forecast'),(.25,'mixed',ORANGE,'Mixed forecast')]:
            vals=[100*rows[recipe+'__final_logistic']['categories'][c]['predicted'] for c in cats]
            ax.bar(x+shift,vals,.24,label=label,color=color,alpha=.9)
            for xx,v in zip(x+shift,vals): ax.text(xx,v+1.2,f'{v:.1f}',ha='center',fontsize=9)
        for xx,v in zip(x-.25,obs): ax.text(xx,v+1.2,f'{v:.1f}',ha='center',fontsize=9)
        ax.set_xticks(x,['Biology\n(n=256)','Physics\n(n=256)']); ax.set_title(title); ax.set_ylim(0,103)
        ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
        for key,val in rows.items():
            checks[solver+'/'+key+'/mean'] = abs(val['overall']['predicted']-np.mean([v['predicted'] for v in val['categories'].values()]))<1e-10
            checks[solver+'/'+key+'/mae'] = abs(val['macro_score_mae_pp']-np.mean([abs(v['bias_pp']) for v in val['categories'].values()]))<1e-10
    axes[0].set_ylabel('Score / predicted score (%)')
    handles,legend_labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='lower center',bbox_to_anchor=(.5,-.06),ncol=3,fontsize=9,frameon=False)
    fig.suptitle('Do question-level forecasts recover held-out subject scores?',fontsize=13,y=1.02)
    fig.tight_layout(); save(fig,'score_forecasts')

    fig,axes=plt.subplots(1,2,figsize=(9,4),sharex=True,sharey=True)
    for ax,(solver,title) in zip(axes,[('qwen17','Qwen3-1.7B'),('qwen8','Qwen3-8B')]):
        for recipe,color,label in [('math_only',BLUE,'Math-only'),('mixed',ORANGE,'Mixed')]:
            bins=data['solvers'][solver]['methods'][recipe+'__final_logistic']['reliability']
            px=np.array([b['predicted'] for b in bins]); py=np.array([b['observed'] for b in bins]); nn=np.array([b['n'] for b in bins])
            # Wilson intervals for observed binary success within each forecast bin.
            center=(py+1.96**2/(2*nn))/(1+1.96**2/nn)
            radius=1.96*np.sqrt(py*(1-py)/nn+1.96**2/(4*nn**2))/(1+1.96**2/nn)
            ax.plot(px,py,color=color,lw=1,alpha=.7)
            ax.errorbar(px,py,yerr=[np.maximum(0,py-(center-radius)),np.maximum(0,center+radius-py)],fmt='none',color=color,alpha=.5,capsize=2)
            ax.scatter(px,py,s=10+nn*.35,color=color,label=label,zorder=3)
        ax.plot([0,1],[0,1],ls='--',color=GREY,lw=1); ax.set_title(title)
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Predicted success'); ax.grid(alpha=.15)
    axes[0].set_ylabel('Observed success'); axes[1].legend(frameon=False,loc='upper left')
    fig.suptitle('Calibration on held-out biology and physics',fontsize=13)
    fig.text(.5,-.02,'Point area reflects bin count; bars are pointwise 95% Wilson intervals (0.1-wide forecast bins).',ha='center',fontsize=9)
    fig.tight_layout(); save(fig,'reliability')

    fig,ax=plt.subplots(figsize=(9,3.9)); categories=['math','chemistry','engineering','biology','physics']; x=np.arange(5)
    for offset,solver,color,label in [(-.09,'qwen17',BLUE,'Qwen3-1.7B'),(.09,'qwen8',ORANGE,'Qwen3-8B')]:
        values=data['solvers'][solver]['official_generation']; rate=np.array([values[c]['accuracy'] for c in categories])
        nn=np.array([values[c]['questions'] for c in categories])
        center=(rate+1.96**2/(2*nn))/(1+1.96**2/nn)
        radius=1.96*np.sqrt(rate*(1-rate)/nn+1.96**2/(4*nn**2))/(1+1.96**2/nn)
        ax.errorbar(x+offset,100*rate,yerr=100*np.array([rate-(center-radius),center+radius-rate]),
                    fmt='o',capsize=4,ms=6,color=color,label=label)
    ax.axvline(2.5,color=GREY,ls=':',alpha=.7)
    ax.set_xticks(x,[f'{c.capitalize()}\n(n={data["solvers"]["qwen17"]["official_generation"][c]["questions"]})' for c in categories])
    ax.set(ylabel='Official success (%)',ylim=(0,100),title='Success varies by subject and solver size')
    ax.text(1,4,'Predictor train/dev subjects',ha='center',fontsize=9,color=GREY)
    ax.text(3.5,4,'Held-out subjects',ha='center',fontsize=9,color=GREY)
    ax.grid(axis='y',alpha=.15); ax.legend(frameon=False,loc='lower left')
    fig.text(.5,-.01,'Fixed MMLU-Pro subsets under the author local CoT protocol; 95% Wilson intervals.',ha='center',fontsize=9)
    fig.tight_layout(); save(fig,'solver_success')
    checks={k:bool(v) for k,v in checks.items()}
    result={'checks':checks,'passed':sum(checks.values()),'total':len(checks),'all_passed':all(checks.values())}
    (HERE/'aggregate_checks.json').write_text(json.dumps(result,indent=2)+'\n'); assert result['all_passed']


if __name__=='__main__':
    design()
    if (HERE/'evaluation.json').exists(): results()
