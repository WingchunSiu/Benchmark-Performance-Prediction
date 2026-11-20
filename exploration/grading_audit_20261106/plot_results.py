"""Scientific figures from aggregate JSON only; raw arrays remain on Modal."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
FIG = HERE / 'figures'
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'svg.fonttype': 'none'})
BLUE, ORANGE, GRAY = '#245C85', '#C96529', '#687480'


def read(name):
    return json.loads((HERE/name).read_text())


def save(fig, name):
    fig.savefig(FIG/(name+'.png'), dpi=210, bbox_inches='tight', facecolor='white')
    fig.savefig(FIG/(name+'.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def grading():
    data, selection = read('audit.json'), read('selection.json')
    fig, axes = plt.subplots(1,3,figsize=(12.4,3.8),layout='constrained')
    labels, keys = ['Training', 'Dev familiar', 'Dev geometry'], ['train','dev_id','dev_ood']
    values = [data['cohorts'][g]['changed_answers'] for g in keys]
    ax = axes[0]
    ax.bar(labels,values,color=[GRAY,BLUE,ORANGE],width=.58)
    for i,(g,v) in enumerate(zip(keys,values)):
        ax.text(i,v+.15,f"{v} / {data['cohorts'][g]['answers']:,}",ha='center',fontsize=10)
    ax.set_ylim(0,8); ax.set_ylabel('Answer labels changed'); ax.set_title('A. Two bounded format checks')
    ax.set_yticks(range(0,9,2)); ax.tick_params(axis='x',labelsize=9)
    ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
    for ax,key,title in zip(axes[1:], ['all_data','all_data_final'], ['B. Layer-24 head','C. Final-layer head']):
        m=selection['methods'][key]; trials=m['trials']; c=[r['C'] for r in trials]
        ax.plot(c,[r['original_development_nll'] for r in trials],'o-',color=BLUE,label='Original labels')
        ax.plot(c,[r['candidate_development_nll'] for r in trials],'s--',color=ORANGE,label='Candidate correction')
        ax.axvline(m['original_selected_C'],color=GRAY,alpha=.5,linestyle=':',linewidth=1)
        ax.set_xscale('log'); ax.set_xlabel('C (larger = weaker regularization)')
        ax.set_ylabel('Development selection NLL')
        ax.set_title(title+f"\nSelected C remains {m['original_selected_C']:g}",fontsize=11)
        ax.grid(alpha=.18); ax.legend(fontsize=8)
    fig.suptitle('Two format checks: 0 training labels and 10 development labels change',fontsize=13)
    save(fig,'grading_and_selection')


def calibration():
    data=read('calibration.json')
    labels={'gsm8k':'GSM8K','math_level5':'MATH level 5','mmlu_math':'MMLU math','mmlu_science':'MMLU science'}
    fig,axes=plt.subplots(2,2,figsize=(9.2,8.0),sharex=True,sharey=True,layout='constrained')
    for ax,(key,bins) in zip(axes.flat,data['groups'].items()):
        x=np.array([r['predicted'] for r in bins])*100
        y=np.array([r['observed'] for r in bins])*100
        ci=np.array([r['observed_ci95'] for r in bins])*100
        ax.plot([20,100],[20,100],'--',color=GRAY,linewidth=1,label='Perfect calibration')
        ax.errorbar(x,y,yerr=np.maximum(0,np.vstack([y-ci[:,0],ci[:,1]-y])),fmt='o-',
                    color=BLUE,ecolor=BLUE,elinewidth=1.2,capsize=3,markersize=5,
                    label='Prediction quartiles, 95% interval')
        ax.set_xlim(20,102);ax.set_ylim(20,102);ax.set_aspect('equal',adjustable='box')
        ax.set_xticks([20,40,60,80,100]);ax.set_yticks([20,40,60,80,100])
        ax.set_title(labels[key]+' | 200 questions',fontsize=11)
        ax.text(.04,.94,'Each point: 50 questions\nTwo answers per question',transform=ax.transAxes,va='top',fontsize=9)
        ax.grid(alpha=.16)
    for ax in axes[1]: ax.set_xlabel('Mean predicted success (%)')
    for ax in axes[:,0]: ax.set_ylabel('Observed success (%)')
    handles,legend=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='outside lower center',ncol=2,frameon=False,fontsize=9)
    fig.suptitle('Question-level calibration of the unchanged 8B predictor',fontsize=13)
    save(fig,'calibration_by_group')


def system_diagram():
    fig,ax=plt.subplots(figsize=(12,4.6),layout='constrained')
    ax.set_xlim(0,12);ax.set_ylim(0,4.6);ax.axis('off')
    def box(x,y,text,audit=False):
        ax.add_patch(FancyBboxPatch((x,y),1.65,.78,boxstyle='round,pad=.04',
                     facecolor='#FFF0E4' if audit else '#EDF3F7',
                     edgecolor=ORANGE if audit else BLUE,linewidth=1.4))
        ax.text(x+.825,y+.39,text,ha='center',va='center',fontsize=10)
    def arrow(x1,y1,x2,y2,**kwargs):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,
                                     color=GRAY,linewidth=1.2,**kwargs))
    ax.text(.35,4.2,'Collect historical training outcomes',fontsize=12,fontweight='bold')
    top=[(.35,'Question'),(2.7,'Solver\nanswer'),(5.05,'Correctness\nchecker'),(7.4,'Binary\nlabels')]
    bottom=[(.35,'New\nquestion'),(2.7,'Frozen solver\nprompt features'),(5.05,'Small\npredictor'),(7.4,'Success\nprobability'),(9.75,'Average over\nbenchmark')]
    for x,text in top: box(x,3.05,text,audit=x==5.05)
    for x,text in bottom: box(x,.75,text)
    for items,y in [(top,3.44),(bottom,1.14)]:
        for (x,_),(xx,_) in zip(items,items[1:]):arrow(x+1.72,y,xx-.08,y)
    ax.text(.35,2.02,'Forecast without generating a solution',fontsize=12,fontweight='bold')
    ax.plot([8.2,8.2,5.88],[3.0,2.45,2.45],color=GRAY,linewidth=1.2)
    arrow(5.88,2.45,5.88,1.6)
    ax.text(7.05,2.6,'Train on historical labels',ha='center',fontsize=9,color=GRAY)
    ax.text(5.88,4.04,'Current audit',ha='center',fontsize=9,color=ORANGE)
    ax.text(.35,.2,'The audit checks label measurement. It does not change the predictor architecture.',fontsize=10,color=GRAY)
    save(fig,'system_and_grading_audit')


if __name__=='__main__':
    grading();calibration();system_diagram()
