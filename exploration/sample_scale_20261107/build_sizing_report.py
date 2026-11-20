"""Explain the pre-expansion numerical capacity audit using aggregate data only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
V=json.loads((HERE/'sizing.json').read_text());OUT=HERE/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180,'pdf.fonttype':42})
def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(OUT/f'{name}.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(11.2,4.3),sharey=True)
for ax,(solver,heads) in zip(axes,V['solvers'].items()):
    labels=['Pooled\n600 labels','Chemistry\n200 labels','Engineering\n200 labels','Math\n200 labels'];xx=np.arange(4)
    nominal=[h['nominal_parameters'] for h in heads.values()];effective=[h['local_effective_df'] for h in heads.values()]
    ax.bar(xx-.18,nominal,width=.36,color='#A7ADB4',label='Nominal parameters')
    ax.bar(xx+.18,effective,width=.36,color='#276CAF',label='Local IRLS degrees of freedom')
    for x,v in zip(xx,effective):ax.text(x+.18,v*1.2,f'{v:.1f}',ha='center',va='bottom',fontsize=9)
    ax.set_yscale('log');ax.set_ylim(1,10000);ax.set_xticks(xx,labels);ax.grid(axis='y',alpha=.15)
    ax.set_title('Qwen3-1.7B' if solver=='qwen17' else 'Qwen3-8B');ax.set_ylabel('Count, logarithmic scale')
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.055),ncol=2,frameon=False)
fig.suptitle('Frozen-feature success heads: nominal size and regularized local capacity',fontsize=13,y=1.03)
fig.tight_layout();save(fig,'capacity_audit')

n=np.arange(50,1501);margin=100*1.96*.5/np.sqrt(n)
fig,ax=plt.subplots(figsize=(8,4.5));ax.plot(n,margin,color='#276CAF',lw=2)
for m in [200,400,700]:
    y=100*1.96*.5/np.sqrt(m);ax.scatter(m,y,color='#D56E28',s=40,zorder=3)
    ax.annotate(f'n={m}: ±{y:.2f} pp',(m,y),xytext=(12,8),textcoords='offset points',fontsize=10)
ax.axhline(3,color='#777F88',ls='--',lw=1,label='±3 pp reference')
ax.set_xlabel('Independent labels used for one rate estimate');ax.set_ylabel('Approximate 95% margin (pp)')
ax.set_title('Sample-mean scale reference: Bernoulli outcomes at p=0.5');ax.grid(alpha=.15);ax.legend(frameon=False)
fig.text(.5,-.04,'Normal approximation under an iid model. This is an illustration for a constant rate estimator,\nnot a predicted confidence interval or sample requirement for the feature heads.',ha='center',fontsize=9)
fig.tight_layout();save(fig,'rate_sample_size_reference')

lines=['# How many training labels? Quantitative audit','',
       'The current 600-label study is a small-data frozen-feature study. It is reasonable to test more labels. '+
       'Parameter count alone does not set a sufficient training size. We calculated local regularized capacity '+
       'from the actual saved heads before selecting the larger experiment.','',
       '## Actual model sizes and capacity','',
       '| Solver | Readout | Labels | Nominal parameters | Local effective df | Labels / local df | Failures | Train NLL | Dev NLL |',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|']
for solver,heads in V['solvers'].items():
    for name,h in heads.items():
        lines.append(f"| {solver} | {name} | {h['train_questions']} | {h['nominal_parameters']} | {h['local_effective_df']:.2f} | {h['questions_per_local_df']:.2f} | {h['failures']} | {h['train_nll']:.4f} | {h['dev_nll']:.4f} |")
lines+=['','The backbone is frozen. Each expert is a binary affine success readout. '+
        'The domain gate uses domain identities as supervision; the following capacity diagnostic concerns the '+
        'correctness-label readouts, not the gate or backbone. The larger learning curve keeps that gate fixed.','',
        '## Calculation','',
        'The installed sklearn 1.6 L2-logistic objective is mean BCE + ||w||²/(2*n*C); the intercept is unpenalized. '+
        'See the [official objective](https://scikit-learn.org/1.6/modules/linear_model.html#logistic-regression).','',
        'At the fitted model, set W_i=p_i(1-p_i) and linearize the logistic fit as one weighted ridge/IRLS problem. '+
        'For the augmented design Z=[1,X] and penalty P=diag(0,1/C,...,1/C), its local influence trace is','',
        '`df_local = trace((Z.T W Z + P)^(-1) Z.T W Z)`.','',
        'After centering X by its W-weighted mean, let mu_j be eigenvalues of X_center.T W X_center. Then','',
        '`df_local = 1 + sum_j mu_j/(mu_j + 1/C)`.','',
        'The first term is the unpenalized intercept. Small eigen-directions are shrunk. This is a local diagnostic '+
        'conditional on fitted probabilities and the selected C, not an exact sufficient-sample theorem. '+
        'The dual-Gram computation matches an independent direct augmented-Hessian calculation in a synthetic check.','',
        'The 1.7B pooled model has about 100 effective directions for 600 labels; its experts have roughly '+
        '36–40 for 200 labels each. The 8B heads select stronger regularization and have lower local df despite '+
        'larger raw vectors. Both families have lower train NLL than dev NLL. These observations motivate a '+
        'data-size comparison under a fixed method.','',
        '## A simple statistical scale reference','',
        'For an iid Bernoulli sample mean, SE = sqrt(p*(1-p)/n). At p=0.5, the approximate normal 95% margin is '+
        '1.96*0.5/sqrt(n). It is ±6.93 pp at 200 labels, ±4.90 pp at 400 and ±3.70 pp at 700. '+
        'An approximate ±3 pp margin needs about 1,068 independent labels for that simple rate estimator. '+
        'These numbers illustrate sampling noise under stated assumptions. A feature estimator has a different '+
        'bias/variance profile; this finite benchmark also differs from an infinite iid population.','',
        '## Fixed larger experiment','',
        'Use nested 600/1200/2100 training labels, or 200/400/700 per domain. The methods, feature transforms, '+
        'gate, development identities and test identities remain fixed. Update every success head and all simple '+
        'controls with its matched label budget. The largest size is a feasible 3.5-fold increase while preserving '+
        'the existing dev/test roles in the three-domain benchmark.','',
        'Reuse the original 1,000 official training outcomes per solver, including 400 mathematics labels outside '+
        'the original mixed recipe. Add 100 math, 500 chemistry and 500 engineering identities: 1,100 new '+
        'training questions and 2,200 outcomes across both solvers.','',
        'The actual C at each size is C_reference*n_reference/n. This preserves the mean-loss penalty strength '+
        'for each grid entry as labels grow. Select reference C only with the existing development rule. '+
        'Report all sizes, not the best test point. The test labels were already studied, so this is a '+
        'regression learning curve.','',
        'Under a variance-only 1/sqrt(n) approximation, 700 versus 200 labels has SE ratio '+
        f"{V['statistical_se_ratio_700_over_200']:.3f}; the observed NLL and score-error curves will determine the actual gain.",'',
        'See [fixed design](DESIGN.md), [audit aggregates](sizing.json) and [capacity plot](figures/capacity_audit.png).','']
(HERE/'SIZING.md').write_text('\n'.join(lines))
assert V['balanced_maximum_per_domain']>=700 and V['new_outcomes_for_both_solvers']==2200
assert all(V['checks'].values())
print(json.dumps({'report':'SIZING.md','figures':2,'audit_checks':len(V['checks'])}))
