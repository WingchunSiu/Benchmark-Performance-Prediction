"""Aggregate-only results and publication figures for the fixed method comparison."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parent
def read(n):return json.loads((R/n).read_text())
C=read('protocol.json');E=read('evaluate.json');V=read('verify.json');X=read('extract.json')
F=read('followup_evaluate.json');A=read('audit.json')
assert V['all_passed']
OUT=R/'figures';OUT.mkdir(exist_ok=True)
NAMES={'rate':'Support rate','old_head':'Old MMLU-Pro head','old_offset':'Old head + offset',
       'solver_linear':'Solver linear','solver_knn':'Solver kNN','solver_kernel':'Solver RBF kernel',
       'text_linear':'Frozen text linear','text_knn':'Frozen text kNN','text_kernel':'Frozen text RBF',
       'text_lora':'Trained text reader','projected_linear':'Projected solver linear',
       'tabicl':'TabICL (projected solver)','constraint_diagnostic':'Type prior (individual labels)',
       'constraint_binary_and':'Type prior (binary labels)','word_tfidf':'Word TF-IDF (follow-up)',
       'char_tfidf':'Character TF-IDF (follow-up)'}
COLORS={'rate':'#767676','old_offset':'#4D4D4D','solver_linear':'#0F4D92','solver_knn':'#42949E',
        'solver_kernel':'#9A4D8E','text_lora':'#B64342','tabicl':'#B58335'}
plt.rcParams.update({'font.family':['Arial','Helvetica','DejaVu Sans'],'font.size':9,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.9,
    'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':300})
def vals(b,n,scenario,method,metric):
    return np.array([E['metrics'][f'{b}__s{s}__n{n}__{scenario}__{method}'][metric] for s in C['seeds']])
def avg(b,n,scenario,method):return E['seed_means'][f'{b}__n{n}__{scenario}__{method}']
def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig)

fig,axes=plt.subplots(2,3,figsize=(12,7))
for row,b in enumerate(C['benchmarks']):
    for col,(metric,label) in enumerate([('nll','NLL ↓'),('auroc','AUROC ↑'),('score_error_pp','Query-score error (pp) ↓')]):
        ax=axes[row,col]
        for name,color in COLORS.items():
            a=np.array([vals(b,n,'target',name,metric) for n in C['budgets']])
            ax.plot(C['budgets'],a.mean(1),'o-',color=color,lw=1.2,ms=3,label=NAMES[name])
            ax.fill_between(C['budgets'],a.min(1),a.max(1),color=color,alpha=.08)
        if metric=='auroc':ax.axhline(.5,ls=':',color='#999',lw=.8)
        ax.set(xscale='log',xticks=C['budgets'],xticklabels=C['budgets'],ylabel=label,
               xlabel='Target support labels',title=f'{b.upper()} · {E["query_counts"][b]} fixed query questions')
        ax.grid(alpha=.12)
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=8)
fig.suptitle('Learning a new behavior: probability quality, ranking and score estimation',fontsize=13)
fig.tight_layout(rect=(0,.08,1,.97),pad=1.4);save(fig,'sample_efficiency')

methods=['rate','old_head','old_offset','solver_linear','solver_knn','solver_kernel',
         'text_linear','text_knn','text_kernel','text_lora','projected_linear','tabicl']
fig,axes=plt.subplots(1,2,figsize=(12.3,6))
columns=[(b,n,sc) for b in C['benchmarks'] for n,sc in [(0,'cross'),(128,'target'),(128,'adapt')]]
for ax,metric,title in [(axes[0],'nll','a  NLL difference from support-rate baseline'),
                         (axes[1],'auroc','b  Question discrimination (AUROC)')]:
    matrix=[]
    for method in methods:
        line=[]
        for b,n,sc in columns:
            if method=='old_offset' and n==0:line.append(np.nan);continue
            v=avg(b,n,sc,method)[metric]
            line.append(v-avg(b,n,sc,'rate')[metric] if metric=='nll' else v)
        matrix.append(line)
    a=np.array(matrix)
    if metric=='nll':
        lim=max(.05,np.nanmax(abs(a)));im=ax.imshow(a,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
    else:im=ax.imshow(a,cmap='viridis',vmin=.3,vmax=.8,aspect='auto')
    for i in range(len(methods)):
        for j in range(len(columns)):
            v=a[i,j]
            if np.isfinite(v):ax.text(j,i,f'{v:+.2f}' if metric=='nll' else f'{v:.2f}',
                ha='center',va='center',fontsize=7,color='white' if (metric=='nll' and abs(v)>.6*lim) or (metric=='auroc' and v<.5) else '#222')
    ax.set(yticks=range(len(methods)),yticklabels=[NAMES[m] for m in methods],
           xticks=range(6),xticklabels=['Cross\n0 target','Target\n128 labels','Adapt\n128 target',
              'Cross\n0 target','Target\n128 labels','Adapt\n128 target'],title=title,
           xlabel='First three columns: IFEval  |  Last three: IFBench')
    ax.axvline(2.5,color='white',lw=2);fig.colorbar(im,ax=ax,fraction=.035,pad=.03)
fig.suptitle('Transfer and adaptation: registered primary methods, both directions, three support orders',fontsize=12)
fig.tight_layout(pad=1.3);save(fig,'transfer_methods')

fig,axes=plt.subplots(1,2,figsize=(10.8,4))
for b,ax in zip(C['benchmarks'],axes):
    for method,color in [('rate','#767676'),('solver_linear','#0F4D92'),('text_lora','#B64342'),
                         ('constraint_diagnostic','#42949E'),('constraint_binary_and','#9A4D8E')]:
        if method=='constraint_binary_and':
            a=np.array([[F['metrics'][f'{b}__s{s}__n{n}__target__{method}']['nll'] for s in C['seeds']] for n in C['budgets']])
        else:a=np.array([vals(b,n,'target',method,'nll') for n in C['budgets']])
        ax.plot(C['budgets'],a.mean(1),'o-',color=color,label=NAMES[method],lw=1.5,ms=4)
        ax.fill_between(C['budgets'],a.min(1),a.max(1),color=color,alpha=.1)
    ax.set(xscale='log',xticks=C['budgets'],xticklabels=C['budgets'],xlabel='Target support rollouts',ylabel='Query NLL ↓',title=b.upper())
    ax.grid(alpha=.12)
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,fontsize=8)
fig.suptitle('Requirements diagnostic: known constraint IDs, with two forms of supervision',fontsize=11)
fig.tight_layout(rect=(0,.1,1,.98),pad=1.3);save(fig,'constraint_diagnostic')

def f_avg(b,n,sc,m):return F['seed_means'][f'{b}__n{n}__{sc}__{m}']
headline=['old_head','solver_linear','text_linear','text_lora','word_tfidf','constraint_binary_and']
fig,axes=plt.subplots(1,2,figsize=(10.3,4.5))
for b,ax in zip(C['benchmarks'],axes):
    for i,m in enumerate(headline):
        value=(f_avg(b,128,'target',m) if m in ['word_tfidf','constraint_binary_and'] else avg(b,128,'target',m))['auroc']
        color='#9A4D8E' if m=='constraint_binary_and' else '#B58335' if m=='word_tfidf' else '#0F4D92'
        ax.barh(i,value,color=color,edgecolor='#272727',linewidth=.5,alpha=.85)
        ax.text(value+.008,i,f'{value:.3f}',va='center',fontsize=8)
    ax.axvline(.5,ls='--',color='#767676',lw=1)
    ax.set(yticks=range(len(headline)),yticklabels=[NAMES[m] for m in headline],xlim=(0,.86),
           xlabel='AUROC on fixed query questions ↑',title=b.upper());ax.invert_yaxis()
fig.suptitle('Within-suite comparison, including a category-only prior baseline',fontsize=12)
fig.text(.5,.015,'Old head is a historical reference; constraint model additionally sees official instruction IDs.',
         ha='center',fontsize=8)
fig.tight_layout(rect=(0,.035,1,.98),pad=1.3);save(fig,'representation_comparison')

lines=['# Behavior forecasting: method breadth and adaptation','',
       'Completed November 19, 2026. This exploratory study reuses the unchanged Qwen3-1.7B official '
       'IFEval and IFBench outcomes. It compares statistical learners, instance memory, a trainable '
       'prompt-only encoder and a pretrained in-context tabular learner. No API-based LLM judge or new solver rollout.','',
       'The established mathematics and knowledge evaluations remain core project evidence. The new candidates '
       'in this study have only been compared on IFEval/IFBench, and have not yet been evaluated on the retained '
       'MMLU-Pro and historical mathematics suites. These behavior-specific results inform candidate selection; '
       'an overall method comparison must also include the established evaluations.','',
       '## Fixed comparison','',
       'An identity-only shuffle reserves 128 support questions in each benchmark. All remaining questions are '
       'fixed queries: 413 IFEval and 172 IFBench. Three support orders give nested budgets of 8, 32 and 128 labels. '
       'Query labels are excluded from fitting and checkpoint selection. The source benchmark populations were '
       'previously scored and inspected; this is retrospective method exploration, not fresh confirmation. '
       'Scores below describe the fixed query subsets, not new full-benchmark scores.','',
       '- **Target only:** fit on N target-benchmark support outcomes.',
       '- **Cross benchmark:** fit on all 128 other-benchmark support outcomes, with zero target labels.',
       '- **Adapt:** statistical methods use the 128 other-benchmark + N target records. The text reader initializes '
       'from the other-benchmark adapter and then fine-tunes on N target records. These are different adaptation algorithms.',
       '- **Historical reference:** old head has the previous 2,100 MMLU-Pro labels. Its offset uses N target support labels. '
       'This training history differs from the new 128-source-label methods.','',
       '## Results','',
       'Numbers average three separate support orders/training seeds. The displayed spread in figures is the '
       'minimum–maximum across those runs, not a confidence interval. Paired question-bootstrap intervals for each '
       'individual run are retained in [evaluate.json](evaluate.json); they condition on that support set/model. '
       'At 128 labels all support orders contain the same identities: deterministic methods are identical up to '
       'numerical tolerance, not three independent support samples. Smaller budgets use different subsets; neural '
       'initialization and training randomness vary at every budget.','']
for sc,n,title in [('cross',0,'Transfer with no target labels'),('target',128,'Within-benchmark, 128 target labels'),('adapt',128,'Other-benchmark history + 128 target labels')]:
    lines+=['### '+title,'','| Method | IFEval NLL | IFBench NLL | IFEval AUROC | IFBench AUROC | IFEval score error (pp) | IFBench score error (pp) |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for method in methods+['constraint_diagnostic']:
        if method=='old_offset' and n==0:continue
        a=avg('ifeval',n,sc,method);b=avg('ifbench',n,sc,method)
        label=NAMES[method]+(' (extra information)' if method=='constraint_diagnostic' else '')
        lines.append(f"| {label} | {a['nll']:.4f} | {b['nll']:.4f} | {a['auroc']:.3f} | {b['auroc']:.3f} | {a['score_error_pp']:.2f} | {b['score_error_pp']:.2f} |")
    lines+=['']
lines+=['## Post-result follow-up diagnostics','',
        'The first-stage results motivated these fixed follow-ups. Their source/configuration were recorded before '
        'their predictions were fit; they reuse the same already-inspected query suite and are exploratory. '
        'All first-stage outputs remain unchanged. Full results are in [followup_evaluate.json](followup_evaluate.json).','',
        '- Word and character TF-IDF test whether cheap lexical requirements explain gains from a text representation.',
        '- The noisy-AND constraint model uses only the original whole-prompt 0/1 supervision. It still receives '
        'public instruction IDs as extra input. Its output is the product of learned per-constraint probabilities, '
        'fitted with Bernoulli likelihood and a Gaussian prior.',
        '- Centered kernels subtract each benchmark\'s own support-rate estimate from its training outcomes, '
        'learn residuals on the mixed history, and restore the target benchmark\'s support rate at prediction.','',
        '| Follow-up, 128 target labels | IFEval NLL | IFBench NLL | IFEval AUROC | IFBench AUROC |',
        '|---|---:|---:|---:|---:|']
for m in ['word_tfidf','char_tfidf','constraint_binary_and']:
    a=f_avg('ifeval',128,'target',m);b=f_avg('ifbench',128,'target',m)
    lines.append(f"| {NAMES[m]} | {a['nll']:.4f} | {b['nll']:.4f} | {a['auroc']:.3f} | {b['auroc']:.3f} |")
lines+=['','| 128 source + 32 target, kernel variant | IFEval NLL | IFBench NLL | IFEval AUROC | IFBench AUROC |',
        '|---|---:|---:|---:|---:|']
for channel in ['solver','text']:
    for centered in [False,True]:
        m=channel+('_centered_kernel' if centered else '_kernel')
        a=f_avg('ifeval',32,'adapt',m) if centered else avg('ifeval',32,'adapt',m)
        b=f_avg('ifbench',32,'adapt',m) if centered else avg('ifbench',32,'adapt',m)
        lines.append(f"| {channel}, {'per-benchmark centered' if centered else 'uncentered mixed history'} | {a['nll']:.4f} | {b['nll']:.4f} | {a['auroc']:.3f} | {b['auroc']:.3f} |")
lines+=['','### Conditional uncertainty for selected diagnostics','',
        'The read-only audit reproduces all 714 original/follow-up prediction vectors and adds 2,000 paired '
        'question-bootstrap intervals, conditional on the frozen support set and model. Values below use seed 467; '
        'at 128 labels these statistical models are invariant to support order. No additional fitting or model selection.','',
        '| Benchmark / method | NLL change from target support rate | 95% interval | AUROC | AUROC 95% interval |',
        '|---|---:|---|---:|---|']
for b in C['benchmarks']:
    for m in ['word_tfidf','constraint_binary_and','constraint_diagnostic']:
        v=A['confidence'][f'{b}__s467__n128__target__{m}'];lo,hi=v['nll_delta_ci95'];al,ah=v['auroc_ci95']
        lines.append(f"| {b} / {NAMES[m]} | {v['nll_delta_vs_rate']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {v['auroc']:.3f} | [{al:.3f}, {ah:.3f}] |")
lines+=['','### Measured findings','',
        '1. A label-free transfer of these fitted mappings across IFEval/IFBench retains large probability errors. '
        'Some directions retain relative ranking, but a common probability scale does not transfer reliably.',
        '2. A small target support set changes score estimation substantially. At 32 labels, the simple target-rate '
        'baseline already has mean score errors 3.33/5.80 pp; ranking remains method-dependent.',
        '3. On IFBench with 128 labels, prompt-only word TF-IDF reaches AUROC 0.756 and NLL 0.3870, versus '
        'frozen ModernBERT linear 0.697/0.4199 and the task-trained LoRA reader 0.602/0.5313. IFEval does not show '
        'the same lexical gain. This advantage is specific to the tested behavior/data split.',
        '4. Constraint-ID-only models achieve AUROC 0.690/0.762 with whole-prompt binary supervision, '
        'but omit the task text, its content and concrete constraint parameters. They are category-prior '
        'baselines for these suites, not candidates for general task prediction. The earlier interpretation '
        'promoting this result into the main modeling direction is withdrawn. General-task candidates must '
        'use the actual task content/requirements and target-model evidence.',
        '5. Conditioning the historical baseline on its benchmark sharply reduces mixed-history probability bias; '
        'ranking improves less uniformly. Extra records need their source context preserved.',
        '6. Full task-driven text adaptation, nearest-neighbor retrieval and TabICL are measured alternatives, '
        'with no consistent whole-suite winner over the simple controls in this fixed study.','']
lines+=['## What differs from earlier experiments','',
        'The earlier nonlinear studies changed the readout of frozen solver states on MMLU-Pro. '
        'Here the behavior and label-coverage settings change. kNN and RBF kernels use local historical outcomes; '
        'TabICL applies its synthetic-pretraining prior to the support-to-query mapping. Its matched linear control '
        'receives the same 64-dimensional label-independent solver projection. Frozen text controls and the trainable '
        'reader use the same ModernBERT backbone and full original user text. The reader updates LoRA and a scalar head '
        'with binary outcome BCE, giving task-driven feature learning rather than only a fixed semantic embedding.','',
        'The constraint diagnostic additionally sees public instruction IDs and individual official checker outcomes '
        'on support records. It estimates smoothed per-constraint pass rates and multiplies them to predict the official '
        'all-constraints pass event. This uses extra metadata and supervision and assumes independence; it is reported '
        'separately from the prompt-only/solver-state comparison.','',
        '## Reproduction and cost','',
        f"The frozen encoder has {X['summary']['total_encoder_parameters']:,} parameters. LoRA + scalar head trains "
        f"{read('smoke.json')['summary']['trainable_text_parameters']:,} parameters. Warm frozen-text component time is "
        f"{X['summary']['warm_ms_per_question']:.3f} ms/question on the fixed 64 support prompts, A100, batch 16. "
        'This excludes loading/tokenization/network and is not an end-to-end cost comparison with other solvers.','',
        'The fixed recipe uses rank-8 LoRA on attention Wqkv/Wo, eight epochs, AdamW lr=2e-4, weight decay=0.01, '
        'batch 16 and norm clipping=1. There is no test-guided epoch/seed/hyperparameter selection. '
        'All configurations and checkpoint revisions are in [protocol.json](protocol.json).','',
        f"All {len(V['checks'])} final checks pass; {V['summary']['prediction_vectors']} prediction vectors have reproduced metrics. "
        f"The follow-up adds {len(F['checks'])} integrity checks and the read-only audit passes {len(A['checks'])} checks. "
        f"Maximum metric replay difference across CPU hosts is {A['maximum_absolute_metric_replay_difference']:.2g}, "
        'within the 1e-7 tolerance for FP32 probability arrays. Original probabilities and results are preserved. '
        'Raw records, arrays, original labels and all model weights stay on Modal volume '
        f"`cs467-public-outcomes-20261023`, run `{C['run']}`. Only aggregates, code and figures are local.",'',
        '```sh','modal run --detach experiments/task_information/method_comparison/remote.py',
        'modal run --detach experiments/task_information/method_comparison/followup.py',
        'modal run --detach experiments/task_information/method_comparison/audit.py',
        'python3 experiments/task_information/method_comparison/build_report.py','```','',
        'One initial follow-up container could not '
        'import the sibling remote module; its import path was fixed before that follow-up registered data or fit predictions.','',
        '## Research connections','',
        '- [RouteLLM](https://arxiv.org/abs/2406.18665): small trained text classifiers and model–query interactions; '
        'its preference/routing labels differ from our official binary correctness labels.',
        '- [ADeLe](https://pmc.ncbi.nlm.nih.gov/articles/PMC13043289/): models task demands and system abilities, '
        'and evaluates held-out task/benchmark prediction. It motivates testing requirements-aware features; '
        'we do not reproduce its 18-rubric annotation pipeline.',
        '- [Contextual multidimensional IRT](https://arxiv.org/abs/2608.22295): question context plus model capability profiles; '
        'reports cross-scenario prediction as an unresolved limitation. Its multi-model setting differs from this fixed-solver study.',
        '- [TabICLv2](https://github.com/soda-inria/tabicl): pretrained classification from labeled support context; '
        'we test the released checkpoint on projected solver features, with no language generation.','',
        '## Figures','',
        '![Learning curves](figures/sample_efficiency.png)','',
        '![Transfer comparison](figures/transfer_methods.png)','',
        '![Extra-information diagnostic](figures/constraint_diagnostic.png)','']
lines+=['![Representations compared](figures/representation_comparison.png)','']
(R/'README.md').write_text('\n'.join(lines))
print(json.dumps({'report':str(R/'README.md'),'figures':4}))
