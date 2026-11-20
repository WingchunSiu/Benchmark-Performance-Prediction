"""Tables and scientific plots from exported aggregate results only."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
FIG=HERE/'figures'
SOLVERS={'qwen17':'Qwen3-1.7B','qwen8':'Qwen3-8B'}
COLORS={'qwen17':'#245C85','qwen8':'#C96529'}
GROUPS={'gsm8k':'GSM8K','math_level5':'MATH level 5','mmlu_math':'MMLU math','mmlu_science':'MMLU science'}
METHODS={'final_logistic':'Final-layer head','length':'Length/counts','tfidf':'TF-IDF','training_constant':'Own training-rate constant'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})


def save(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=210,bbox_inches='tight',facecolor='white')
    fig.savefig(FIG/(name+'.svg'),bbox_inches='tight',facecolor='white')
    plt.close(fig)


def training_cohorts(data,solver):
    # Source-group quality also contains development questions. Recover training
    # GSM8K from the training-role total and the two training-only MATH cohorts.
    quality=data['training_quality'][solver]['groups']
    total=quality['train'];easy=quality['easy_math'];hard=quality['harder_math']
    fields=['questions','answers','successes','failures']
    word={k:total[k]-easy[k]-hard[k] for k in fields}
    word['success_rate']=word['successes']/word['answers']
    out={'gsm8k':word,'easy_math':easy,'harder_math':hard}
    assert [out[g]['questions'] for g in out]==[796,800,800]
    assert all(r['successes']+r['failures']==r['answers'] for r in out.values())
    assert sum(r['successes'] for r in out.values())==data['solvers'][solver]['fit']['training_successes']
    return out


def plots(data):
    FIG.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for ax,(group,label) in zip(axes.flat,GROUPS.items()):
        rows=[data['solvers'][s]['methods']['final_logistic']['groups'][group] for s in SOLVERS]
        observed=np.array([r['observed'] for r in rows])*100
        ci=np.array([r['observed_ci95'] for r in rows])*100
        forecast=np.array([r['predicted'] for r in rows])*100
        ax.errorbar([0,1],observed,yerr=np.maximum(0,np.vstack([observed-ci[:,0],ci[:,1]-observed])),
                    fmt='o-',color='#245C85',capsize=4,label='Observed, 95% question interval')
        ax.plot([0,1],forecast,'D--',color='#C96529',label='Mean forecast')
        ax.set_xticks([0,1],['1.7B','8B']);ax.set_xlim(-.3,1.3);ax.set_ylim(0,103)
        ax.set_title(label+' | same 200 questions');ax.set_ylabel('Success (%)');ax.grid(axis='y',alpha=.18)
    axes[0,0].legend(fontsize=8,loc='lower right')
    fig.suptitle('Matched solver replication: forecasts and actual success\nTwo fixed solvers; connecting lines are guides, not a scaling-law fit',fontsize=13)
    save(fig,'score_forecasts')

    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5),layout='constrained')
    x=np.arange(4)
    for solver,shift in [('qwen17',-.1),('qwen8',.1)]:
        values=[data['solvers'][solver]['methods']['final_logistic']['groups'][g] for g in GROUPS]
        for ax,key,cikey,scale in [(axes[0],'nll_gain_vs_own_constant','nll_gain_ci95',100),(axes[1],'auroc','auroc_ci95',1)]:
            yy=np.array([r[key] if r[key] is not None else np.nan for r in values])*scale
            ci=np.array([r[cikey] if r[cikey] is not None else [np.nan,np.nan] for r in values])*scale
            ax.errorbar(x+shift,yy,yerr=np.maximum(0,np.vstack([yy-ci[:,0],ci[:,1]-yy])),fmt='o',
                        color=COLORS[solver],capsize=4,label=SOLVERS[solver])
            ax.set_xticks(x,list(GROUPS.values()),rotation=20,ha='right');ax.grid(axis='y',alpha=.18)
    axes[0].axhline(0,color='gray',linestyle='--',linewidth=1)
    axes[0].set_ylabel('NLL reduction versus own constant (%)');axes[0].set_title('Added probability information')
    axes[1].axhline(.5,color='gray',linestyle='--',linewidth=1);axes[1].set_ylim(0,1)
    axes[1].set_ylabel('AUROC');axes[1].set_title('Ranking success and failure');axes[0].legend(fontsize=9)
    fig.suptitle('Compare each predictor with its own solver baseline',fontsize=13)
    save(fig,'prediction_quality')

    fig,axes=plt.subplots(2,2,figsize=(9.5,8.2),sharex=True,sharey=True,layout='constrained')
    for ax,(group,label) in zip(axes.flat,GROUPS.items()):
        ax.plot([0,100],[0,100],'--',color='gray',linewidth=1)
        for solver in SOLVERS:
            bins=data['solvers'][solver]['methods']['final_logistic']['groups'][group]['risk_quartiles']
            x=np.array([r['predicted'] for r in bins])*100;y=np.array([r['observed'] for r in bins])*100
            ci=np.array([r['observed_ci95'] for r in bins])*100
            ax.errorbar(x,y,yerr=np.maximum(0,np.vstack([y-ci[:,0],ci[:,1]-y])),fmt='o-',color=COLORS[solver],
                        elinewidth=1,capsize=3,markersize=4,label=SOLVERS[solver],alpha=.85)
        ax.set_xlim(0,102);ax.set_ylim(0,102);ax.set_aspect('equal',adjustable='box');ax.set_title(label)
        ax.grid(alpha=.15)
    for ax in axes[1]:ax.set_xlabel('Mean predicted success (%)')
    for ax in axes[:,0]:ax.set_ylabel('Observed success (%)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False)
    fig.suptitle('Calibration on the same questions\nEach point: 50 questions, two answers per question; 95% question intervals',fontsize=13)
    save(fig,'calibration_by_size')

    stats={s:training_cohorts(data,s) for s in SOLVERS}
    if (HERE/'training_snapshot.json').exists():
        measured=json.loads((HERE/'training_snapshot.json').read_text())['solvers']
        assert all(measured[s][g]['successes']==stats[s][g]['successes'] for s in SOLVERS for g in stats[s])
        stats=measured
    training_plot(stats)


def training_plot(stats):
    FIG.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(8.5,4.2),layout='constrained')
    cohorts={'gsm8k':'GSM8K','easy_math':'MATH levels 1-2','harder_math':'MATH levels 3-5'};x=np.arange(3)
    for solver,shift in [('qwen17',-.18),('qwen8',.18)]:
        rows=[stats[solver][g] for g in cohorts]
        y=np.array([r['success_rate'] for r in rows])*100
        ax.bar(x+shift,y,width=.34,color=COLORS[solver],label=SOLVERS[solver])
        if all('observed_ci95' in r for r in rows):
            ci=np.array([r['observed_ci95'] for r in rows])*100
            ax.errorbar(x+shift,y,yerr=np.maximum(0,np.vstack([y-ci[:,0],ci[:,1]-y])),fmt='none',
                        color='#38414A',capsize=3,linewidth=1)
        for xx,yy,row in zip(x+shift,y,rows):
            ax.text(xx,yy+3,f"{row['failures']} fails",ha='center',fontsize=9)
    ax.set_xticks(x,list(cohorts.values()));ax.set_ylim(0,108);ax.set_ylabel('Training success (%)')
    has_ci=all('observed_ci95' in row for solver in stats.values() for row in solver.values())
    subtitle='Two answers per question'+('; 95% question-bootstrap intervals' if has_ci else '')
    ax.set_title('Training success on the same questions\n'+subtitle,fontsize=12)
    ax.legend(loc='lower left')
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    save(fig,'training_success')


def pct(x):return f'{100*x:.2f}%'
def pp(x):return f'{100*x:+.2f}'
def ci(values,scale=100):return '['+', '.join(f'{scale*v:+.2f}' for v in values)+']'


def main():
    data=json.loads((HERE/'evaluate.json').read_text());plots(data)
    lines=['# Smaller-solver matched replication','',
           'Qwen3-1.7B and Qwen3-8B use the same question identities, split roles, answering settings and versioned checker. Each has its own outcomes, features, scaler, fitted head and training-rate baseline. The 8B comparator is refit from cached data; historical results remain unchanged.','',
           'The close cross-domain score forecasts from 8B do not replicate at 1.7B. The smaller solver retains ranking information and a clear hard-math gain, but overestimates both MMLU groups. Its final-layer head also has worse overall NLL than the length/count baseline. See [findings](FINDINGS.md) and [manual review](MANUAL_REVIEW.md).','',
           '## Overall results','',
           '| Solver | Training success | Final-head NLL | Own-constant NLL | NLL reduction | Score MAE |',
           '|---|---:|---:|---:|---:|---:|']
    for solver,label in SOLVERS.items():
        s=data['solvers'][solver];m=s['methods']['final_logistic'];b=s['methods']['training_constant']
        lines.append(f"| {label} | {pct(s['training_rate'])} | {m['equal_group_nll']:.4f} | {b['equal_group_nll']:.4f} | {pct(m['nll_gain_vs_own_constant'])} | {100*m['score_mae']:.2f} pp |")
    lines+=['','NLL and Brier are equal-group averages. Score MAE averages the four absolute group forecast errors. NLL reductions use each solver\'s own constant; raw NLL across solvers is not an equal-outcome-difficulty comparison.','',
            '![Natural training outcome balance](figures/training_success.png)','',
            '## Fixed test forecasts','',
            '| Solver | Group | Forecast | Observed | Error, pp | 95% question interval, pp | AUROC |',
            '|---|---|---:|---:|---:|---|---:|']
    for solver,label in SOLVERS.items():
        for group,name in GROUPS.items():
            r=data['solvers'][solver]['methods']['final_logistic']['groups'][group]
            auc=f"{r['auroc']:.3f}" if r['auroc'] is not None else 'undefined'
            lines.append(f"| {label} | {name} | {pct(r['predicted'])} | {pct(r['observed'])} | {pp(r['forecast_error'])} | {ci(r['forecast_error_ci95'])} | {auc} |")
    lines+=['','Each test group has 200 questions and 400 answers. The lines connect two measured solvers only; no scaling law is fitted.','',
            '![Forecasts and measured success](figures/score_forecasts.png)','',
            '![Prediction gain and ranking](figures/prediction_quality.png)','',
            '## All fitted methods','',
            '| Solver | Method | NLL | Brier | Group score MAE |','|---|---|---:|---:|---:|']
    for solver,label in SOLVERS.items():
        for method,name in METHODS.items():
            m=data['solvers'][solver]['methods'][method]
            lines.append(f"| {label} | {name} | {m['equal_group_nll']:.4f} | {m['equal_group_brier']:.4f} | {100*m['score_mae']:.2f} pp |")
    if (HERE/'posthoc_checks.json').exists():
        checks=json.loads((HERE/'posthoc_checks.json').read_text())
        lines+=['','### Paired comparison with text baselines','',
                '| Solver | Comparison | Head minus baseline NLL | 95% question interval |',
                '|---|---|---:|---|']
        for solver,label in SOLVERS.items():
            for method,name in [('length','Length/counts'),('tfidf','TF-IDF')]:
                row=checks['head_minus_text_nll'][solver][method]
                interval='['+', '.join(f'{v:+.4f}' for v in row['ci95'])+']'
                lines.append(f"| {label} | {name} | {row['equal_group_nll_difference']:+.4f} | {interval} |")
        lines+=['','Positive differences mean the final-layer head has worse NLL. These post-hoc comparisons use frozen predictions, 2,000 whole-question draws, and the same subject allocation. Intervals are pointwise and do not include retraining.','']
    lines+=['','## Development choices','',
            '| Solver | C | Final-head development NLL |','|---|---:|---:|']
    for solver,label in SOLVERS.items():
        for t in data['solvers'][solver]['fit']['methods']['final_logistic']['trials']:
            lines.append(f"| {label} | {t['C']:g} | {t['development_nll']:.5f} |")
    lines+=['','Selection uses the original math development rule. The new test outcomes do not select C, representation, prompt, decoder or training mix. The head remains linear.','',
            '## Calibration and outcome quality','',
            '![Calibration by model size](figures/calibration_by_size.png)','',
            'Prediction quartiles use predictions only. Vertical intervals resample whole questions within each bin. A close aggregate score does not establish accurate probabilities for individual questions.','',
            '| Solver | Group | Truncated | Unparsed | Label changes versus legacy checker | Canonical MC checks |',
            '|---|---|---:|---:|---:|---:|']
    for solver,label in SOLVERS.items():
        for group,name in GROUPS.items():
            r=data['quality'][solver]['groups'][group]
            lines.append(f"| {label} | {name} | {r['truncated']} | {r['unparsed']} | {r['label_changes']} | {r['canonical_choices']} |")
    lines+=['','Truncated and unparsed outputs remain under the fixed answering policy. Direct canonical option-letter comparisons must agree with the generic checker; this does not certify every source reference.','',
            '## Recorded H100 generation time','',
            '| Stage | Newly generated tokens | Warm generation seconds | Tokens / second | Outer batch questions |',
            '|---|---:|---:|---:|---:|']
    for part,label in [('pilot','Training pilot'),('train_dev','Remaining training/development'),('test','Fixed test')]:
        r=data['generation'][part];seconds=r['seconds'];throughput=r['new_tokens']/seconds if seconds else 0
        lines.append(f"| {label} | {r['new_tokens']:,} | {seconds:.1f} | {throughput:.1f} | {r.get('outer_batch_questions',32)} |")
    lines+=['','One H100 runs generation at a time, with at most 48 active sequences. The timer starts after model loading. These are component timings, excluding loading, grading, feature extraction and fitting. Pilot and full-run outer batches differ; this is not a matched hardware-speed benchmark.','',
            '## Scope and artifacts','',
            '- This is replication of the recipe across two solvers in one family, not direct transfer of an 8B head.',
            '- The same test questions/families were previously studied for 8B. No untouched-source claim is made.',
            '- Whole-question intervals preserve repeated answers and MMLU subject counts. They exclude predictor retraining variation.',
            '- Pilot outcomes are reused within training. The paused expansion and subset baseline remain inactive.',
            '- `protocol.json`, `prepare.json`, `evaluate.json`, `verification.json` record fixed design and aggregate evidence.',
            '- Raw questions, answers, arrays and fitted heads remain in `/runs/cs467-smaller-solver-20261106-v1` on Modal.','']
    (HERE/'RESULTS.md').write_text('\n'.join(lines))
    print('Wrote RESULTS.md and four PNG/SVG scientific figures.')


if __name__=='__main__':
    import sys
    if '--training-only' in sys.argv:
        snapshot=json.loads((HERE/'training_snapshot.json').read_text())
        training_plot(snapshot['solvers'])
        print('Wrote matched training-outcome figure; no predictor-test results used.')
    else:main()
