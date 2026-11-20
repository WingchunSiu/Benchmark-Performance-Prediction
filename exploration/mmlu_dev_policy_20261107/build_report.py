"""Report the frozen independent development comparison from aggregate JSON."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
FIG=HERE/'figures'
GROUPS={'mmlu_math':'MMLU math','mmlu_science':'MMLU science'}
STYLES={'letter':'Option letter','content':'Option content'}
METHODS={'final_logistic':'Representation head','final_logistic_calibrated':'Representation + math calibration',
         'length':'Length/counts','length_calibrated':'Length/counts + math calibration',
         'tfidf':'TF-IDF','tfidf_calibrated':'TF-IDF + math calibration',
         'training_constant':'Training-rate constant','dev_rate_constant':'Math-dev-rate constant'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})


def save(fig,name):
    FIG.mkdir(exist_ok=True)
    for suffix in ['png','svg']:fig.savefig(FIG/f'{name}.{suffix}',dpi=200,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def ci(values):return '['+', '.join(f'{100*v:+.2f}' for v in values)+']'


def plots(data):
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True,layout='constrained')
    for ax,(group,label) in zip(axes,GROUPS.items()):
        x=np.arange(2);rows=[data['groups'][group][s]['final_logistic'] for s in STYLES]
        observed=np.array([r['observed'] for r in rows])*100;bounds=np.array([r['observed_ci95'] for r in rows])*100
        ax.errorbar(x,observed,yerr=np.maximum(0,np.vstack([observed-bounds[:,0],bounds[:,1]-observed])),
                    fmt='ko-',capsize=4,label='Boxed-checker success, 95% question interval')
        for name,color,marker in [('final_logistic','#B56429','D'),('final_logistic_calibrated','#266B8F','s'),('length_calibrated','#4C7E50','^')]:
            forecast=[data['groups'][group][s][name]['predicted']*100 for s in STYLES]
            ax.plot(x,forecast,marker+'--',color=color,label=METHODS[name],alpha=.9)
        ax.set_xticks(x,list(STYLES.values()));ax.set_xlim(-.2,1.2);ax.set_ylim(0,103)
        ax.set_title(label+' | same 80 questions');ax.set_ylabel('Boxed-format success / forecast (%)');ax.grid(axis='y',alpha=.16)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False,fontsize=8)
    fig.suptitle('Primary boxed-format scores: interpret with the separate format audit\nSame question and choices; change only the requested final-answer form',fontsize=12)
    save(fig,'forecast_by_policy')

    fig,axes=plt.subplots(1,2,figsize=(11,4),sharex=True,layout='constrained')
    methods=['observed','final_logistic','final_logistic_calibrated','length','tfidf']
    labels=['Boxed-checker success','Representation forecast','Calibrated representation forecast','Length/count forecast','TF-IDF forecast']
    lows=[];highs=[]
    for ax,(group,title) in zip(axes,GROUPS.items()):
        shifts=data['paired_policy_effects'][group]
        for j,name in enumerate(methods):
            row=shifts['final_logistic'] if name=='observed' else shifts[name]
            key='observed_shift' if name=='observed' else 'forecast_shift'
            value=row[key]*100;lo,hi=np.array(row[key+'_ci95'])*100
            color='#333333' if name=='observed' else ('#B56429' if name=='final_logistic' else '#266B8F')
            ax.errorbar(value,j,xerr=np.maximum(0,[[value-lo],[hi-value]]),fmt='o',color=color,capsize=4)
            lows.append(lo);highs.append(hi)
        ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis();ax.axvline(0,color='gray',linestyle='--',linewidth=1)
        ax.set_xlabel('Option content minus option letter (pp)');ax.set_title(title);ax.grid(axis='x',alpha=.16)
    limit=max(abs(min(lows)),abs(max(highs)))+2
    for ax in axes:ax.set_xlim(-limit,limit)
    fig.suptitle('Policy shifts under primary boxed-format scoring\nPaired 95% question intervals; 20 questions per subject; two answers per form',fontsize=12)
    save(fig,'paired_policy_shifts')


def audit_report(data,audit):
    old=json.loads((HERE.parent/'smaller_solver_20261106/evaluate.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharey=True,layout='constrained')
    panels=[('old_qwen17','letter','Old letter\n200 questions'),('new_qwen17','letter','New letter\n80 questions'),('new_qwen17','content','New content\n80 questions')]
    for ax,(group,label) in zip(axes,GROUPS.items()):
        for shift,kind,color,marker in [(-.1,'strict','#999999','o'),(.1,'audited','#246C8F','D')]:
            values=[];bounds=[]
            for dataset,style,_ in panels:
                if kind=='audited':
                    row=audit['datasets'][dataset]['panels'][group+'/'+style]['methods']['final_logistic'];value=row['bias'];limits=row['bias_ci95']
                elif dataset=='old_qwen17':
                    row=old['solvers']['qwen17']['methods']['final_logistic']['groups'][group];value=row['forecast_error'];limits=row['forecast_error_ci95']
                else:
                    row=data['groups'][group][style]['final_logistic'];value=row['bias'];limits=row['bias_ci95']
                values.append(value*100);bounds.append(np.array(limits)*100)
            values=np.array(values);bounds=np.array(bounds)
            ax.errorbar(np.arange(3)+shift,values,yerr=np.maximum(0,np.vstack([values-bounds[:,0],bounds[:,1]-values])),fmt=marker,color=color,capsize=4,
                        label='Original boxed checker' if kind=='strict' else 'Format-tolerant final-choice audit')
        ax.set_xticks(range(3),[p[2] for p in panels]);ax.axhline(0,color='gray',linestyle='--',linewidth=1)
        ax.set_title(label);ax.set_ylabel('Frozen forecast minus observed (pp)');ax.grid(axis='y',alpha=.16);ax.set_ylim(-12,95)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False,fontsize=9)
    fig.suptitle('Separate answer-format failures from choice correctness\nSame frozen predictions and official references; 95% question intervals',fontsize=12)
    save(fig,'grading_sensitivity')

    fig,axes=plt.subplots(1,2,figsize=(10,3.5),sharex=True,layout='constrained')
    for ax,(group,label) in zip(axes,GROUPS.items()):
        row=audit['datasets']['new_qwen17']['policy_effects'][group]['final_logistic']
        raw=data['paired_policy_effects'][group]['final_logistic']
        values=[row['observed_shift'],row['forecast_shift'],row['bias_shift']]
        bounds=[row['observed_shift_ci95'],raw['forecast_shift_ci95'],row['bias_shift_ci95']]
        for j,(point,limits,color) in enumerate(zip(values,bounds,['#333333','#B56429','#246C8F'])):
            lo,hi=np.array(limits)*100;point*=100
            ax.errorbar(point,j,xerr=np.maximum(0,[[point-lo],[hi-point]]),fmt='o',color=color,capsize=4)
        ax.set_yticks(range(3),['Choice correctness','Frozen-head forecast','Forecast error']);ax.invert_yaxis()
        ax.axvline(0,color='gray',linestyle='--',linewidth=1);ax.set_xlim(-15,25);ax.set_title(label)
        ax.set_xlabel('Option content minus option letter (pp)');ax.grid(axis='x',alpha=.16)
    fig.suptitle('Instruction sensitivity persists after the format audit\n80 paired questions per group; 95% whole-question intervals',fontsize=12)
    save(fig,'audited_policy_shifts')

    lines=['## Post-hoc answer-format audit','',
        '**Interpret the boxed-checker results together with this audit.** Many outputs select the correct option as a letter plus content, or give an unboxed explicit answer. Those failures must not be described as reasoning failures. The audit identifies a final choice without using the reference, then compares its identity with the fixed official option. Original primary artifacts remain unchanged.','',
        '| Dataset | Group / instruction | Original checker | Format-tolerant choice score | Frozen forecast | Audited bias | Remaining unmapped |',
        '|---|---|---:|---:|---:|---:|---:|']
    for name in ['old_qwen17','old_qwen8','new_qwen17']:
        for panel,row in audit['datasets'][name]['panels'].items():
            m=row['methods']['final_logistic']
            lines.append(f"| {name} | {panel} | {100*row['strict_success']:.2f}% | {100*row['format_tolerant_success']:.2f}% | {100*m['predicted']:.2f}% | {100*m['bias']:+.2f} pp | {row['unmapped']}/{row['answers']} |")
    lines+=['','![Grading sensitivity](figures/grading_sensitivity.png)','',
        '| New group | Actual choice-score shift | 95% interval | Forecast shift | Bias shift | 95% interval for bias shift |',
        '|---|---:|---|---:|---:|---|']
    for group,label in GROUPS.items():
        row=audit['datasets']['new_qwen17']['policy_effects'][group]['final_logistic']
        lines.append(f"| {label} | {100*row['observed_shift']:+.2f} pp | {ci(row['observed_shift_ci95'])} | {100*row['forecast_shift']:+.2f} pp | {100*row['bias_shift']:+.2f} pp | {ci(row['bias_shift_ci95'])} |")
    lines+=['','![Policy shifts after format audit](figures/audited_policy_shifts.png)','',
        'The actual-success shift intervals include zero; do not call the two policies equivalent. The paired forecast-error shift intervals remain positive. This supports a mismatch for this tested instruction change, not all possible formatting effects.','',
        'The format audit is a post-hoc target/scoring sensitivity. Its first exact-text version is retained in `format_audit_initial.json`; the final version adds explicit final-choice prefixes and common wrappers. Sixteen planted cases and a bounded manual review check wrong choices and conflicting letter/content. An explicit final letter can be accepted even when its accompanying explanation is not correct. This audits chosen-option correctness, not every reasoning step.','']
    source=json.loads((HERE.parent/'calibration_20261107/evaluate.json').read_text())
    summary={};lines+=['### Four-group summary with only MMLU rescored','',
        '| Solver | Method | Original score MAE | MMLU-format sensitivity MAE | Sensitivity NLL |',
        '|---|---|---:|---:|---:|']
    for solver in ['qwen17','qwen8']:
        summary[solver]={}
        for method,label in METHODS.items():
            original_method=source['solvers'][solver]['methods'][method]
            kept=[original_method['groups'][g] for g in ['gsm8k','math_level5']]
            changed=[audit['datasets']['old_'+solver]['panels'][g+'/letter']['methods'][method] for g in GROUPS]
            mae=(sum(abs(r['forecast_error']) for r in kept)+sum(abs(r['bias']) for r in changed))/4
            nll=(sum(r['nll'] for r in kept)+sum(r['nll'] for r in changed))/4
            summary[solver][method]={'score_mae':mae,'nll':nll,'scope':'MMLU choice-format sensitivity only; original GSM8K and MATH labels unchanged.'}
            lines.append(f"| {solver} | {label} | {100*original_method['score_mae']:.2f} pp | {100*mae:.2f} pp | {nll:.4f} |")
    lines+=['','These point summaries change only MMLU scoring and keep every other label and prediction fixed. They are not a full re-audit of open-response mathematics, and their target differs from strict output compliance. No predictor is refitted or selected using them.','']
    (HERE/'four_group_format_sensitivity.json').write_text(json.dumps(summary,indent=2)+'\n')
    return lines


def main():
    data=json.loads((HERE/'evaluate.json').read_text());plots(data)
    lines=['# Independent MMLU development and answer-policy results','',
           'The pinned Qwen3-1.7B uses 160 new diagnostic questions, 20 per subject. Both output instructions preserve the same question, four choices and choice order. Each has two sampled answers. All existing heads and math-dev calibration parameters remain frozen. Another 160 questions are reserved without predictions or outcomes.','',
           'This is diagnostic development evidence from known benchmark subjects, not a new-source test or a final-method confirmation. A common choice-identity checker accepts boxed letters or matched option content; output-format compliance is reported separately.','',
           '## Representation-head forecasts','',
           '| Group | Output instruction | Original forecast | Math-calibrated forecast | Observed | Original bias | 95% question interval for bias |',
           '|---|---|---:|---:|---:|---:|---|']
    if (HERE/'format_audit.json').exists():
        audit=json.loads((HERE/'format_audit.json').read_text())
        introduction=lines[:5]
        lines=introduction+['**The strict boxed-format checker rejects many correct selected options. Read the format audit first; it changes the interpretation of both this study and the previous 1.7B MMLU results.**','']+audit_report(data,audit)+lines[5:]
    for group,label in GROUPS.items():
        for style,name in STYLES.items():
            r=data['groups'][group][style]['final_logistic'];a=data['groups'][group][style]['final_logistic_calibrated']
            lines.append(f"| {label} | {name} | {100*r['predicted']:.2f}% | {100*a['predicted']:.2f}% | {100*r['observed']:.2f}% | {100*r['bias']:+.2f} pp | {ci(r['bias_ci95'])} pp |")
    lines+=['','![Frozen forecasts across answer policies](figures/forecast_by_policy.png)','',
            '## Paired answer-policy effects','',
            '| Group | Predictor | Forecast shift | 95% interval | Observed success shift | 95% interval | Bias shift | 95% interval |',
            '|---|---|---:|---|---:|---|---:|---|']
    for group,label in GROUPS.items():
        for method in ['final_logistic','final_logistic_calibrated','length','tfidf']:
            r=data['paired_policy_effects'][group][method]
            lines.append(f"| {label} | {METHODS[method]} | {100*r['forecast_shift']:+.2f} pp | {ci(r['forecast_shift_ci95'])} | {100*r['observed_shift']:+.2f} pp | {ci(r['observed_shift_ci95'])} | {100*r['bias_shift']:+.2f} pp | {ci(r['bias_shift_ci95'])} |")
    lines+=['','All shifts are option-content instruction minus option-letter instruction. Intervals resample whole questions within subjects, keeping both policies and repeated answers together. They condition on the frozen heads/calibrators and are pointwise.','',
            '![Paired probability and success shifts](figures/paired_policy_shifts.png)','',
            '## All frozen methods','',
            '| Group | Instruction | Method | Forecast | Observed | Bias | NLL | Brier | AUROC |',
            '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for group,label in GROUPS.items():
        for style,name in STYLES.items():
            for method,label_method in METHODS.items():
                r=data['groups'][group][style][method]
                auc='undefined' if r['auroc'] is None else f"{r['auroc']:.3f}"
                lines.append(f"| {label} | {name} | {label_method} | {100*r['predicted']:.2f}% | {100*r['observed']:.2f}% | {100*r['bias']:+.2f} pp | {r['nll']:.4f} | {r['brier']:.4f} | {auc} |")
    lines+=['','Forecast means use raw probabilities. NLL and Brier use the preceding study\'s [0.005,0.995] probability bounds. Observed success is the mean over answers, not whether any answer succeeds.','',
            '## Grading and output checks','',
            '| Group | Instruction | Answers | Unmapped | Truncated | Format compliant | Common minus legacy correct answers | Bias if every unmapped answer is correct |',
            '|---|---|---:|---:|---:|---:|---|---:|']
    for group,label in GROUPS.items():
        for style,name in STYLES.items():
            q=data['quality']['groups'][group+'/'+style];r=data['groups'][group][style]['final_logistic']
            differences=str(q['successes']-q['legacy_successes']) if style=='letter' else 'not applicable'
            lines.append(f"| {label} | {name} | {q['answers']} | {q['unmapped']} | {q['truncated']} | {q['format_compliant']} | {differences} | {100*r['bias_if_all_unmapped_correct']:+.2f} pp |")
    generation=data['generation'];throughput=generation['new_tokens']/generation['seconds']
    lines+=['','The all-unmapped-correct bound concerns only recorded mapping failures, not all possible reference errors. Letter-arm legacy results remain separately reported in the aggregate JSON. No official reference is corrected during this study.','',
            '## Execution','',
            f"Generated {generation['answers']} answers and {generation['new_tokens']:,} tokens on {generation['gpu']}. Warm generation took {generation['seconds']:.1f} seconds ({throughput:.1f} tokens/second), excluding model loading and other pipeline stages.",'',
            'Use 64 active sequences, an 8,192-token batching budget and 256 outer-batch prompts. The user requested A100 instead of L4 before any L4 inference launched. This is not a hardware-speed comparison.','',
            'See [README.md](README.md) for the fixed design, [FINDINGS.md](FINDINGS.md) for interpretation, and [MANUAL_REVIEW.md](MANUAL_REVIEW.md) for the bounded manual audit. Raw questions, reserve identities, arrays, model files and generated responses remain on Modal.','']
    (HERE/'RESULTS.md').write_text('\n'.join(lines));print('Wrote RESULTS.md and four PNG/SVG figures, including the separate format audit.')


if __name__=='__main__':main()
