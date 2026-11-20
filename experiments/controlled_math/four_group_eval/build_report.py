"""Build a report from aggregate results. Raw questions and predictions stay remote."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
LABEL={'gsm8k':'GSM8K','math_level5':'MATH level 5','mmlu_math':'MMLU math','mmlu_science':'MMLU science'}
METHOD={'final_logistic':'Original final-layer head','layer24_logistic':'Original layer-24 head','length':'Length/count baseline','tfidf':'Word-feature baseline','training_constant':'Training-rate constant'}

def read(name): return json.loads((HERE/name).read_text())
def pct(x): return f'{100*x:.2f}%'
def pp(x): return f'{100*x:+.1f}'
def interval(xs): return '['+', '.join(pp(x) for x in xs)+']'

def historical_section(hist):
    lines=['## Earlier evaluations','',
      'These results reuse previously studied tests. They are a retrospective audit, not new independent evidence.','',
      '| Evaluation | Questions | Question-weighted NLL | Equal-group NLL | Probability-average score MAE | Threshold-at-0.5 score MAE |',
      '|---|---:|---:|---:|---:|---:|']
    for name,run in hist.items():
        m=run['metrics']['final_logistic']
        threshold=sum(abs(r['hard_threshold_forecast_error']) for r in m['groups'].values())/len(m['groups'])
        lines.append(f"| {name} | {m['questions']} | {m['nll']:.4f} | {m['equal_group_nll']:.4f} | {100*m['equal_group_mean_absolute_forecast_error']:.2f} pp | {100*threshold:.2f} pp |")
    lines+=['','The first test uses seven topic/source groups in this audit. Its equal-group NLL is not the original question-weighted NLL. The broader test uses nine panels; the later test uses five.','']
    lines+=['| Earlier broader-test group | Predicted | Observed | Error | 95% question interval for error |',
      '|---|---:|---:|---:|---|']
    for g,r in hist['broader']['metrics']['final_logistic']['groups'].items():
        lines.append(f"| {g} | {pct(r['mean_raw_prediction'])} | {pct(r['observed'])} | {pp(r['forecast_error'])} pp | {interval(r['forecast_error_ci95'])} pp |")
    return lines+['']

def main():
    hist=read('historical_review.json')
    lines=['# Fixed-head evaluation — November 6, 2026','',
      'The answering model is the pinned Qwen3-8B, in non-thinking mode. The primary predictor is the original final-layer logistic head trained on 2,396 mathematics questions.','',
      'No predictor was trained, calibrated, or selected during this evaluation. The paused 8,000-question expansion was not resumed.','']
    if not (HERE/'evaluate.json').exists():
        lines+=['New evaluation is pending. The question set is fixed: 800 questions, with two answers per question.','']
        lines+=historical_section(hist)
        (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
        return
    data=read('evaluate.json'); m=data['metrics']['final_logistic']; groups=m['groups']
    lines+=['## New fixed question set','',
      f"The run contains {data['manifest']['questions']} questions and {data['manifest']['answers']} generated answers. Each group has 200 questions. MMLU has 50 questions per subject. The two MMLU groups use the same four-choice prompt template.",'',
      'Scores describe these fixed project subsets. They are not official full-benchmark scores.','',
      'Question selection and all predictions were saved before answer generation. Official source revisions and file hashes are recorded in `prepare.json`. Exact text matches with the recorded controlled training, development, evaluations, and pilots were excluded.','',
      'The benchmark families were known before this run. Historical public MMLU data were used in other project experiments. This run adds new controlled-policy outcomes, not new-source evidence.','',
      '| Group | Predicted success | Observed success | Error | 95% question interval for error | Rollout SE, fixed questions |',
      '|---|---:|---:|---:|---|---:|']
    for g,r in groups.items():
        se=r['fixed_question_rollout_standard_error']
        lines.append(f"| {LABEL[g]} | {pct(r['mean_raw_prediction'])} | {pct(r['observed'])} | {pp(r['forecast_error'])} pp | {interval(r['forecast_error_ci95'])} pp | {100*se:.2f} pp |")
    lines+=['','Positive error means overestimation. The score forecast uses raw probabilities. NLL and Brier use the existing [0.005, 0.995] bounds.','',
      '![Evaluation overview]('+str(HERE/'evaluation_overview.png')+')','',
      'Question intervals resample whole questions and preserve repeated answers. MMLU resampling preserves subject allocation. These intervals concern the source populations represented by the selected questions. The separate rollout SE estimates sampling error for the exact fixed questions, assuming independent answers. It is not a grading-error estimate.','',
      '## Probability quality and baselines','',
      '| Fixed method | Equal-group NLL | Brier | Mean absolute group score error |',
      '|---|---:|---:|---:|']
    for name,result in data['metrics'].items():
        lines.append(f"| {METHOD[name]} | {result['equal_group_nll']:.4f} | {result['equal_group_brier']:.4f} | {100*result['equal_group_mean_absolute_forecast_error']:.2f} pp |")
    lines+=['','| Group | Final-head NLL | Constant NLL | Paired NLL difference, 95% interval | AUROC, 95% interval | Failed answers |',
      '|---|---:|---:|---|---|---:|']
    for g,r in groups.items():
        c=data['metrics']['training_constant']['groups'][g]
        auc='undefined' if r['auroc'] is None else f"{r['auroc']:.3f} [{r['auroc_ci95'][0]:.3f}, {r['auroc_ci95'][1]:.3f}]"
        ci=r['nll_difference_ci95']
        lines.append(f"| {LABEL[g]} | {r['nll']:.4f} | {c['nll']:.4f} | {r['nll_difference_vs_training_constant']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | {auc} | {r['failures']} / {r['answers']} |")
    lines+=['','Negative NLL difference favors the final-layer head. AUROC intervals use 500 whole-question bootstrap draws. They do not include predictor training variation.','',
      '## Task-level probability and aggregate score','',
      '| Group | Probability-average forecast | Hard-threshold forecast | Observed score | First-answer-only observed score |',
      '|---|---:|---:|---:|---:|']
    for g,r in groups.items():
        lines.append(f"| {LABEL[g]} | {pct(r['mean_raw_prediction'])} | {pct(r['hard_threshold_mean'])} | {pct(r['observed'])} | {pct(r['first_outcome_observed'])} |")
    lines+=['','The hard-threshold forecast counts predictions above 0.5. It is a descriptive comparator. The first-answer calculation reuses one pre-specified answer per question. It is a sampling sensitivity check, not a new trained predictor.','',
      '## Within-group risk ranking','',
      '| Group | Predicted-risk quartile, lowest success first | Mean predicted success | Observed success | Questions |',
      '|---|---:|---:|---:|---:|']
    for g,r in groups.items():
        for q in r['risk_quartiles']:
            lines.append(f"| {LABEL[g]} | {q['quartile']} | {pct(q['predicted'])} | {pct(q['observed'])} | {q['questions']} |")
    lines+=['','Quartiles are formed from predictions only, within each group. The per-question labels do not select the bins. Quartile differences are descriptive and have not been used for fitting.','',
      '## Outcome quality','',
      '| Group | Answers | Truncated | Unparsed final answer | Missing box | Percent-unit corrections | Canonical MC disagreements / checked |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for g,q in data['quality'].items():
        canonical=f"{q.get('canonical_grading_disagreements',0)} / {q.get('canonical_choices',0)}" if g.startswith('mmlu_') else '—'
        lines.append(f"| {LABEL[g]} | {q['answers']} | {q.get('truncated',0)} | {q.get('unparsed',0)} | {q.get('missing_box',0)} | {q.get('percent_unit_fixed',0)} | {canonical} |")
    lines+=['','Truncated and unparsed answers remain in the score under the original policy. Canonical MMLU answers are independently checked with direct option-letter comparison. Parser agreement does not establish that every source reference is correct.','']
    if (HERE/'manual_audit.md').exists(): lines+=['A bounded manual review is recorded in `manual_audit.md`.','']
    if (HERE/'reference_sensitivity.json').exists():
        sensitivity=read('reference_sensitivity.json')
        lines+=['## Source-context sensitivity','',
          'The manual review flagged one ring-convention question and one chemistry question with an absent instruction. These are ambiguity flags, not demonstrated parser errors. The primary 800-question official-label result is retained.','',
          '| Group | Primary questions | Sensitivity questions | Primary score error | Sensitivity score error |',
          '|---|---:|---:|---:|---:|']
        for g,s in sensitivity['results'].items():
            a=s['primary_all']; b=s['sensitivity_excluding_flags']
            lines.append(f"| {LABEL[g]} | {a['questions']} | {b['questions']} | {pp(a['methods']['final_logistic']['forecast_error'])} pp | {pp(b['methods']['final_logistic']['forecast_error'])} pp |")
        lines+=['','The post-hoc exclusion is applied to every frozen method. It changes each affected MMLU mean error by less than 0.5 pp. Hard-math results are unchanged. The remaining questions receive equal weight; the affected MMLU subject has 49 questions instead of 50. The eight-outcome audit does not estimate the prevalence of reference issues.','']
    if (HERE/'subgroup_audit.json').exists():
        sub=read('subgroup_audit.json')
        lines+=['## Predefined subjects and topics','',
          '| Group | Subject/topic | Questions | Predicted | Observed | Error | 95% question interval |',
          '|---|---|---:|---:|---:|---:|---|']
        for r in sub['subgroups'].values():
            if r['group']=='gsm8k': continue
            s=r['methods']['final_logistic']
            lines.append(f"| {LABEL[r['group']]} | {r['topic']} | {r['questions']} | {pct(s['predicted'])} | {pct(r['observed'])} | {pp(s['forecast_error'])} pp | {interval(s['forecast_error_ci95'])} pp |")
        lines+=['','These metadata groups were fixed before grading. Intervals are pointwise and sample sizes are smaller than the main panels. No subgroup result selects or changes the predictor.','']
    if (HERE/'feature_audit.json').exists():
        audit=read('feature_audit.json')
        lines+=['## Training data and feature diagnostics','',
          '| Training cohort | Questions | Successful answers | Failed answers | Questions with a failure |',
          '|---|---:|---:|---:|---:|']
        for cohort,r in audit['training'].items():
            lines.append(f"| {cohort} | {r['questions']} | {r['successes']} | {r['failures']} | {r['questions_with_failure']} |")
        lines+=['','Class imbalance and topic coverage are separate. Natural high success is not itself a defect. This evaluation does not test a balancing intervention.','',
          '| New group | Standardized feature RMS, mean | Nearest training cosine similarity, mean |',
          '|---|---:|---:|']
        for key,r in audit['groups'].items():
            if key.startswith('new|'):
                lines.append(f"| {LABEL[key.split('|',1)[1]]} | {r['mean_standardized_feature_rms']:.3f} | {r['nearest_training_cosine_similarity_mean']:.3f} |")
        lines+=['','Distances are descriptive. They do not establish that representation shift caused score errors. The layer-24 and final-layer heads also use different regularization settings, so their comparison does not isolate a layer effect.','']
    lines+=historical_section(hist)
    lines+=['## What this run establishes','',
      '- It measures the fixed predictor on additional questions under the recorded answering policy.',
      '- It compares aggregate score error with probability quality and within-group ranking.',
      '- It expands the small same-format MMLU diagnostic to 200 questions per domain group.',
      '- It records associations with training coverage and feature distances. These associations are not causal explanations.',
      '- It does not test a smaller solver, a new checkpoint, training-data rebalancing, a new head, or a new calibration method.','',
      'No choice of predictor, representation, or training recipe was made from the new test labels.','',
      '## Artifacts','',
      '- `protocol.json`, `prepare.json`: fixed settings, source versions, exclusions and hashes.',
      '- `evaluate.json`: new aggregate results and grading diagnostics.',
      '- `historical_review.json`: retrospective metrics on the earlier tests.',
      '- `feature_audit.json`: training counts and descriptive feature diagnostics.',
      '- `subgroup_audit.json`: predefined subject/topic summaries.',
      '- `reference_flags.json`, `reference_sensitivity.json`, `manual_audit.md`: bounded reference-context review and separate sensitivity.',
      f"- Remote run: `{data['manifest'].get('run','/runs/cs467-evaluation-20261106-v1')}`.",
      '- Raw questions, responses, model weights and feature arrays remain on the Modal volume.','']
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    plot(data)

def plot(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    groups=data['metrics']['final_logistic']['groups']; keys=list(groups)
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    pos=np.arange(len(keys)); pred=np.array([groups[g]['mean_raw_prediction'] for g in keys])*100
    obs=np.array([groups[g]['observed'] for g in keys])*100
    obs_ci=np.array([groups[g]['observed_ci95'] for g in keys])*100
    axes[0].scatter(pos-.08,pred,color='#2c5282',label='Predicted',s=45)
    axes[0].errorbar(pos+.08,obs,yerr=np.maximum(0,np.vstack([obs-obs_ci[:,0],obs_ci[:,1]-obs])),fmt='o',color='#c05621',capsize=4,label='Observed, 95% question interval')
    axes[0].set_xticks(pos,[LABEL[g] for g in keys],rotation=20,ha='right'); axes[0].set_ylim(0,103)
    axes[0].set_ylabel('Success (%)'); axes[0].set_title('Fixed final-layer predictor'); axes[0].legend(fontsize=8)
    colors=['#2c5282','#c05621','#2f855a','#805ad5']
    for g,color in zip(keys,colors):
        qs=groups[g]['risk_quartiles']
        axes[1].plot([100*q['predicted'] for q in qs],[100*q['observed'] for q in qs],'o-',label=LABEL[g],color=color)
    axes[1].plot([0,100],[0,100],'--',color='gray',linewidth=1)
    axes[1].set(xlim=(0,103),ylim=(0,103),xlabel='Mean predicted success (%)',ylabel='Observed success (%)',title='Within-group prediction quartiles')
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',alpha=.2)
    fig.savefig(HERE/'evaluation_overview.png',dpi=180)
    plt.close(fig)

if __name__=='__main__': main()
