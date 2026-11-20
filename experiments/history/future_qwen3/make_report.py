"""Render only measured pilot results; keep privileged teacher separate."""
import json
from math import comb
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
def load(name):return json.loads((ROOT/name).read_text())
def main():
    p=load('protocol.json');fit=load('fit_results.json');test=load('test_results.json');checks=load('integrity_checks.json');manifest=load('manifest.json');scout=load('labels_scout.json')
    methods=test['methods'];figures=ROOT/'figures';figures.mkdir(exist_ok=True)
    names=['constant','tfidf','linear','outcome','smoothing','future','teacher_only'];labels=['Prior','TF-IDF','Linear probe','Outcome MLP','Smoothed MLP','Future + outcome','Teacher-only MLP']
    fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained');values=[methods[n]['brier'] for n in names]
    bars=ax.bar(labels,values,color=['#9ca3af','#9ca3af','#9ca3af','#3b82f6','#60a5fa','#f97316','#fb923c'])
    ax.bar_label(bars,labels=[f'{v:.4f}' for v in values],padding=3,fontsize=9);ax.set_ylabel('Held-out rollout Brier score (lower is better)');ax.set_title('Qwen3-8B: question-only success forecasts');ax.tick_params(axis='x',rotation=20);ax.set_ylim(0,max(values)*1.2);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);fig.savefig(figures/'brier.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.6,5),layout='constrained');pred=np.load(ROOT/'test_predictions.npz');q={r['index']:r['rate'] for r in load('labels_test.json')['rows']};truth=np.array([q[int(i)] for i in pred['ids']])
    for name,color in [('outcome','#3b82f6'),('smoothing','#60a5fa'),('future','#f97316')]:
        order=np.argsort(pred[name]);bins=np.array_split(order,6);ax.plot([pred[name][b].mean() for b in bins],[truth[b].mean() for b in bins],marker='o',label=name,color=color)
    ax.plot([0,1],[0,1],ls='--',color='#6b7280');ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted success',ylabel='Observed success frequency',title='Equal-count calibration bins');ax.legend();ax.grid(alpha=.2);fig.savefig(figures/'calibration.png',dpi=170);plt.close(fig)
    K=p['splits']['test']['samples'];success_counts=np.rint(truth*K).astype(int)
    counts=np.bincount(success_counts,minlength=K+1);mean=truth.mean()
    homogeneous=np.array([len(truth)*comb(K,k)*mean**k*(1-mean)**(K-k) for k in range(K+1)])
    fig,ax=plt.subplots(figsize=(6.6,4.4),layout='constrained');ax.bar(range(K+1),counts,label='Observed question counts',color='#3b82f6');ax.plot(range(K+1),homogeneous,'o--',color='#f97316',label='Same success probability for every question')
    ax.set(xlabel=f'Successful answers out of {K}',ylabel='Number of questions',title='Repeated outcomes: question heterogeneity',xticks=list(range(K+1)));ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);fig.savefig(figures/'repeat_counts.png',dpi=170);plt.close(fig)
    lines=['# Qwen3-8B future-confidence pilot','', '2026-10-21. Exploratory, fixed-policy success forecasting with actual neural-head training. The original solver is frozen.','',
      '## Question and setup','',
      'Does training-only future-confidence supervision improve question-only predictions beyond outcome labels, probability smoothing and matched calibration? No new routing or RL policy is trained.','',
      f"Solver: `{p['model']['id']}` at `{p['model']['revision']}`, bf16 thinking mode; temperature0.6/top-p0.95/top-k20, maximum16384 output tokens, context18432. Formal runtime enables CUDA graphs. This is success under this finite generation budget, not an estimate of unrestricted reasoning capability.",'',
      f"Question pool: `{p['dataset']['id']}` at `{p['dataset']['revision']}`. {manifest['eligible_source_questions']} eligible source questions, {checks['unique_questions']} disjoint local forecasting questions. Published benchmark test questions supply this new local forecasting dataset; these are not official benchmark scores or evidence about the solver's pretraining contamination.",'',
      '| Forecast split | Questions | Answers | Success | Truncated | Mean output tokens |','|---|---:|---:|---:|---:|---:|']
    for split in p['splits']:
        summary=load(f'labels_{split}.json')['summary']['MMLU-Pro'];rows=load(f'labels_{split}.json')['rows'];truncated=sum(s['finish_reason']=='length' for r in rows for s in r['samples'])
        lines.append(f"| {split} | {summary['questions']} | {summary['attempts']} | {summary['success_rate']:.2%} | {truncated} | {summary['mean_output_tokens']:.0f} |")
    amendment=load('budget_amendment.json')
    lines+=['',f"Compute amendment recorded at {amendment['utc']}: after the first completed training chunk took {amendment['observed_generation_seconds']:.1f}s, the original 512/128/256-question plan was reduced to 256/64/128 before reading formal labels or validation/test outcomes. Model, sampling, and learning rules were retained. The original protocol and source selection are archived in `original_larger_plan/`; `budget_amendment.json` records the change."]
    lines+=['','The correct-option annotation and provided source rationales never enter solver or feature-extraction GPU payloads; the question and all answer choices are the normal solver input. Grade the final response after `</think>` by exact option equality; normalize harmless option wrappers. Truncated/no-final responses fail.','',
      '## Task-selection scouts','',
      '| Independent scout | Questions | Attempts | Success | Truncation |','|---|---:|---:|---:|---:|']
    for name,s in scout['summary'].items():lines.append(f"| {name} | {s['questions']} | {s['attempts']} | {s['success_rate']:.2%} | {s['truncation_rate']:.2%} |")
    lines+=['','Scouts are excluded from formal fitting. MATH/Omni scout execution was eager; formal generation uses CUDA graphs. Their timing must not be conflated.','',
      '## What was actually trained','',
      f"Frozen Qwen3 layer24 residual features, fitted training-only PCA128, then LayerNorm→Linear64→GELU→Dropout0.1→Linear1/sigmoid. Each neural head has {fit['head_parameters_per_seed']:,} parameters; selected predictions average three independently initialized heads. The 8B transformer weights are not fine-tuned in this pilot.",'',
      'The post-solution teacher is a separately trained logistic probe. Five-fold question-group cross-fitting produces training-only teacher targets; scaler/PCA are refitted within each teacher fold. Its privileged input is unavailable to the student at inference. Student outcome supervision uses empirical two-rollout rates as noisy Binomial observations, not exact probabilities.','',
      'The new scalar readout is attached to a cached intermediate state; it does not replace the solver\'s vocabulary softmax. Text-only baselines are also fitted to this specific solver\'s outcomes. They are valid fixed-solver controls, but would need new labels or explicit policy conditioning after changing the solver.','',
      f"Validation selected `{fit['selected']['smoothing']}` and `{fit['selected']['future']}`. Future training adds MSE toward out-of-fold teacher probabilities to the same outcome BCE. Teacher-only supervision and equal validation Platt calibration are controls. Layer24 was fixed before formal outcomes, not selected on test.",'',
      '## Held-out forecast results','',
      '| Question-only predictor | Raw Brier ↓ | Calibrated Brier ↓ | Raw NLL ↓ | Raw AUROC ↑ |','|---|---:|---:|---:|---:|']
    for name,label in zip(names,labels):
        r=methods[name];cal=methods[name+'_calibrated'];lines.append(f"| {label} | {r['brier']:.4f} | {cal['brier']:.4f} | {r['nll']:.4f} | {r['auroc']:.3f} |")
    lines+=['','![Held-out Brier](figures/brier.png)','','![Calibration](figures/calibration.png)','','![Repeated outcome counts](figures/repeat_counts.png)','','Repeated success counts are noisy observations, not exact probability labels. The dashed curve is a descriptive homogeneous-probability reference fitted to the test mean; no formal hypothesis-test p-value is claimed.','','## Paired comparisons','', '| Comparison | Brier difference | Exploratory 95% CI |','|---|---:|---:|']
    for name,result in test['comparisons'].items():
        lo,hi=result['question_bootstrap_ci95'];lines.append(f"| {name} | {result['difference']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    teacher=test['post_teacher_after_generation'];delta=test['comparisons']['future_minus_outcome'];lo,hi=delta['question_bootstrap_ci95']
    if hi<0:interpretation='The selected future-supervised head improves raw Brier over outcome-only in this held-out pilot. Calibration and smoothing controls still determine how much of the gain is more than probability regularization.'
    elif lo>0:interpretation='The selected future-supervised head is worse than outcome-only in this held-out pilot. This does not support adopting this distillation recipe at this data budget.'
    else:interpretation='The selected future-supervised head is not clearly better than outcome-only in this held-out pilot; the paired interval spans zero. This run does not establish the proposed improvement.'
    noise=test['noise_floor_diagnostic'];flo=noise['estimated_irreducible_rollout_brier'];flo_low,flo_high=noise['question_bootstrap_ci95']
    lines+=['',interpretation,'',f"The post-generation teacher obtains Brier {teacher['brier']:.4f}, AUROC {teacher['auroc']:.3f}. It has already seen the generated answer and is a privileged diagnostic, not a cheap predictor or a guaranteed upper bound for every student architecture.",'',
      f"Independent repeated outcomes estimate the irreducible question-only rollout Brier as {flo:.4f}, exploratory95%CI [{flo_low:.4f}, {flo_high:.4f}], using S(K−S)/(K(K−1)). The outcome-only head's estimated reducible probability-MSE component is {methods['outcome']['brier']-flo:.4f}. A post-generation teacher can go below this question-only floor by observing realized randomness. The floor is not guaranteed cheaply attainable; finite-sample estimates are uncertain.",'',
      'Intervals resample questions while holding fitted predictors fixed; they exclude training/selection uncertainty and are not adjusted for multiple comparisons. Direct interval estimates against the already-prespecified smoothing/text/prior controls were added before any test grading; `comparison_addendum.json` records their timing. Three heads per candidate are an ensemble, not three independent complete dataset repetitions. Tiny per-category counts are diagnostic only. Full category metrics and completed-only sensitivity are in `test_results.json`.','',
      'A better post-answer predictor does not guarantee better pre-answer supervision: it can observe details of the realized answer that the question-only student cannot recover. An arbitrary teacher probe can also introduce conditional bias. This experiment tests the recipe empirically; it does not establish that future confidence is an unbiased per-question probability target.','',
      '## Validation-only representation diagnostic','',
      'After locking the primary predictors, cached layer12/24/36 features were compared using the same training/validation questions and outcome-head procedure. These are exploratory validation results, not additional test-selected predictors. The primary layer24 test recipe was retained.','',
      '| Layer | Validation linear Brier | Validation outcome MLP Brier | Post-answer teacher Brier |','|---|---:|---:|---:|']
    layer_diagnostic=load('validation_layer_diagnostic.json')
    for layer,values in layer_diagnostic['layers'].items():
        lines.append(f"| {layer} | {values['linear']['validation']['brier']:.4f} | {values['outcome_mlp']['validation']['brier']:.4f} | {values['post_teacher']['validation']['brier']:.4f} |")
    training_diagnostic=load('fit_diagnostics.json')['heads']['outcome']['training_metrics']
    lines+=['',f"The primary outcome head's training Brier is {training_diagnostic['brier']:.4f}, compared with validation Brier {fit['validation']['outcome']['raw']['brier']:.4f}. This is a descriptive generalization gap, not proof that sample size is the only bottleneck.",'',
      '## Qualitative label-quality finding','',
      'Validation question271 presents the element\'s period and periodic-table row as separate choices. The reference accepts only I (row); both Qwen answers choose C (period). The [Royal Society of Chemistry](https://edu.rsc.org/cpd/the-periodic-table/3010823.article) identifies rows as periods, supporting an equivalent-option ambiguity. The primary labels and fitted selection were retained. This single inspected case does not estimate a benchmark error rate. Details and discovery timing are saved in `label_quality_note.json`.','',
      'Consequently, the measured target is reference-checker acceptance under a fixed solver policy. It is not a direct measure of scientific correctness for every item. Subsequent data-quality auditing should be independent of which predictor made errors.','',
      '## Compute, integrity, and limits','',
      f"Recorded generation work including scouts: {checks['recorded_generation_seconds']/60:.1f} H100 minutes; feature-extraction jobs: {checks['recorded_feature_job_seconds']/60:.1f} minutes; generated output tokens: {checks['output_tokens_including_scout']:,}. CPU head training took {fit['training_seconds']:.1f}s. These are measured successful work components, not the Modal bill; startup/idle/network overhead and any interrupted uncommitted work are additional.",'',
      'Verified: no repeated normalized question stems across forecasting splits, no cross-fit question overlap, identical formal generation configuration, model-selection lock before test generation, and test predictions saved before test grading. All raw outputs, exact token IDs, trained head weights, PCA transforms, seeds and hashes are retained.','',
      'Limits: one solver, one main workload, limited labels per question, automated parsing, finite output budget, and one dataset split. No claim of special self-knowledge, algorithmic novelty, preserved long-tail learning, or an RL improvement. A useful predictor can still be valuable without a privileged-self-knowledge advantage.','',
      'Reproduction commands: `README.md`. Planned method details and selection rules: `protocol.json`. Full fitted artifacts: `predictors.joblib`.']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps({'report':str(ROOT/'REPORT.md'),'future_minus_outcome':delta,'interpretation':interpretation},indent=2))

if __name__=='__main__':main()
