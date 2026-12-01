"""Score all locked models after the official new-item outcomes exist."""
import time
import numpy as np
from core import read,rows,sha,write,score_metrics,primary_error,paired_interval
from forecasting import SEEDS,BUDGETS


def run(commit):
    import official_io as io
    from sklearn.metrics import roc_auc_score
    import execution as e
    root=e.R;p=e.P;manifest=e.check();lock=e.check_lock()
    if (root/'evaluate.json').exists(): return read(root/'evaluate.json')
    started=time.monotonic();mmlu=read(root/'generate_mmlu.json');gpqa=read(root/'generate_gpqa.json')
    meta=read(root/'query_metadata.json');suites=np.array([m['suite'] for m in meta]);groups=np.array([m['group'] for m in meta])
    io.ROOT=root/'mmlu';ym=io.label_array('qwen17');yg=np.load(root/'gpqa_labels.npy')
    y=np.r_[ym,yg];assert len(y)==396 and np.isin(y,[0,1]).all()
    checks=dict(code_and_frozen_models_unchanged=True,inputs_and_membership_unchanged=True,
        all_fresh_members_preserved=len(meta)==len(y)==sum(p['query_counts'].values()),
        primary_nonempty=all((suites==s).any() for s in p['evaluation']['primary_suites']),
        all_labels_binary=bool(np.isin(y,[0,1]).all()),
        prediction_lock_before_generation=lock['locked_unix']<min(mmlu['started_unix'],gpqa['started_unix']),
        no_outcomes_at_prediction=not lock['new_outcomes_exist'],no_refit=lock['new_fit_count']==0,
        previous_predictions_replayed=lock['parent_replay']['all_match'],
        gpqa_original_scorer_replayed=gpqa['official_replay'],
        gpqa_answers_unchanged=sha(root/'gpqa_answers.json')==gpqa['answers_sha256'],
        gpqa_labels_unchanged=sha(root/'gpqa_labels.npy')==gpqa['labels_sha256'],
        backbone_frozen=read(root/'extract.json')['backbone_frozen'],
        no_old_query_or_protected_overlap=manifest['no_overlap_with_old_query_or_protected_hashes'])
    for category,c in mmlu['categories'].items():
        folder=root/'mmlu/qwen17';answers=read(folder/'answers'/f'{category}.json');state=read(folder/'rng'/f'{category}.json')
        labels=read(folder/'labels'/f'{category}.json');replayed,after=io.replay_author_labels(answers,state['before'])
        checks[category+'/official_score_replayed']=replayed==labels['labels'] and after==state['after'] and sum(replayed)==c['correct']
        checks[category+'/answers_unchanged']=sha(folder/'answers'/f'{category}.json')==c['answers_sha256']
        checks[category+'/labels_unchanged']=sha(folder/'labels'/f'{category}.json')==c['labels_sha256']
    predictions=dict(np.load(root/'predictions.npz'));checks['complete_prediction_matrix']=len(predictions)==40
    assert all(checks.values()),checks
    metrics={};summaries={};contrasts={};primary=p['evaluation']['primary_suites']
    for name,pp in predictions.items():
        metrics[name]={}
        for suite in p['query_counts']:
            use=suites==suite;m=score_metrics(y[use],pp[use],groups[use])
            m['auroc']=float(roc_auc_score(y[use],pp[use])) if len(set(y[use]))==2 else None
            metrics[name][suite]=m
    methods=['logistic_score','logistic_nll','mlp_score','mlp_nll','domain_moe','uniform_experts','source_rate','source_subject_rate']
    for budget in BUDGETS:
        summaries[budget]={};arrays={};contrasts[budget]={}
        for method in methods:
            keys=[f'{budget}__{method}'] if method.startswith('source_') else [f'{budget}__{method}__s{s}' for s in SEEDS]
            pp=[predictions[k] for k in keys];arrays[method]=pp
            summaries[budget][method]=dict(primary_mae_pp=primary_error(y,pp,suites,primary),
                primary_by_seed=[primary_error(y,[q],suites,primary) for q in pp],
                suites={suite:{metric:float(np.mean([metrics[k][suite][metric] for k in keys]))
                               for metric in ['actual','predicted','bias_pp','score_error_pp','subject_mae_pp','nll','brier','auroc']
                               if all(metrics[k][suite][metric] is not None for k in keys)} for suite in p['query_counts']})
        for baseline in ['logistic_score','mlp_score','uniform_experts','logistic_nll']:
            contrasts[budget][baseline]=dict(primary=paired_interval(y,arrays['domain_moe'],arrays[baseline],suites,groups,primary),
                suites={suite:paired_interval(y,arrays['domain_moe'],arrays[baseline],suites,groups,[suite]) for suite in p['query_counts']})
    c=contrasts['2183']['logistic_score'];mmlu_suites=['mmlu_near_fresh','mmlu_broad_fresh']
    conclusion=dict(primary_point_improvement=c['primary']['delta_pp']<0,
                    primary_conditional_confirmation=c['primary']['ci95'][1]<0,
                    mmlu_no_material_point_regression=all(c['suites'][s]['delta_pp']<=1 for s in mmlu_suites),
                    mmlu_one_pp_noninferiority_confirmed={s:c['suites'][s]['ci95'][1]<=1 for s in mmlu_suites})
    sampling={};rng=np.random.default_rng(4671129)
    for suite in p['query_counts']:
        yy=y[suites==suite];sampling[suite]={}
        for budget in [16,32,64,128]:
            if budget>len(yy): continue
            errors=np.array([100*(rng.choice(yy,budget,replace=False).mean()-yy.mean()) for _ in range(5000)])
            sampling[suite][str(budget)]=dict(mae_pp=float(abs(errors).mean()),rmse_pp=float(np.sqrt(np.mean(errors**2))),target_labels=budget)
    np.savez(root/'outcomes.npz',y=y,suites=suites,groups=groups)
    result=dict(completed_unix=time.time(),seconds=time.monotonic()-started,query_counts=p['query_counts'],
                official_scores={s:dict(n=int((suites==s).sum()),correct=int(y[suites==s].sum()),score=float(y[suites==s].mean())) for s in p['query_counts']},
                summaries=summaries,contrasts=contrasts,all_metrics=metrics,checks=checks,conclusion=conclusion,
                direct_target_sampling=sampling,scope=p['scope'],
                cost=dict(prefill=read(root/'extract.json'),prediction_seconds=lock['seconds'],mmlu=mmlu,gpqa=gpqa,new_fit_count=0,new_full_answers=396),
                hashes=dict(predictions=sha(root/'predictions.npz'),outcomes=sha(root/'outcomes.npz'),manifest=sha(root/'manifest.json')))
    write(root/'evaluate.json',result);commit();return result
