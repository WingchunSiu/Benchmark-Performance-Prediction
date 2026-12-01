"""Registered retrospective selection control using frozen source and query arrays."""
from pathlib import Path
import time
import numpy as np
from core import read,write,sha,score_metrics,primary_error,paired_interval

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
P=read(HERE/'protocol.json')
R=Path(P['run']);OLD=Path(P['parent']);FRESH=Path(P['confirmation'])
SEEDS=P['seeds'];GRID=[1e-5,.0001,.001,.01,.1];GATES=[.001,.01,.1]


def code_hashes():
    paths=[HERE/n for n in ['control.py','selection_study.py','protocol.json']]
    paths += [BASE/n for n in ['core.py','reader_core.py','fitting.py','debug_overestimation.py',
                              'runner.py','moe_confirmation/forecasting.py']]
    return {str(p):sha(p) for p in paths}


def check():
    m=read(R/'prepare.json')
    assert m['code_sha256']==code_hashes(),'Registered code changed'
    assert all(sha(Path(p))==h for p,h in m['frozen_sha256'].items()),'Frozen input changed'
    return m


def prepare(commit):
    from forecasting import fingerprints
    R.mkdir(parents=True,exist_ok=True)
    if (R/'prepare.json').exists(): return check()
    files=fingerprints(OLD)
    fit=read(OLD/'fit.json');heads=read(OLD/'predictor_protocol/heads.json')
    for name,digest in fit['weights_sha256'].items():
        if '/logistic_' in name: files[str(OLD/name)]=digest
    for name,digest in heads['weights_sha256'].items():
        if '__aligned_existing/' in name and name.endswith('.joblib'):
            files[str(OLD/'predictor_protocol'/name)]=digest
    assert sha(OLD/'aligned_readout/query_features.npy')==read(OLD/'predictor_protocol/registration.json')['aligned_features_sha256']
    assert sha(OLD/'aligned_readout/predictions.npz')==heads['original_alignment_sha256']
    assert sha(OLD/'outcomes.npz')==heads['original_outcomes_sha256']
    assert sha(OLD/'predictor_protocol/predictions.npz')==heads['predictions_sha256']
    assert sha(FRESH/'query_features.npy')==read(FRESH/'extract.json')['features_sha256']
    assert sha(FRESH/'predictions.npz')==read(FRESH/'prediction_lock.json')['predictions_sha256']
    assert sha(FRESH/'outcomes.npz')==read(FRESH/'evaluate.json')['hashes']['outcomes']
    for root,names in [(OLD,['query_metadata.json','aligned_readout/query_features.npy','aligned_readout/predictions.npz',
                            'predictor_protocol/predictions.npz','outcomes.npz','manifest.json','predictor_protocol/registration.json']),
                       (FRESH,['query_metadata.json','query_features.npy','predictions.npz','outcomes.npz','manifest.json',
                               'extract.json','prediction_lock.json','evaluate.json'])]:
        for name in names: files[str(root/name)]=sha(root/name)
    assert all(sha(Path(p))==h for p,h in files.items())
    code=code_hashes()
    for filename in code:
        out=R/'code'/Path(filename).relative_to(BASE);out.parent.mkdir(parents=True,exist_ok=True)
        out.write_bytes(Path(filename).read_bytes())
    m=dict(registered_unix=time.time(),code_sha256=code,frozen_sha256=files,
           source_budgets=fit['budgets'],query_counts={k:v['n'] for k,v in P['query_sets'].items()},
           source_only_selection=True,new_fits=0,new_solver_answers=0,scope=P['status'])
    write(R/'prepare.json',m);commit();return m


def augment(scaler,raw):
    return np.column_stack([scaler.transform(raw),np.tile([0,11/13,0],(len(raw),1))]).astype(np.float32)


def averages(y,pp,groups):
    mm=[score_metrics(y,q,groups) for q in pp]
    return {key:float(np.mean([m[key] for m in mm])) for key in ['subject_mae_pp','macro_nll','nll']}


def choose(trials,rule):
    key='macro_nll' if rule=='nll' else 'subject_mae_pp'
    return min(trials,key=lambda r:(r[key],r['c'],r.get('gate_c',0)))


def select(commit):
    import joblib
    check()
    if (R/'select.json').exists(): return read(R/'select.json')
    start=time.monotonic();source=np.load(OLD/'source_arrays.npz')
    raw,y,groups,roles=[source[k] for k in ['features','labels','groups','roles']]
    assert raw.shape==(2183,2048) and np.isin(y,[0,1]).all()
    fit=read(OLD/'fit.json');heads=read(OLD/'predictor_protocol/heads.json')
    choices={};trials={};checks={}
    for budget,counts in P['budgets'].items():
        split=np.load(OLD/'weights'/budget/'split.npz');train,dev=split['train'],split['dev']
        assert len(train)==counts['train'] and len(dev)==counts['dev'] and not set(train)&set(dev)
        assert (roles[train]=='train').all() and (roles[dev]=='dev').all()
        assert set(groups[dev])=={'math','chemistry','engineering'}
        folder=OLD/'weights'/budget;scaler=joblib.load(folder/'scaler.joblib');x=augment(scaler,raw[dev])
        lr=[]
        for c in GRID:
            model=joblib.load(folder/f'logistic_{c}.joblib')
            lr.append(dict(c=c,**averages(y[dev],[model.predict_proba(x)[:,1]],groups[dev])))
        expert_folder=OLD/'predictor_protocol/heads'/f'{budget}__aligned_existing'
        expert_dev={};gate_dev={}
        for seed in SEEDS:
            xx=augment(joblib.load(expert_folder/f'scaler_s{seed}.joblib'),raw[dev])
            for c in GRID:
                models=joblib.load(expert_folder/f'experts_c{c}_s{seed}.joblib')
                expert_dev[seed,c]=np.column_stack([m.predict_proba(xx)[:,1] for m in models])
            for gc in GATES:
                model=joblib.load(expert_folder/f'gate_c{gc}_s{seed}.joblib')
                assert list(model.classes_)==['chemistry','engineering','math']
                gate_dev[seed,gc]=model.predict_proba(xx)
        moe=[];uniform=[]
        for c in GRID:
            uniform.append(dict(c=c,**averages(y[dev],[expert_dev[s,c].mean(1) for s in SEEDS],groups[dev])))
            for gc in GATES:
                pp=[(expert_dev[s,c]*gate_dev[s,gc]).sum(1) for s in SEEDS]
                moe.append(dict(c=c,gate_c=gc,**averages(y[dev],pp,groups[dev])))
        trials[budget]=dict(logistic=lr,domain_moe=moe,uniform_experts=uniform)
        choices[budget]={m:{rule:choose(v,rule) for rule in ['score','nll']} for m,v in trials[budget].items()}
        for rule in ['score','nll']:
            expected=fit['selections'][budget]['logistic'][rule];got=choices[budget]['logistic'][rule]
            checks[f'{budget}/logistic_{rule}_selection_replayed']=got['c']==expected['config_value']
            assert abs(got['subject_mae_pp']-expected['dev_subject_mae_pp'])<1e-8
            assert abs(got['macro_nll']-expected['dev_macro_nll'])<1e-8
        for method in ['domain_moe','uniform_experts']:
            expected=heads['selection'][budget+'__aligned_existing'][method];got=choices[budget][method]['score']
            checks[f'{budget}/{method}_score_selection_replayed']=got['c']==expected['c'] and got.get('gate_c')==expected.get('gate_c')
            assert abs(got['subject_mae_pp']-expected['dev_subject_mae_pp'])<1e-8
            assert abs(got['nll']-expected['dev_nll'])<1e-8
    assert all(checks.values())
    result=dict(locked_unix=time.time(),seconds=time.monotonic()-start,choices=choices,trials=trials,checks=checks,
                query_features_read=False,query_outcomes_read=False,new_fits=0,
                source_arrays_sha256=sha(OLD/'source_arrays.npz'),selection_rule=P['selection']['nll'])
    write(R/'select.json',result);commit();return result


def predict(commit):
    import joblib
    from forecasting import predict as old_predict
    check()
    if (R/'predict.json').exists(): return read(R/'predict.json')
    selected=read(R/'select.json');start=time.monotonic();stats={};diagnostics={}
    for tag,root,feature in [('old637',OLD,OLD/'aligned_readout/query_features.npy'),('fresh396',FRESH,FRESH/'query_features.npy')]:
        raw=np.load(feature);meta=read(root/'query_metadata.json')
        groups=np.array([m['group'] for m in meta]);suites=np.array([m['suite'] for m in meta])
        assert len(raw)==P['query_sets'][tag]['n']==len(meta)
        predictions,_=old_predict(OLD,raw,groups,suites)
        if tag=='old637':
            reference=dict(np.load(OLD/'aligned_readout/predictions.npz'))
            experts=dict(np.load(OLD/'predictor_protocol/predictions.npz'))
        else: reference=dict(np.load(FRESH/'predictions.npz'))
        maximum=0.
        for name,pp in predictions.items():
            if tag=='fresh396' or '__source_' in name: target=reference[name]
            else:
                budget,method,seed=name.split('__')
                if method in ['domain_moe','uniform_experts']: target=experts[f'{budget}__aligned_existing__{method}__{seed}']
                else:
                    method_,rule=method.rsplit('_',1);target=reference[f'{budget}__{method_}__{rule}__{seed}']
            delta=float(np.max(abs(pp-target)));maximum=max(maximum,delta)
            assert np.allclose(pp,target,atol=2e-6,rtol=0),(name,delta)
        diagnostics[tag]={}
        for budget in P['budgets']:
            folder=OLD/'predictor_protocol/heads'/f'{budget}__aligned_existing'
            choices=selected['choices'][budget]
            for seed in SEEDS:
                x=augment(joblib.load(folder/f'scaler_s{seed}.joblib'),raw)
                for method,rule,mode in [('domain_moe','nll','gate'),('uniform_experts','nll','uniform'),
                                         ('domain_moe','score','uniform'),('domain_moe','nll','uniform')]:
                    c=choices[method][rule]
                    ep=np.column_stack([m.predict_proba(x)[:,1] for m in joblib.load(folder/f"experts_c{c['c']}_s{seed}.joblib")])
                    if mode=='gate':
                        gate=joblib.load(folder/f"gate_c{c['gate_c']}_s{seed}.joblib")
                        assert list(gate.classes_)==['chemistry','engineering','math']
                        gp=gate.predict_proba(x)
                    else: gp=np.full(ep.shape,1/3)
                    method_name=method+'_'+rule+('_uniform_same_experts' if method=='domain_moe' and mode=='uniform' else '')
                    name=f'{budget}__{method_name}__s{seed}'
                    predictions[name]=(ep*gp).sum(1)
                    diagnostics[tag][name]={str(s):dict(mean_gate=gp[suites==s].mean(0).tolist(),
                        mean_expert_forecasts=ep[suites==s].mean(0).tolist()) for s in sorted(set(suites))}
        assert len(predictions)==64 and all(np.isfinite(v).all() and ((v>=0)&(v<=1)).all() for v in predictions.values())
        np.savez(R/f'{tag}_predictions.npz',**predictions)
        stats[tag]=dict(n=len(raw),vectors=len(predictions),replayed_vectors=40,maximum_absolute_replay_delta=maximum,
                        predictions_sha256=sha(R/f'{tag}_predictions.npz'))
    result=dict(locked_unix=time.time(),seconds=time.monotonic()-start,sets=stats,diagnostics=diagnostics,
                selection_sha256=sha(R/'select.json'),query_outcomes_read=False,new_fits=0)
    write(R/'predict.json',result);commit();return result


def evaluate(commit):
    from sklearn.metrics import roc_auc_score
    check()
    if (R/'evaluate.json').exists(): return read(R/'evaluate.json')
    start=time.monotonic();selection=read(R/'select.json');lock=read(R/'predict.json')
    assert sha(R/'select.json')==lock['selection_sha256']
    checks=dict(source_selections_replayed=all(selection['checks'].values()),
                selection_before_prediction=selection['locked_unix']<lock['locked_unix'],
                source_only_selection=not selection['query_features_read'] and not selection['query_outcomes_read'],
                labels_not_used_for_prediction=not lock['query_outcomes_read'],no_new_fits=selection['new_fits']==lock['new_fits']==0)
    methods=['logistic_score','logistic_nll','mlp_score','mlp_nll','domain_moe','domain_moe_nll',
             'uniform_experts','uniform_experts_nll','domain_moe_score_uniform_same_experts',
             'domain_moe_nll_uniform_same_experts','source_rate','source_subject_rate']
    pairs={'moe_selection':('domain_moe_nll','domain_moe'),'architecture_nll':('domain_moe_nll','logistic_nll'),
           'routing_nll':('domain_moe_nll','domain_moe_nll_uniform_same_experts'),
           'logistic_selection':('logistic_nll','logistic_score')}
    results={}
    for tag,root in [('old637',OLD),('fresh396',FRESH)]:
        pp=dict(np.load(R/f'{tag}_predictions.npz'));outcomes=np.load(root/'outcomes.npz')
        y=outcomes['y'];meta=read(root/'query_metadata.json')
        suites=np.array([m['suite'] for m in meta]);groups=np.array([m['group'] for m in meta])
        checks[tag+'/count']=len(y)==P['query_sets'][tag]['n'] and len(pp)==64
        checks[tag+'/locked_predictions']=sha(R/f'{tag}_predictions.npz')==lock['sets'][tag]['predictions_sha256']
        checks[tag+'/original_predictions_replayed']=lock['sets'][tag]['replayed_vectors']==40 and lock['sets'][tag]['maximum_absolute_replay_delta']<2e-6
        checks[tag+'/metadata_match']=len(y)==len(meta) and all(
            np.array_equal(outcomes[k],v) for k,v in [('suites',suites),('groups',groups)] if k in outcomes.files)
        checks[tag+'/binary_labels']=bool(np.isin(y,[0,1]).all())
        assert all(checks.values()),checks
        metrics={};summaries={};contrasts={};primary=P['query_sets'][tag]['primary']
        for name,pred in pp.items():
            metrics[name]={}
            for suite in sorted(set(suites)):
                use=suites==suite;m=score_metrics(y[use],pred[use],groups[use])
                m['auroc']=float(roc_auc_score(y[use],pred[use])) if len(set(y[use]))==2 else None
                metrics[name][str(suite)]=m
        for budget in P['budgets']:
            summaries[budget]={};arrays={}
            for method in methods:
                keys=[f'{budget}__{method}'] if method.startswith('source_') else [f'{budget}__{method}__s{s}' for s in SEEDS]
                preds=[pp[k] for k in keys];arrays[method]=preds
                summaries[budget][method]=dict(primary_mae_pp=primary_error(y,preds,suites,primary),
                    primary_by_seed=[primary_error(y,[p],suites,primary) for p in preds],
                    suites={str(s):{k:float(np.mean([metrics[name][str(s)][k] for name in keys]))
                        for k in ['actual','predicted','bias_pp','score_error_pp','subject_mae_pp','nll','brier','auroc']
                        if all(metrics[name][str(s)][k] is not None for name in keys)} for s in sorted(set(suites))})
            contrasts[budget]={}
            for name,(first,second) in pairs.items():
                contrasts[budget][name]=dict(first=first,second=second,
                    primary=paired_interval(y,arrays[first],arrays[second],suites,groups,primary),
                    suites={str(s):paired_interval(y,arrays[first],arrays[second],suites,groups,[s]) for s in sorted(set(suites))})
        results[tag]=dict(official_scores={str(s):dict(n=int((suites==s).sum()),correct=int(y[suites==s].sum()),score=float(y[suites==s].mean())) for s in sorted(set(suites))},
                         summaries=summaries,contrasts=contrasts,all_metrics=metrics)
    fresh=results['fresh396']['contrasts'];old=results['old637']['contrasts']
    conclusion=dict(full_budget_selection_improves_both_sets=all(v['2183']['moe_selection']['primary']['delta_pp']<0 for v in [fresh,old]),
        full_budget_fresh_selection_delta=fresh['2183']['moe_selection']['primary'],
        full_budget_fresh_architecture_delta=fresh['2183']['architecture_nll']['primary'],
        full_budget_fresh_suite_regressions_vs_logistic={s:v['delta_pp'] for s,v in fresh['2183']['architecture_nll']['suites'].items() if v['delta_pp']>1},
        small_budget_selection_delta=fresh['128']['moe_selection']['primary'],
        interpretation='Retrospective mechanism evidence on inspected targets; original prospective results unchanged. End bounded control; no automatic architecture sweep.')
    check()
    result=dict(completed_unix=time.time(),seconds=time.monotonic()-start,sets=results,checks=checks,conclusion=conclusion,
                source_choices=selection['choices'],cost=dict(selection_seconds=selection['seconds'],prediction_seconds=lock['seconds'],
                new_fits=0,new_gpu_seconds=0,new_prefill=0,new_solver_answers=0,new_labels=0),scope=P['status'],
                hashes=dict(selection=sha(R/'select.json'),prediction_lock=sha(R/'predict.json'),registration=sha(R/'prepare.json')))
    write(R/'evaluate.json',result);commit();return result
