"""Matched score-selected heads on aligned, fixed-protocol and learned-protocol features."""
import time
import numpy as np
from core import read,sha,write,score_metrics,primary_error,paired_interval
from reader_core import mixture,candidate_choice

GRID=[1e-5,1e-4,.001,.01,.1]
SEEDS=[467,468,469]
REPRESENTATIONS=['aligned_existing','fixed_protocol','trained_protocol']


def fit_predict(root,dest,p,commit):
    import joblib
    import torch
    from torch import nn
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from fitting import mlp
    if (dest/'heads.json').exists(): return read(dest/'heads.json')
    torch.set_num_threads(4);started=time.monotonic()
    source=np.load(root/'source_arrays.npz');y=source['labels'];groups=source['groups']
    old=dict(np.load(root/'aligned_readout/predictions.npz'))
    baseline=read(root/'fit.json')
    fixed=np.load(dest/'fixed_features.npy',mmap_mode='r')
    aligned=np.concatenate([source['features'],np.load(root/'aligned_readout/query_features.npy')])
    predictions={};selections={};trials={};diagnostics={};fit_times={}
    for budget in p['budgets']:
        split=np.load(root/'weights'/budget/'split.npz');train,dev=split['train'],split['dev']
        assert len(train)==p['budgets'][budget]['train'] and len(dev)==p['budgets'][budget]['dev']
        assert not set(train)&set(dev)
        for rep in REPRESENTATIONS:
            tag=budget+'__'+rep;folder=dest/'heads'/tag;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'summary.json').exists():
                saved=read(folder/'summary.json');selections[tag]=saved['selection'];trials[tag]=saved['trials'];diagnostics[tag]=saved['diagnostics'];fit_times[tag]=saved['seconds']
                predictions.update(dict(np.load(folder/'predictions.npz')));continue
            beginning=time.monotonic()
            raw=np.broadcast_to(aligned,(3,*aligned.shape)) if rep=='aligned_existing' else fixed if rep=='fixed_protocol' else np.load(dest/f'trained_features_{budget}.npy',mmap_mode='r')
            scalers=[StandardScaler().fit(raw[j,train]) for j in range(3)]
            x=[np.column_stack([scalers[j].transform(raw[j]),np.tile([0,11/13,0],(len(aligned),1))]).astype(np.float32) for j in range(3)]
            for j,scaler in enumerate(scalers): joblib.dump(scaler,folder/f'scaler_s{SEEDS[j]}.joblib')
            selected={};trial_rows={};local={};diag={}
            if rep=='aligned_existing':
                for method in ['logistic','mlp']:
                    selected[method]=baseline['selections'][budget][method]['score']
                    for seed in SEEDS: local[f'{tag}__{method}__s{seed}']=old[f'{budget}__{method}__score__s{seed}']
            else:
                rows_=[]
                for c in GRID:
                    mets=[]
                    for j,seed in enumerate(SEEDS):
                        model=LogisticRegression(C=c*2015/len(train),max_iter=3000,tol=1e-5).fit(x[j][train],y[train])
                        assert model.n_iter_.max()<3000
                        joblib.dump(model,folder/f'logistic_c{c}_s{seed}.joblib')
                        mets.append(score_metrics(y[dev],model.predict_proba(x[j][dev])[:,1],groups[dev]))
                    rows_.append(dict(c=c,dev_subject_mae_pp=float(np.mean([m['subject_mae_pp'] for m in mets])),dev_nll=float(np.mean([m['nll'] for m in mets]))))
                selected['logistic']=candidate_choice(rows_);trial_rows['logistic']=rows_
                for j,seed in enumerate(SEEDS):
                    model=joblib.load(folder/f"logistic_c{selected['logistic']['c']}_s{seed}.joblib")
                    local[f'{tag}__logistic__s{seed}']=model.predict_proba(x[j][2183:])[:,1]
                mlp_rows=[]
                for decay in [.0001,.01,.1]:
                    metrics={epoch:[] for epoch in [1,2,4,8,16,32,64,100]}
                    for j,seed in enumerate(SEEDS):
                        torch.manual_seed(seed);rng=np.random.default_rng(seed)
                        model=mlp(2051).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=decay)
                        xx=torch.tensor(x[j][:2183],device='cuda');yy=torch.tensor(y,device='cuda',dtype=torch.float32)
                        for epoch in range(1,101):
                            model.train();order=rng.permutation(train)
                            for offset in range(0,len(order),128):
                                ii=order[offset:offset+128];opt.zero_grad(set_to_none=True)
                                loss=nn.functional.binary_cross_entropy_with_logits(model(xx[ii]).squeeze(-1),yy[ii])
                                assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                            if epoch in metrics:
                                model.eval()
                                with torch.no_grad(): pp=model(xx[dev]).squeeze(-1).sigmoid().cpu().numpy().astype(float)
                                metrics[epoch].append(score_metrics(y[dev],pp,groups[dev]))
                                torch.save({k:v.detach().cpu().clone() for k,v in model.state_dict().items()},folder/f'mlp_d{decay}_e{epoch}_s{seed}.pt')
                        del model,opt,xx,yy;torch.cuda.empty_cache()
                    for epoch,mm in metrics.items():
                        mlp_rows.append(dict(c=decay,epoch=epoch,dev_subject_mae_pp=float(np.mean([m['subject_mae_pp'] for m in mm])),dev_nll=float(np.mean([m['nll'] for m in mm]))))
                selected['mlp']=candidate_choice(mlp_rows);trial_rows['mlp']=mlp_rows;choice=selected['mlp']
                for j,seed in enumerate(SEEDS):
                    model=mlp(2051);model.load_state_dict(torch.load(folder/f"mlp_d{choice['c']}_e{choice['epoch']}_s{seed}.pt",map_location='cpu',weights_only=True));model.eval()
                    with torch.no_grad(): local[f'{tag}__mlp__s{seed}']=model(torch.tensor(x[j][2183:])).squeeze(-1).sigmoid().numpy().astype(float)
            categories=sorted(set(groups[train]));expert_models={};gate_models={};expert_dev={};gate_dev={}
            for j,seed in enumerate(SEEDS):
                for c in GRID:
                    experts=[]
                    for group in categories:
                        use=train[groups[train]==group]
                        expert=LogisticRegression(C=c*2015/len(use),max_iter=3000,tol=1e-5).fit(x[j][use],y[use])
                        assert expert.n_iter_.max()<3000;experts.append(expert)
                    expert_models[j,c]=experts
                    expert_dev[j,c]=np.column_stack([m.predict_proba(x[j][dev])[:,1] for m in experts])
                    joblib.dump(experts,folder/f'experts_c{c}_s{seed}.joblib')
                for gate_c in [.001,.01,.1]:
                    gate=LogisticRegression(C=gate_c*2015/len(train),max_iter=3000,tol=1e-5).fit(x[j][train],groups[train])
                    assert list(gate.classes_)==categories and gate.n_iter_.max()<3000
                    gate_models[j,gate_c]=gate;gate_dev[j,gate_c]=gate.predict_proba(x[j][dev])
                    joblib.dump(gate,folder/f'gate_c{gate_c}_s{seed}.joblib')
            moe_rows=[];uniform_rows=[]
            for c in GRID:
                mm=[score_metrics(y[dev],expert_dev[j,c].mean(1),groups[dev]) for j in range(3)]
                uniform_rows.append(dict(c=c,dev_subject_mae_pp=float(np.mean([m['subject_mae_pp'] for m in mm])),dev_nll=float(np.mean([m['nll'] for m in mm]))))
                for gate_c in [.001,.01,.1]:
                    mm=[score_metrics(y[dev],mixture(expert_dev[j,c],gate_dev[j,gate_c]),groups[dev]) for j in range(3)]
                    moe_rows.append(dict(c=c,gate_c=gate_c,dev_subject_mae_pp=float(np.mean([m['subject_mae_pp'] for m in mm])),dev_nll=float(np.mean([m['nll'] for m in mm]))))
            selected['domain_moe']=candidate_choice(moe_rows);selected['uniform_experts']=candidate_choice(uniform_rows)
            trial_rows['domain_moe']=moe_rows;trial_rows['uniform_experts']=uniform_rows
            metadata=read(root/'query_metadata.json')
            for method in ['domain_moe','uniform_experts']:
                choice=selected[method]
                for j,seed in enumerate(SEEDS):
                    ep=np.column_stack([m.predict_proba(x[j][2183:])[:,1] for m in expert_models[j,choice['c']]])
                    gp=gate_models[j,choice['gate_c']].predict_proba(x[j][2183:]) if method=='domain_moe' else np.full(ep.shape,1/3)
                    local[f'{tag}__{method}__s{seed}']=mixture(ep,gp)
                    diag[method+f'_s{seed}']={suite:dict(categories=categories,
                        mean_gate=gp[[m['suite']==suite for m in metadata]].mean(0).tolist(),
                        mean_expert_forecasts=ep[[m['suite']==suite for m in metadata]].mean(0).tolist())
                        for suite in sorted({m['suite'] for m in metadata})}
            if rep=='trained_protocol':
                joint=np.load(dest/f'joint_predictions_{budget}.npy')
                for j,seed in enumerate(SEEDS): local[f'{tag}__joint_readout__s{seed}']=joint[j]
            np.savez(folder/'predictions.npz',**local)
            result=dict(selection=selected,trials=trial_rows,diagnostics=diag,seconds=time.monotonic()-begin,
                        train_n=len(train),dev_n=len(dev),query_outcomes_read=False)
            write(folder/'summary.json',result);commit()
            predictions.update(local);selections[tag]=selected;trials[tag]=trial_rows;diagnostics[tag]=diag;fit_times[tag]=result['seconds']
            print(dict(stage='heads',budget=budget,representation=rep,seconds=result['seconds'],choices=selected),flush=True)
        for name in ['source_rate','source_subject_rate']: predictions[f'{budget}__{name}']=old[f'{budget}__{name}']
    np.savez(dest/'predictions.npz',**predictions)
    out=dict(locked_unix=time.time(),seconds=time.monotonic()-started,selection=selections,trials=trials,diagnostics=diagnostics,
             fit_times=fit_times,predictions_sha256=sha(dest/'predictions.npz'),prediction_count=len(predictions),
             source_arrays_sha256=sha(root/'source_arrays.npz'),original_outcomes_sha256=sha(root/'outcomes.npz'),
             original_alignment_sha256=sha(root/'aligned_readout/predictions.npz'),query_outcomes_read=False,
             weights_sha256={str(path.relative_to(dest)):sha(path) for path in sorted((dest/'heads').rglob('*')) if path.is_file()})
    write(dest/'heads.json',out);commit();return out


def evaluate(root,dest,p,commit):
    from sklearn.metrics import roc_auc_score
    if (dest/'evaluation.json').exists(): return read(dest/'evaluation.json')
    heads=read(dest/'heads.json');registration=read(dest/'registration.json');readers=read(dest/'readers.json')
    assert sha(dest/'predictions.npz')==heads['predictions_sha256']
    assert sha(root/'outcomes.npz')==registration['original_outcomes_sha256']==heads['original_outcomes_sha256']
    assert sha(root/'results.json')==registration['original_results_sha256']
    assert all(sha(dest/name)==digest for name,digest in heads['weights_sha256'].items())
    y=np.load(root/'outcomes.npz')['y'];meta=read(root/'query_metadata.json')
    suites=np.array([m['suite'] for m in meta]);groups=np.array([m['group'] for m in meta]);primary=['mmlu_near','gpqa_diamond']
    predictions=dict(np.load(dest/'predictions.npz'));metrics={};summaries={};contrasts={}
    for name,pp in predictions.items():
        metrics[name]={}
        for suite in sorted(set(suites)):
            use=suites==suite;m=score_metrics(y[use],pp[use],groups[use]);m['auroc']=float(roc_auc_score(y[use],pp[use]));metrics[name][suite]=m
    for budget in p['budgets']:
        summaries[budget]={};arrays={}
        for rep in REPRESENTATIONS:
            for method in ['logistic','mlp','domain_moe','uniform_experts']+(['joint_readout'] if rep=='trained_protocol' else []):
                name=rep+'/'+method;keys=[f'{budget}__{rep}__{method}__s{s}' for s in SEEDS];pp=[predictions[k] for k in keys];arrays[name]=pp
                summaries[budget][name]=dict(primary_mae_pp=primary_error(y,pp,suites,primary),
                    primary_by_seed=[primary_error(y,[v],suites,primary) for v in pp],
                    suites={suite:{metric:float(np.mean([metrics[k][suite][metric] for k in keys]))
                                    for metric in ['actual','predicted','bias_pp','score_error_pp','subject_mae_pp','nll','brier','auroc']}
                            for suite in sorted(set(suites))})
        for method in ['source_rate','source_subject_rate']:
            pp=[predictions[f'{budget}__{method}']];arrays[method]=pp
            summaries[budget][method]=dict(primary_mae_pp=primary_error(y,pp,suites,primary),suites=metrics[f'{budget}__{method}'])
        pairs=[]
        for method in ['logistic','mlp','domain_moe']:
            pairs += [(f'trained_protocol/{method}',f'fixed_protocol/{method}'),(f'fixed_protocol/{method}',f'aligned_existing/{method}')]
        for rep in REPRESENTATIONS:
            pairs += [(f'{rep}/domain_moe',f'{rep}/{method}') for method in ['logistic','mlp','uniform_experts']]
        contrasts[budget]={}
        for first,second in pairs:
            contrast=dict(primary=paired_interval(y,arrays[first],arrays[second],suites,groups,primary),
                suite_error_deltas={s:float(np.mean([metrics[f'{budget}__'+first.replace('/','__')+f'__s{seed}'][s]['score_error_pp'] for seed in SEEDS])-
                                           np.mean([metrics[f'{budget}__'+second.replace('/','__')+f'__s{seed}'][s]['score_error_pp'] for seed in SEEDS])) for s in sorted(set(suites))})
            if first.endswith('/domain_moe') and second.endswith('/logistic') or (first=='trained_protocol/logistic' and second=='fixed_protocol/logistic'):
                contrast['suite_intervals']={s:paired_interval(y,arrays[first],arrays[second],suites,groups,[s]) for s in ['gpqa_diamond','mmlu_near','mmlu_broad']}
            contrasts[budget][first+'__minus__'+second]=contrast
    old=dict(np.load(root/'aligned_readout/predictions.npz'))
    checks=dict(official_outcomes_unchanged=sha(root/'outcomes.npz')==registration['original_outcomes_sha256'],
        original_results_unchanged=sha(root/'results.json')==registration['original_results_sha256'],
        source_arrays_unchanged=sha(root/'source_arrays.npz')==registration['source_arrays_sha256'],
        aligned_features_unchanged=sha(root/'aligned_readout/query_features.npy')==registration['aligned_features_sha256'],
        backbone_frozen=readers['backbone_frozen'],reader_source_only=readers['source_only_training'],
        heads_source_only=not heads['query_outcomes_read'],prediction_lock_before_this_evaluation=heads['locked_unix']<time.time(),
        cached_baselines_exact=all(np.array_equal(predictions[f'{b}__aligned_existing__{m}__s{s}'],old[f'{b}__{m}__score__s{s}']) for b in p['budgets'] for m in ['logistic','mlp'] for s in SEEDS),
        complete_membership=len(y)==637 and len(metrics)==82,all_outcomes_binary=bool(np.isin(y,[0,1]).all()))
    assert all(checks.values()),checks
    result=dict(completed_unix=time.time(),summaries=summaries,contrasts=contrasts,all_metrics=metrics,
                checks=checks,reader_training=readers,head_selection=heads['selection'],head_diagnostics=heads['diagnostics'],
                cost=dict(reader_seconds=readers['seconds'],head_seconds=heads['seconds'],new_answers=0),
                scope=p['status'],prediction_count=len(metrics),hashes=dict(predictions=sha(dest/'predictions.npz'),outcomes=sha(root/'outcomes.npz')))
    write(dest/'evaluation.json',result);commit();return result
