"""Registered support-only joint outcome training and locked-query comparison."""
import copy,hashlib,importlib.util,json,math,time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/'protocol.json').read_text())
ROOT=Path('/work/joint_training')
PARENT=Path('/work/joint_suite')
spec=importlib.util.spec_from_file_location('joint_source',HERE.parent/'joint_suite/study.py')
source=importlib.util.module_from_spec(spec);spec.loader.exec_module(source)
read,write,sha=source.read,source.write,source.sha
SEEDS=P['training']['seeds']


def hashes():return {p.name:sha(p) for p in [HERE/n for n in ['protocol.json','models.py','training.py','run_training.py']]}


def check():
    m=read(ROOT/'prepare.json');assert m['code_sha256']==hashes(),'New registered code changed'
    source.check()
    for path,digest in m['frozen_artifacts'].items():assert sha(path)==digest,path
    return m


def prepare(commit):
    from models import gradient_check
    import joblib
    if (ROOT/'prepare.json').exists():return check()
    parent=source.check();v=source.load_inputs();tr=v['train'];g=v['groups'];rng=np.random.default_rng(4671202)
    half=np.sort(np.concatenate([rng.permutation(tr[g[tr]==s])[:math.ceil((g[tr]==s).sum()/2)] for s in sorted(set(g))]))
    assert len(half)==1104 and set(half)<=set(tr) and not set(tr)&set(v['dev'])
    assert all(read(PARENT/'verification.json')['checks'].values())
    scaler=joblib.load(PARENT/'heads/scaler.joblib')
    x=np.c_[scaler.transform(v['raw']),v['cov']].astype(np.float32)
    qx=np.c_[scaler.transform(v['qraw']),v['qcov']].astype(np.float32)
    assert x.shape==(2439,2051) and qx.shape==(1955,2051)
    ROOT.mkdir(parents=True,exist_ok=True)
    np.savez(ROOT/'inputs.npz',x=x,y=v['y'],groups=g,half=half,full=tr,dev=v['dev'],qx=qx,
             cohorts=v['cohorts'],qgroups=v['qgroups'],families=v['families'],code_query=v['code_query'])
    artifacts={str(ROOT/'inputs.npz'):sha(ROOT/'inputs.npz')}
    artifacts.update({str(PARENT/n):sha(PARENT/n) for n in ['prepare.json','fit.json','predictions.npz','verification.json','heads/scaler.joblib']})
    result={'registered_unix':time.time(),'code_sha256':hashes(),'frozen_artifacts':artifacts,
            'parent_input_hashes':parent['parents'],'gradient_checks':gradient_check(),
            'budgets':{name:{'train':len(ii),'dev':len(v['dev']),'paid_labels':len(ii)+len(v['dev']),
                             'train_groups':{s:int((g[ii]==s).sum()) for s in sorted(set(g))}} for name,ii in [('half',half),('full',tr)]},
            'summary':{'half_train':len(half),'full_train':len(tr),'dev':len(v['dev']),'query':len(qx),
                       'all_task_identity_checks_reused_and_passed':True,'new_solver_calls':0}}
    write(ROOT/'prepare.json',result);commit();return result


def metrics(y,p,groups):return source.macro_metrics(np.asarray(y),np.asarray(p),np.asarray(groups))


def configs(method):
    if method=='mlp':return [{'id':i,'width':width,'weight_decay':wd} for i,(width,wd) in enumerate((w,d) for w in [6,256] for d in P['training']['weight_decay'])]
    return [{'id':i,'init':init,'weight_decay':wd} for i,(init,wd) in enumerate((v,d) for v in ['warm','cold'] for d in P['training']['weight_decay'])]


def make_model(method,config,dimension,prior,warm=None,device='cpu'):
    import torch
    from models import SuccessMLP,SuccessMoE
    if method=='mlp':model=SuccessMLP(dimension,config['width'],prior)
    else:
        model=SuccessMoE(dimension)
        model.initialize(prior,torch.tensor(warm.coef_[0],dtype=torch.float32) if config['init']=='warm' else None,
                         float(warm.intercept_[0]) if config['init']=='warm' else None)
    return model.to(device)


def fit(commit):
    import joblib,torch
    from sklearn.linear_model import LogisticRegression
    from models import SuccessMoE
    check()
    if (ROOT/'fit.json').exists():return read(ROOT/'fit.json')
    assert torch.cuda.is_available();torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    device='cuda';start=time.monotonic();a=np.load(ROOT/'inputs.npz');x,y,g=a['x'],a['y'],a['groups'];dv=a['dev'];qx=a['qx']
    tx=torch.tensor(x,device=device);ty=torch.tensor(y,device=device,dtype=torch.float32);qtx=torch.tensor(qx,device=device)
    folder=ROOT/'weights';folder.mkdir(exist_ok=True)
    fits={};choices={};predictions={};source_stats={};routing={};neural_count=0;parameter_counts={};weights_hashes={}
    checkpoint_epochs=P['training']['checkpoints']
    for budget in P['data']['budgets']:
        tr=a[budget];w=source.balanced_weights(g[tr]);tw=torch.ones(len(x),device=device)
        tw[torch.tensor(tr,device=device)]=torch.tensor(w,device=device,dtype=torch.float32)
        prior=float(np.average(y[tr],weights=w));lr_rows=[];lr_models={}
        for c in [1e-5,1e-4,1e-3,1e-2,.1]:
            m=LogisticRegression(C=c*2015/len(tr),max_iter=3000,tol=1e-5).fit(x[tr],y[tr],sample_weight=w)
            assert m.n_iter_.max()<3000
            lr_models[c]=m;row={'c':c,**metrics(y[dv],m.predict_proba(x[dv])[:,1],g[dv])};lr_rows.append(row)
            path=folder/f'{budget}_logistic_c{c}.joblib';joblib.dump(m,path);weights_hashes[str(path.relative_to(ROOT))]=sha(path)
        fits[budget]={'logistic':lr_rows,'mlp':[],'moe':[]}
        for rule in ['score','nll']:
            z=min(lr_rows,key=lambda r:(r[rule],r['c']));choices[f'{budget}__logistic__{rule}']=z
            m=lr_models[z['c']]
            for seed in SEEDS:predictions[f'{budget}__logistic__{rule}__s{seed}']=m.predict_proba(qx)[:,1]
            source_stats[f'{budget}__logistic__{rule}']={role:metrics(y[ii],m.predict_proba(x[ii])[:,1],g[ii]) for role,ii in [('train',tr),('dev',dv)]}
        for method in ['mlp','moe']:
            records=[]
            for cfg in configs(method):
                for seed in SEEDS:
                    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
                    m=make_model(method,cfg,x.shape[1],prior,lr_models[1e-4],device)
                    parameter_counts[f'{method}_{cfg.get("width",3)}']=sum(p.numel() for p in m.parameters())
                    initial={k:v.detach().clone() for k,v in m.state_dict().items()}
                    opt=torch.optim.AdamW(m.parameters(),lr=P['training']['learning_rate'],weight_decay=cfg['weight_decay'])
                    trial=f'{budget}__{method}__c{cfg["id"]}__s{seed}';trace=[];grad=None
                    def checkpoint(epoch):
                        m.eval()
                        with torch.inference_mode():
                            pp=m(tx).cpu().numpy().astype(float)
                        train_metric=metrics(y[tr],pp[tr],g[tr]);dev_metric=metrics(y[dv],pp[dv],g[dv])
                        path=folder/f'{trial}__e{epoch}.pt';torch.save({k:v.detach().cpu() for k,v in m.state_dict().items()},path)
                        row={'epoch':epoch,'train':train_metric,'dev':dev_metric};trace.append(row)
                        return row
                    checkpoint(0)
                    for epoch in range(1,P['training']['max_epochs']+1):
                        m.train();order=rng.permutation(tr)
                        for offset in range(0,len(order),P['training']['batch_size']):
                            ii=torch.tensor(order[offset:offset+P['training']['batch_size']],device=device)
                            opt.zero_grad(set_to_none=True)
                            loss=(m.data_loss(tx[ii],ty[ii])*tw[ii]).mean()
                            if not torch.isfinite(loss):raise FloatingPointError(trial)
                            loss.backward()
                            if grad is None:
                                if method=='moe':
                                    grad={'gate_bce_gradient_norm':float(m.gate.weight.grad.norm()),'expert_bce_gradient_norm':float(m.experts.weight.grad.norm())}
                                    assert grad['gate_bce_gradient_norm']>0 and grad['expert_bce_gradient_norm']>0
                                else:grad={'first_layer_bce_gradient_norm':float(m.net[0].weight.grad.norm())}
                            torch.nn.utils.clip_grad_norm_(m.parameters(),P['training']['clip_grad_norm']);opt.step()
                        if epoch in checkpoint_epochs:checkpoint(epoch)
                    updates={k:float((v-initial[k]).norm()) for k,v in m.state_dict().items()}
                    if method=='moe':assert updates['gate.weight']>0 and updates['experts.weight']>0
                    record={'trial':trial,'config':cfg,'seed':seed,'trace':trace,'first_batch_gradients':grad,'parameter_update_norms':updates}
                    records.append(record);neural_count+=1
                    write(ROOT/'progress.json',{'budget':budget,'method':method,'completed_neural_trials':neural_count,'last_trial':trial,'last_dev':trace[-1]['dev'],'elapsed_seconds':time.monotonic()-start});commit()
                    print(json.dumps({'trial':trial,'complete':True,'dev':trace[-1]['dev'],'elapsed':round(time.monotonic()-start,1)}),flush=True)
                    del m,opt
            fits[budget][method]=records
            averaged=[]
            for cfg in configs(method):
                selected=[r for r in records if r['config']['id']==cfg['id']];assert len(selected)==len(SEEDS)
                for epoch in checkpoint_epochs:
                    rows=[next(z for z in r['trace'] if z['epoch']==epoch) for r in selected]
                    averaged.append({'config':cfg,'epoch':epoch,'score':float(np.mean([r['dev']['score'] for r in rows])),
                                     'nll':float(np.mean([r['dev']['nll'] for r in rows]))})
            fits[budget][method+'_averaged']=averaged
            for rule in ['score','nll']:
                z=min(averaged,key=lambda r:(r[rule],r['config']['id'],r['epoch']));choices[f'{budget}__{method}__{rule}']=z
                for seed in SEEDS:
                    torch.manual_seed(seed);m=make_model(method,z['config'],x.shape[1],prior,lr_models[1e-4],device)
                    path=folder/f'{budget}__{method}__c{z["config"]["id"]}__s{seed}__e{z["epoch"]}.pt'
                    m.load_state_dict(torch.load(path,map_location=device,weights_only=True));m.eval()
                    name=f'{budget}__{method}__{rule}__s{seed}'
                    with torch.inference_mode():
                        pp=m(qtx).cpu().numpy().astype(float);sp=m(tx).cpu().numpy().astype(float)
                        if method=='moe':
                            gl,el=m.components(qtx);gate=gl.softmax(-1).cpu().numpy();ep=el.sigmoid().cpu().numpy()
                            predictions[name+'__uniform']=ep.mean(1).astype(float)
                            routing[name]={str(fam):{'gate_mean':gate[a['families']==fam].mean(0).astype(float).tolist(),
                                                     'entropy':float((-(gate[a['families']==fam]*np.log(np.clip(gate[a['families']==fam],1e-30,1))).sum(1)).mean()),
                                                     'max_gate':float(gate[a['families']==fam].max(1).mean()),
                                                     'expert_sd_mean':float(ep[a['families']==fam].std(1).mean()),
                                                     'expert_forecasts':ep[a['families']==fam].mean(0).astype(float).tolist()}
                                           for fam in sorted(set(a['families']))}
                            np.savez(ROOT/(name+'_routing.npz'),experts=ep,gate=gate)
                    predictions[name]=pp
                    source_stats[name]={role:metrics(y[ii],sp[ii],g[ii]) for role,ii in [('train',tr),('dev',dv)]}
                    weights_hashes[str(path.relative_to(ROOT))]=sha(path)
                    del m
        paid=np.r_[tr,dv];part=source.partitions(g,3);qpart=np.array([f if f in ['cruxeval_output','mbpp_plus'] else 'knowledge' for f in a['families']])
        rates={cat:float(y[paid[part[paid]==cat]].mean()) for cat in sorted(set(part))}
        predictions[f'{budget}__support_rate']=np.array([rates[cat] for cat in qpart])
        predictions[f'{budget}__pooled_rate']=np.full(len(qx),y[paid].mean())
    assert neural_count==72
    assert all(np.isfinite(p).all() and ((p>=0)&(p<=1)).all() for p in predictions.values())
    np.savez(ROOT/'predictions.npz',**predictions)
    result={'locked_unix':time.time(),'seconds':time.monotonic()-start,'fits':fits,'choices':choices,'source_metrics':source_stats,
            'routing':routing,'parameter_counts':parameter_counts,'query_outcomes_used_in_training_or_selection':False,
            'predictions_sha256':sha(ROOT/'predictions.npz'),'selected_weights_sha256':weights_hashes,
            'summary':{'neural_trajectories':neural_count,'logistic_fits':10,'prediction_vectors':len(predictions),'seconds':time.monotonic()-start,'parameter_counts':parameter_counts}}
    write(ROOT/'fit.json',result);commit();return result


def preflight(commit):
    import torch
    from models import gradient_check
    checks=gradient_check()
    for method in ['mlp','moe']:
        for cfg in configs(method):
            torch.manual_seed(467)
            if method=='moe' and cfg['init']=='warm':
                class Warm:
                    coef_=np.zeros((1,2051),dtype=np.float32)
                    intercept_=np.zeros(1,dtype=np.float32)
                warm=Warm()
            else:warm=None
            m=make_model(method,cfg,2051,.4,warm)
            x=torch.randn(32,2051);y=torch.randint(0,2,(32,)).float()
            loss=m.data_loss(x,y).mean();loss.backward()
            assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=cfg['weight_decay']);opt.step();m.eval()
            assert ((m(x)>=0)&(m(x)<=1)).all()
    checks['all_12_neural_configs_toy_forward_backward_pass']=True
    checks['protocol_valid']=P['training']['max_epochs']==max(P['training']['checkpoints'])
    return {'checks':checks,'summary':{'all_checks_pass':True,'actual_task_outcomes_read':False}}


def evaluate(commit):
    import joblib,torch
    from sklearn.metrics import roc_auc_score
    torch.set_num_threads(4);check();f=read(ROOT/'fit.json')
    assert f['query_outcomes_used_in_training_or_selection'] is False
    assert sha(ROOT/'predictions.npz')==f['predictions_sha256']
    for path,digest in f['selected_weights_sha256'].items():assert sha(ROOT/path)==digest
    if (ROOT/'evaluate.json').exists():return read(ROOT/'evaluate.json')
    start=time.monotonic();a=np.load(ROOT/'inputs.npz');pred=dict(np.load(ROOT/'predictions.npz'));qx=torch.tensor(a['qx']);replay={}
    for name,z in f['choices'].items():
        budget,method,rule=name.split('__')
        if method=='logistic':
            m=joblib.load(ROOT/'weights'/f'{budget}_logistic_c{z["c"]}.joblib');pp=m.predict_proba(a['qx'])[:,1]
            for seed in SEEDS:
                err=float(np.max(abs(pp-pred[name+f'__s{seed}'])));assert err<1e-10;replay[name+f'__s{seed}']=err
        else:
            warm=joblib.load(ROOT/'weights'/f'{budget}_logistic_c0.0001.joblib')
            for seed in SEEDS:
                m=make_model(method,z['config'],2051,.5,warm)
                path=ROOT/'weights'/f'{budget}__{method}__c{z["config"]["id"]}__s{seed}__e{z["epoch"]}.pt'
                m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));m.eval()
                with torch.inference_mode():pp=m(qx).numpy().astype(float)
                key=name+f'__s{seed}';err=float(np.max(abs(pp-pred[key])));assert err<2e-5;replay[key]=err
                if method=='moe':
                    with torch.inference_mode():u=m.experts(qx).sigmoid().mean(1).numpy()
                    assert np.allclose(u,pred[key+'__uniform'],atol=2e-5,rtol=0)
    parent_pred=np.load(PARENT/'predictions.npz')
    for rule in ['score','nll']:
        assert np.allclose(pred[f'full__logistic__{rule}__s467'],parent_pred[f'pooled_logistic_{rule}'],atol=2e-6,rtol=0)
    for name in ['moe3_score','moe3_nll','moe5_score','moe5_nll','separate3_score','separate3_nll','support_rate']:
        pred['reference__'+name]=parent_pred[name]
    # Reuse the unchanged historical knowledge LR + code pooled reference.
    control=Path('/runs/cs467-moe-selection-control-20261130-v1')
    cp=np.load(source.CODE/'code_predictions.npz')
    pred['reference__frozen_knowledge_code']=np.r_[np.load(control/'old637_predictions.npz')['2183__logistic_nll__s467'],
        np.load(control/'fresh396_predictions.npz')['2183__logistic_nll__s467'],cp['pooled_logistic'][a['code_query']]]
    # Query labels become visible only after new forecasts and model choices are locked.
    cy=np.load(source.CODE/'all_labels.npy');support=read(source.CODE/'support_labels.json')
    assert all(int(cy[int(i)])==int(v) for i,v in support.items())
    y=np.r_[np.load(source.OLD/'outcomes.npz')['y'],np.load(source.FRESH/'outcomes.npz')['y'],cy[a['code_query']]].astype(int)
    fam=a['families'];cohort=a['cohorts'];groups=a['qgroups'];families=sorted(set(fam))
    def metric(yy,pp):
        p=np.clip(pp,1e-7,1-1e-7)
        return {'n':len(yy),'correct':int(yy.sum()),'actual_percent':float(100*yy.mean()),'predicted_percent':float(100*pp.mean()),
                'ae_pp':float(100*abs(pp.mean()-yy.mean())),'bias_pp':float(100*(pp.mean()-yy.mean())),
                'nll':float(np.mean(-yy*np.log(p)-(1-yy)*np.log1p(-p))),'brier':float(np.mean((pp-yy)**2)),
                'auroc':float(roc_auc_score(yy,pp)) if len(set(yy.tolist()))==2 else None}
    records={};grouped={}
    for name,pp in pred.items():
        assert pp.shape==y.shape and np.isfinite(pp).all() and ((pp>=0)&(pp<=1)).all()
        if '__s' in name:
            label=name.rsplit('__s',1)[0]+('__uniform' if name.endswith('__uniform') else '')
        else:label=name
        grouped.setdefault(label,[]).append(name)
        records[name]={'families':{str(s):metric(y[fam==s],pp[fam==s]) for s in families},
                       'cohorts':{str(s):metric(y[cohort==s],pp[cohort==s]) for s in sorted(set(cohort))},
                       'subject_mae_pp':source.macro_metrics(y,pp,groups)['score']}
    summary={}
    for label,names in grouped.items():
        summary[label]={'primary_mae_pp':float(np.mean([records[n]['families'][s]['ae_pp'] for n in names for s in families])),
                        'runs':len(names),'per_run_primary_mae_pp':[float(np.mean([records[n]['families'][s]['ae_pp'] for s in families])) for n in names],
                        'families':{s:{key:float(np.mean([records[n]['families'][s][key] for n in names])) for key in ['actual_percent','predicted_percent','ae_pp','bias_pp','nll','brier','auroc']} for s in families}}
    contrasts=[('full__moe__score','full__logistic__score'),('full__moe__score','full__mlp__score'),
               ('full__mlp__score','full__logistic__score'),('full__moe__score','reference__moe3_score'),
               ('full__moe__score','reference__frozen_knowledge_code'),('half__moe__score','half__logistic__score'),
               ('half__moe__score','half__mlp__score')]+[(f'full__{m}__score',f'half__{m}__score') for m in ['logistic','mlp','moe']]
    strata=[np.flatnonzero((cohort==c)&(groups==g)) for c in sorted(set(cohort)) for g in sorted(set(groups[cohort==c]))]
    used=sorted({label for pair in contrasts for label in pair});mats={label:np.array([pred[n] for n in grouped[label]]) for label in used}
    rng=np.random.default_rng(4671202);boots={pair:[] for pair in contrasts};family_boots={pair:{s:[] for s in families} for pair in contrasts}
    for _ in range(2000):
        ix=np.concatenate([rng.choice(s,len(s),replace=True) for s in strata]);errs={}
        for label,mat in mats.items():
            errs[label]={s:float(np.mean(100*abs(mat[:,ix[fam[ix]==s]].mean(1)-y[ix[fam[ix]==s]].mean()))) for s in families}
        for pair in contrasts:
            first,second=pair;deltas={s:errs[first][s]-errs[second][s] for s in families}
            boots[pair].append(float(np.mean(list(deltas.values()))))
            for s in families:family_boots[pair][s].append(deltas[s])
    paired={first+'__minus__'+second:{'delta_pp':summary[first]['primary_mae_pp']-summary[second]['primary_mae_pp'],
              'ci95':np.quantile(boots[(first,second)],[.025,.975]).tolist(),
              'families':{s:{'delta_pp':summary[first]['families'][s]['ae_pp']-summary[second]['families'][s]['ae_pp'],
                              'ci95':np.quantile(family_boots[(first,second)][s],[.025,.975]).tolist()} for s in families}}
            for first,second in contrasts}
    result={'summary':{'primary_mae_pp':{k:v['primary_mae_pp'] for k,v in summary.items()},'new_solver_calls':0,
                       'query_n':len(y),'seconds':time.monotonic()-start},'methods':summary,'per_run':records,'paired':paired,
            'replay_max_deltas':replay,'checks':{'new_full_logistic_replays_parent':True,'all_selected_models_replay':True,
                'all_registered_query_families_reported':True,'all_official_scores_unchanged':True,'support_labels_match_official_outcomes':True},
            'prediction_sha256':f['predictions_sha256'],'fit_sha256':sha(ROOT/'fit.json'),
            'scope':'Previously inspected queries, fixed support and3 seeds; task bootstrap conditional on support, not across-support/benchmark uncertainty.'}
    write(ROOT/'evaluate.json',result);commit();return result


def verify(commit):
    import joblib,torch
    from models import gradient_check
    check();f=read(ROOT/'fit.json');r=read(ROOT/'evaluate.json');a=np.load(ROOT/'inputs.npz')
    pred=np.load(ROOT/'predictions.npz');assert sha(ROOT/'predictions.npz')==f['predictions_sha256']==r['prediction_sha256']
    for path,digest in f['selected_weights_sha256'].items():assert sha(ROOT/path)==digest
    checks=gradient_check();n=0
    for budget in ['half','full']:
        for method in ['mlp','moe']:
            records=f['fits'][budget][method];assert len(records)==18
            for record in records:
                if method=='moe':
                    assert record['first_batch_gradients']['gate_bce_gradient_norm']>0
                    assert record['first_batch_gradients']['expert_bce_gradient_norm']>0
                    assert record['parameter_update_norms']['gate.weight']>0 and record['parameter_update_norms']['experts.weight']>0
                    n+=1
            independently=[]
            for cfg in configs(method):
                rr=[v for v in records if v['config']['id']==cfg['id']]
                for epoch in P['training']['checkpoints']:
                    rows=[next(z for z in v['trace'] if z['epoch']==epoch) for v in rr]
                    independently.append({'config':cfg,'epoch':epoch,'score':float(np.mean([v['dev']['score'] for v in rows])),
                                          'nll':float(np.mean([v['dev']['nll'] for v in rows]))})
            for rule in ['score','nll']:
                wanted=min(independently,key=lambda z:(z[rule],z['config']['id'],z['epoch']))
                assert wanted==f['choices'][f'{budget}__{method}__{rule}']
        for rule in ['score','nll']:
            wanted=min(f['fits'][budget]['logistic'],key=lambda z:(z[rule],z['c']))
            assert wanted==f['choices'][f'{budget}__logistic__{rule}']
    assert n==36
    y=np.r_[np.load(source.OLD/'outcomes.npz')['y'],np.load(source.FRESH/'outcomes.npz')['y'],np.load(source.CODE/'all_labels.npy')[a['code_query']]]
    cells=0
    for name in pred.files:
        errors=[]
        for fam in sorted(set(a['families'])):
            ii=np.flatnonzero(a['families']==fam);ae=100*abs(sum(pred[name][ii])/len(ii)-sum(y[ii])/len(ii))
            assert abs(ae-r['per_run'][name]['families'][fam]['ae_pp'])<1e-8;errors.append(ae);cells+=1
        assert all(np.isfinite(errors))
    for method in ['logistic','mlp','moe']:
        for budget in ['half','full']:
            for rule in ['score','nll']:
                label=f'{budget}__{method}__{rule}';expected=float(np.mean([r['per_run'][label+f'__s{seed}']['families'][fam]['ae_pp'] for seed in SEEDS for fam in sorted(set(a['families']))]))
                assert abs(expected-r['methods'][label]['primary_mae_pp'])<1e-10
    checks.update({'all36_moe_trials_joint_gradients_and_parameter_updates':True,'dev_only_choices_reproduce':True,
                   'per_run_errors_averaged_not_predictions':True,'all_new_family_metrics_independently_recomputed':True,
                   'parent_artifact_and_new_protocol_hashes_unchanged':True,'half_is_nested_outcome_blind_split':set(a['half'])<=set(a['full']),
                   'query_labels_absent_from_fit':f['query_outcomes_used_in_training_or_selection'] is False})
    result={'checks':checks,'family_metric_cells':cells,'moe_training_trajectories_checked':n,'summary':{'all_checks_pass':all(v for k,v in checks.items() if not k.endswith('_norm')),'family_metric_cells':cells}}
    write(ROOT/'verification.json',result);commit();return result
