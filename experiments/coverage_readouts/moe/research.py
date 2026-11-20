"""Remote-only fitting and aggregate evaluation of two small expert readouts."""
import copy
import hashlib
import json
from pathlib import Path
import time
from collections import Counter

import joblib
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch

import models

CODE=Path('/root/nonlinear')


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config():return read(CODE/'protocol.json')


def roots():
    c=config();return Path(c['run']),Path(c['source_run'])


def code_hashes():
    return {n:sha(CODE/n) for n in ['protocol.json','DESIGN.md','models.py','research.py','remote.py']}


def configure():
    torch.set_num_threads(4)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    torch.use_deterministic_algorithms(True)


def records():return [json.loads(s) for s in (roots()[1]/'records.jsonl').open()]


def masks(rr):
    roles=np.array([r['role'] for r in rr]);cats=np.array([r['official']['category'] for r in rr])
    return roles=='train',roles=='dev',roles=='test',cats


def source_hashes():
    _,base=roots();c=config()
    names=['records.jsonl','manifest.json','code/protocol.json','code/official_sources.json','verification.json']
    for solver in c['solvers']:
        names += [solver+'/'+n for n in ['features.npy','features.json','fit.json','logits.npz','prediction_lock.json']]
        names += [f'{solver}/fits/{recipe}__final_logistic.joblib' for recipe in c['recipes']]
        names += [f'{solver}/labels/{cat}.json' for cat in c['source_categories']]
    assert all((base/n).exists() for n in names)
    hashes={str(base/n):sha(base/n) for n in names}
    prior=Path(c['projection_source_run'])
    prior_names=['manifest.json','verification.json']
    for solver in c['solvers']:
        prior_names += [solver+'/'+n for n in ['projection.joblib','projected.npy','projection.json',
                       'fit.json','predictions.npz','seed_predictions.npz','prediction_lock.json']]
    assert all((prior/n).exists() for n in prior_names)
    hashes.update({str(prior/n):sha(prior/n) for n in prior_names})
    return hashes


def source_labels(solver,rr):
    """Fitting access is explicitly restricted to the three source categories."""
    c=config();_,base=roots();y=np.full(len(rr),np.nan);access=[]
    for cat in c['source_categories']:
        assert cat not in c['test_categories']
        path=base/solver/'labels'/f'{cat}.json';access.append(str(path));v=read(path)
        ii=v['indices'];assert all(rr[i]['official']['category']==cat for i in ii)
        assert np.isnan(y[ii]).all();y[ii]=v['labels']
    train,dev,test,_=masks(rr)
    assert np.isfinite(y[train|dev]).all() and np.isnan(y[test]).all()
    return y,access


def sanity(commit):
    configure();result=models.sanity()
    root,_=roots();write(root/'sanity.json',result);commit();return result


def prepare(commit):
    configure();root,base=roots();c=config();root.mkdir(exist_ok=True)
    if (root/'manifest.json').exists():
        value=read(root/'manifest.json');assert value['code_sha256']==code_hashes()
        assert value['source_sha256']==source_hashes();return value
    checks=models.sanity();assert read(base/'verification.json')['all_passed']
    prior=Path(c['projection_source_run']);prior_manifest=read(prior/'manifest.json')
    assert read(prior/'verification.json')['all_passed']
    for name,digest in prior_manifest['source_sha256'].items():assert sha(base/name)==digest
    rr=records();train,dev,test,cats=masks(rr);old_manifest=read(base/'manifest.json')
    assert old_manifest['records_sha256']==sha(base/'records.jsonl')
    assert train.sum()==1000 and dev.sum()==180 and test.sum()==512 and len(rr)==1692
    for solver in c['solvers']:
        lock=read(base/solver/'prediction_lock.json')
        assert lock['features_sha256']==sha(base/solver/'features.npy')
        assert lock['logits_sha256']==sha(base/solver/'logits.npz')
        assert lock['fit_sha256']==sha(base/solver/'fit.json')
        prior_lock=read(prior/solver/'prediction_lock.json')
        for field,name in [('projection_sha256','projection.joblib'),('projected_sha256','projected.npy'),
                           ('fit_sha256','fit.json'),('predictions_sha256','predictions.npz'),
                           ('seed_predictions_sha256','seed_predictions.npz')]:
            assert prior_lock[field]==sha(prior/solver/name)
        source_labels(solver,rr)
    value={'registered_unix':time.time(),'scope':c['scope'],'code_sha256':code_hashes(),
           'source_sha256':source_hashes(),'counts':dict(Counter(r['role']+'/'+r['official']['category'] for r in rr)),
           'recipe_counts':{recipe:sum(recipe in r['recipes'] for r in rr) for recipe in c['recipes']},
           'source_label_categories':c['source_categories'],'test_label_categories_deferred_to_evaluation':c['test_categories'],
           'new_outcomes':0,'new_features':0,'new_gpus':0,'sanity':checks,
           'primary_seed':c['training']['primary_seed'],'cpu_pytorch_version':torch.__version__}
    for n in code_hashes():
        dst=root/'code'/n;dst.parent.mkdir(exist_ok=True);dst.write_bytes((CODE/n).read_bytes())
    write(root/'manifest.json',value);write(root/'sanity.json',checks);commit();return value


def nll(y,z):return np.logaddexp(0.,z)-y*z


def macro_dev(y,z,cats):
    return {cat:float(nll(y[cats==cat],z[cats==cat]).mean()) for cat in config()['source_categories']}


def trial_name(kind,lam,seed):return f'{kind}_l{lam:g}_s{seed}'


def train_trial(kind,lam,seed,r,z0,y,train_use,dev,cats,dest,commit):
    c=config();t=c['training'];slug=trial_name(kind,lam,seed);path=dest/'trials'/slug
    path.mkdir(parents=True,exist_ok=True)
    if (path/'summary.json').exists():
        value=read(path/'summary.json')
        assert value['model_sha256']==sha(path/'model.pt') and value['prediction_sha256']==sha(path/'predictions.npz')
        return value
    torch.manual_seed(seed);rng=np.random.default_rng(seed);model=models.make(kind,c)
    expected=c['architecture'][{'moe':'moe_parameters','fixed_gate':'fixed_gate_parameters'}[kind]]
    assert models.count(model)==expected
    r_all=torch.from_numpy(np.asarray(r,dtype=np.float64));indices=np.where(train_use)[0]
    tr=r_all[train_use];tz=torch.tensor(z0[train_use],dtype=torch.float64);ty=torch.tensor(y[train_use],dtype=torch.float64)
    dr=r_all[dev];dz=torch.tensor(z0[dev],dtype=torch.float64);dy=y[dev];dcats=cats[dev]
    assert np.isfinite(ty.numpy()).all() and np.isfinite(dy).all() and len(ty)==600 and len(dy)==180
    with torch.inference_mode():assert torch.equal(model(r_all),torch.zeros(len(r_all),dtype=torch.float64))
    optimizer=torch.optim.AdamW(model.parameters(),lr=t['learning_rate'],weight_decay=t['weight_decay'])
    best_score=float('inf');best_state=None;best_epoch=0;stale=0;trace=[];start=time.monotonic();max_grad=0.
    for epoch in range(1,t['maximum_epochs']+1):
        model.train();order=rng.permutation(len(indices));total=0.
        for offset in range(0,len(order),t['batch_size']):
            ii=order[offset:offset+t['batch_size']];optimizer.zero_grad(set_to_none=True)
            delta=model(tr[ii]);loss=torch.nn.functional.binary_cross_entropy_with_logits(tz[ii]+delta,ty[ii])+lam*delta.square().mean()
            assert torch.isfinite(loss);loss.backward()
            norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),t['gradient_clip_norm']))
            assert np.isfinite(norm);max_grad=max(max_grad,norm);optimizer.step();total+=float(loss.detach())*len(ii)
        model.eval()
        with torch.inference_mode():
            dev_z=dz.numpy()+model(dr).numpy();group=macro_dev(dy,dev_z,dcats);score=float(np.mean(list(group.values())))
            train_z=tz.numpy()+model(tr).numpy();train_nll=float(nll(ty.numpy(),train_z).mean())
        trace.append({'epoch':epoch,'train_objective':total/len(order),'train_nll':train_nll,'dev_macro_nll':score})
        if score<best_score:
            best_score=score;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict());stale=0
        else:stale+=1
        if stale>=t['patience']:break
    assert best_state is not None and best_epoch>0;model.load_state_dict(best_state);model.eval()
    with torch.inference_mode():delta=model(r_all).numpy();z=z0+delta
    assert np.isfinite(z).all() and np.isfinite(delta).all()
    selected_dev=macro_dev(y[dev],z[dev],cats[dev]);assert abs(np.mean(list(selected_dev.values()))-best_score)<1e-12
    torch.save(model.state_dict(),path/'model.pt');np.savez(path/'predictions.npz',logits=z,correction=delta)
    write(path/'trace.json',trace)
    value={'kind':kind,'lambda':lam,'seed':seed,'parameters':models.count(model),'best_epoch':best_epoch,
           'epochs_run':len(trace),'dev_macro_nll':best_score,'dev_category_nll':selected_dev,
           'train_nll':float(nll(y[train_use],z[train_use]).mean()),'maximum_gradient_norm':max_grad,
           'source_correction_rms':float(np.sqrt(np.mean(delta[train_use]**2))),
           'seconds':time.monotonic()-start,'model_sha256':sha(path/'model.pt'),
           'prediction_sha256':sha(path/'predictions.npz'),'trace_sha256':sha(path/'trace.json')}
    write(path/'summary.json',value);commit();return value


def fit_solver(solver,commit):
    configure();root,base=roots();c=config();assert solver in c['solvers']
    manifest=read(root/'manifest.json');assert manifest['code_sha256']==code_hashes()
    assert manifest['source_sha256']==source_hashes();dest=root/solver;dest.mkdir(exist_ok=True)
    if (dest/'prediction_lock.json').exists():return read(dest/'fit.json')
    start=time.monotonic();rr=records();union,dev,test,cats=masks(rr);y,access=source_labels(solver,rr)
    features=np.load(base/solver/'features.npy').astype(np.float32)
    reference=joblib.load(base/solver/'fits/math_only__final_logistic.joblib')
    transform=reference['transform'];x=transform.transform(features)
    for recipe in c['recipes']:
        other=joblib.load(base/solver/'fits'/f'{recipe}__final_logistic.joblib')['transform']
        assert np.array_equal(other.mean_,transform.mean_) and np.array_equal(other.scale_,transform.scale_)
    if (dest/'projection.json').exists():
        projection_info=read(dest/'projection.json');assert sha(dest/'projected.npy')==projection_info['array_sha256']
        assert sha(dest/'projection.joblib')==projection_info['transform_sha256'];r=np.load(dest/'projected.npy')
    else:
        prior=Path(c['projection_source_run'])/solver
        for name in ['projection.joblib','projected.npy']:(dest/name).write_bytes((prior/name).read_bytes())
        projection_info=read(prior/'projection.json');projection_info['reused_from']=str(prior)
        r=np.load(dest/'projected.npy')
        assert r.shape==(len(rr),c['projection']['dimensions']) and np.isfinite(r).all()
        assert sha(dest/'projected.npy')==projection_info['array_sha256']
        assert sha(dest/'projection.joblib')==projection_info['transform_sha256']
        write(dest/'projection.json',projection_info);commit()
    old_z=np.load(base/solver/'logits.npz');all_details={};primary={};seed_predictions={};base_replay={}
    for recipe in c['recipes']:
        fitted=joblib.load(base/solver/'fits'/f'{recipe}__final_logistic.joblib')
        z0=fitted['head'].decision_function(x);error=float(np.max(np.abs(z0-old_z[recipe+'__final_logistic'])))
        assert error<1e-10;base_replay[recipe]=error
        use=np.array([recipe in row['recipes'] for row in rr]);assert use.sum()==600 and not (use&(dev|test)).any()
        all_details[recipe]={}
        for kind in c['new_methods']:
            trials=[]
            for lam in c['training']['lambda_grid']:
                for seed in c['training']['seeds']:
                    trial=train_trial(kind,lam,seed,r,z0,y,use,dev,cats,dest/recipe,commit);trials.append(trial)
                    print(json.dumps({'solver':solver,'recipe':recipe,**{k:trial[k] for k in ['kind','lambda','seed','best_epoch','dev_macro_nll','seconds']}}),flush=True)
            scores={str(lam):float(np.mean([t['dev_macro_nll'] for t in trials if t['lambda']==lam])) for lam in c['training']['lambda_grid']}
            selected=min(c['training']['lambda_grid'],key=lambda lam:scores[str(lam)])
            chosen=[t for t in trials if t['lambda']==selected];assert len(chosen)==3
            key=recipe+'__'+kind
            for trial in chosen:
                name=trial_name(kind,selected,trial['seed']);pred_path=dest/recipe/'trials'/name/'predictions.npz'
                z=np.load(pred_path)['logits'];seed_predictions[key+'__'+str(trial['seed'])]=z
                if trial['seed']==c['training']['primary_seed']:primary[key]=z
            fixed=next(t for t in chosen if t['seed']==c['training']['primary_seed'])
            name=trial_name(kind,selected,fixed['seed'])
            all_details[recipe][kind]={'selected_lambda':selected,'lambda_mean_dev_nll':scores,
                'primary_trial':fixed,'trials':trials,'selected_primary_curve':read(dest/recipe/'trials'/name/'trace.json')}
    assert np.isnan(y[test]).all()
    np.savez(dest/'predictions.npz',**primary);np.savez(dest/'seed_predictions.npz',**seed_predictions)
    summary={'solver':solver,'projection':projection_info,'base_logit_reproduction_max_errors':base_replay,
             'source_label_files_read':access,'test_label_files_read_during_fitting':False,
             'primary_seed':c['training']['primary_seed'],'recipes':all_details,'fit_seconds':time.monotonic()-start,
             'hardware':'CPU only','completed_unix':time.time()}
    write(dest/'fit.json',summary)
    lock={'locked_unix':time.time(),'code_sha256':code_hashes(),'source_sha256':manifest['source_sha256'],
          'fit_sha256':sha(dest/'fit.json'),'projection_sha256':sha(dest/'projection.joblib'),
          'projected_sha256':sha(dest/'projected.npy'),'predictions_sha256':sha(dest/'predictions.npz'),
          'seed_predictions_sha256':sha(dest/'seed_predictions.npz'),'test_outcomes_already_exist':True,
          'evaluation_has_run':(root/'evaluation.json').exists(),'fitting_label_categories':c['source_categories']}
    assert not lock['evaluation_has_run'];write(dest/'prediction_lock.json',lock);commit()
    print(json.dumps({'solver':solver,'prediction_lock_saved':True,'fit_seconds':summary['fit_seconds']}),flush=True)
    return summary


def metrics(y,z,cats):
    p=expit(z);observed=float(y.mean());groups={}
    for cat in config()['test_categories']:
        use=cats==cat;rate=float(y[use].mean());mean=float(p[use].mean())
        groups[cat]={'questions':int(use.sum()),'predicted':mean,'observed':rate,'bias_pp':100*(mean-rate),
                     'nll':float(nll(y[use],z[use]).mean()),'brier':float(np.mean((p[use]-y[use])**2)),
                     'auroc':float(roc_auc_score(y[use],z[use])) if 0<rate<1 else None}
    return {'questions':len(y),'nll':float(nll(y,z).mean()),'brier':float(np.mean((p-y)**2)),
            'predicted':float(p.mean()),'observed':observed,'bias_pp':100*float((p-y).mean()),
            'auroc':float(roc_auc_score(y,z)) if 0<observed<1 else None,
            'score_mae_pp':float(np.mean([abs(v['bias_pp']) for v in groups.values()])),
            'categories':groups}


def interval(values):return [float(x) for x in np.quantile(values,[.025,.975])]


def bootstrap_metrics(y,z,cats,draws):
    p=expit(z);ll=nll(y,z);loss_draw=ll[draws].mean(axis=1);errors=[];offset=0
    for cat in config()['test_categories']:
        n=int((cats==cat).sum());ii=draws[:,offset:offset+n]
        errors.append(np.abs(100*(p-y)[ii].mean(axis=1)));offset+=n
    return loss_draw,np.mean(errors,axis=0)


def routing_diagnostics(solver,recipe,rr):
    """Describe selected primary models only, with no labels or expert names."""
    c=config();root,_=roots();dest=root/solver;fit=read(dest/'fit.json')
    r=torch.from_numpy(np.load(dest/'projected.npy'));_,dev,test,cats=masks(rr)
    train=np.array([recipe in row['recipes'] for row in rr]);output={}
    for kind in c['new_methods']:
        info=fit['recipes'][recipe][kind]
        path=dest/recipe/'trials'/trial_name(kind,info['selected_lambda'],c['training']['primary_seed'])/'model.pt'
        model=models.make(kind,c);model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.eval()
        with torch.inference_mode():
            gate=model.routing(r).numpy();experts=model.expert_values(r).numpy();delta=model(r).numpy()
        assert np.isfinite(gate).all() and np.allclose(gate.sum(axis=1),1.)
        assert np.isfinite(experts).all() and np.isfinite(delta).all()
        output[kind]={}
        for role,use in [('train',train),('dev',dev),('test',test)]:
            groups={'all':use,**{cat:use&(cats==cat) for cat in sorted(set(cats[use]))}}
            output[kind][role]={}
            for name,mask in groups.items():
                g=gate[mask];e=experts[mask];d=delta[mask]
                output[kind][role][name]={'questions':int(mask.sum()),'gate_mean':g.mean(axis=0).tolist(),
                    'gate_first_std':float(g[:,0].std()),'gate_entropy_nats':float(-(g*np.log(np.clip(g,1e-300,1))).sum(axis=1).mean()),
                    'fraction_max_gate_above_point9':float((g.max(axis=1)>.9).mean()),
                    'expert_gap_rms':float(np.sqrt(np.mean((e[:,0]-e[:,1])**2))),
                    'correction_rms':float(np.sqrt(np.mean(d**2))),
                    'dynamic_mixing_rms':float(np.sqrt(np.mean((d-e.mean(axis=1))**2)))}
    return output


def evaluate(commit):
    configure()
    root,base=roots();c=config();manifest=read(root/'manifest.json')
    assert manifest['code_sha256']==code_hashes() and manifest['source_sha256']==source_hashes()
    if (root/'evaluation.json').exists():return read(root/'evaluation.json')
    for solver in c['solvers']:assert (root/solver/'prediction_lock.json').exists()
    started=time.time();rr=records();_,_,test,allcats=masks(rr);cats=allcats[test]
    rng=np.random.default_rng(c['bootstrap']['seed']);draws=np.concatenate([
        rng.choice(np.where(cats==cat)[0],size=(c['bootstrap']['draws'],int((cats==cat).sum())),replace=True)
        for cat in c['test_categories']],axis=1)
    prior=Path(c['projection_source_run']);prior_eval=read(prior/'evaluation.json')
    old_eval=read(base/'evaluation.json');result={'scope':c['scope'],'evaluation_started_unix':started,
        'primary_seed':c['training']['primary_seed'],'solvers':{},'macro':{},'source_baseline_checks':{},
        'prior_head_checks':{},'test_label_hashes':{},'bootstrap':c['bootstrap']}
    macro_points={k:[] for k in c['new_methods']};macro_boot={k:[] for k in c['new_methods']}
    pair_points={k:[] for k in c['extra_pairs']};pair_boot={k:[] for k in c['extra_pairs']}
    seed_macro={k:{str(seed):[] for seed in c['training']['seeds']} for k in c['new_methods']}
    for solver in c['solvers']:
        dest=root/solver;lock=read(dest/'prediction_lock.json');assert lock['locked_unix']<started
        assert lock['predictions_sha256']==sha(dest/'predictions.npz')
        y=np.full(len(rr),np.nan)
        for cat in c['test_categories']:
            path=base/solver/'labels'/f'{cat}.json';value=read(path)
            y[value['indices']]=value['labels'];result['test_label_hashes'][solver+'/'+cat]=sha(path)
        y=y[test];assert np.isfinite(y).all() and np.isin(y,[0,1]).all()
        saved=np.load(dest/'predictions.npz');seeds=np.load(dest/'seed_predictions.npz');source=np.load(base/solver/'logits.npz')
        previous=np.load(prior/solver/'predictions.npz')
        out={'recipes':{}};solver_boot={k:[] for k in c['new_methods']}
        for recipe in c['recipes']:
            zz={method:source[recipe+'__'+method][test] for method in c['base_methods']}
            zz.update({'prior_'+kind:previous[recipe+'__'+kind][test] for kind in c['reference_methods']})
            zz.update({kind:saved[recipe+'__'+kind][test] for kind in c['new_methods']})
            mm={name:metrics(y,z,cats) for name,z in zz.items()};bb={name:bootstrap_metrics(y,z,cats,draws) for name,z in zz.items()}
            for method in c['base_methods']:
                reference=old_eval['solvers'][solver]['methods'][recipe+'__'+method]
                for metric in ['nll','brier','auroc','predicted','observed']:
                    error=abs(mm[method][metric]-reference['overall'][metric])
                    result['source_baseline_checks'][solver+'/'+recipe+'/'+method+'/'+metric]=error<1e-10
                result['source_baseline_checks'][solver+'/'+recipe+'/'+method+'/score_mae']=abs(mm[method]['score_mae_pp']-reference['macro_score_mae_pp'])<1e-10
            for method in c['reference_methods']:
                reference=prior_eval['solvers'][solver]['recipes'][recipe]['methods'][method]
                for field in ['nll','brier','auroc','predicted','observed','score_mae_pp']:
                    result['prior_head_checks'][solver+'/'+recipe+'/'+method+'/'+field]=abs(mm['prior_'+method][field]-reference[field])<1e-10
            comparisons={};stability={}
            for kind in c['new_methods']:
                dn=mm[kind]['nll']-mm['final_logistic']['nll'];dm=mm[kind]['score_mae_pp']-mm['final_logistic']['score_mae_pp']
                bn=bb[kind][0]-bb['final_logistic'][0];bm=bb[kind][1]-bb['final_logistic'][1]
                comparisons[kind]={'nll_change_vs_linear':dn,'nll_change_ci95':interval(bn),
                    'score_mae_change_pp':dm,'score_mae_change_ci95_pp':interval(bm)}
                macro_points[kind].append((dn,dm));macro_boot[kind].append((bn,bm));solver_boot[kind].append((bn,bm))
                trials={str(seed):metrics(y,seeds[recipe+'__'+kind+'__'+str(seed)][test],cats) for seed in c['training']['seeds']}
                stability[kind]={'seeds':trials,'mean':{},'sample_std':{}}
                for field in ['nll','score_mae_pp','brier','auroc']:
                    values=[m[field] for m in trials.values()];stability[kind]['mean'][field]=float(np.mean(values));stability[kind]['sample_std'][field]=float(np.std(values,ddof=1))
                for seed,m in trials.items():seed_macro[kind][seed].append((m['nll']-mm['final_logistic']['nll'],m['score_mae_pp']-mm['final_logistic']['score_mae_pp']))
            for pair,(left,right) in c['extra_pairs'].items():
                dn=mm[left]['nll']-mm[right]['nll'];dm=mm[left]['score_mae_pp']-mm[right]['score_mae_pp']
                bn=bb[left][0]-bb[right][0];bm=bb[left][1]-bb[right][1]
                pair_points[pair].append((dn,dm));pair_boot[pair].append((bn,bm))
                comparisons[pair]={'nll_change':dn,'nll_change_ci95':interval(bn),
                    'score_mae_change_pp':dm,'score_mae_change_ci95_pp':interval(bm)}
            out['recipes'][recipe]={'methods':mm,'comparisons':comparisons,'training_seed_stability':stability,
                                   'routing_diagnostics':routing_diagnostics(solver,recipe,rr)}
        out['macro_across_recipes']={}
        for kind in c['new_methods']:
            rows_=[out['recipes'][recipe]['comparisons'][kind] for recipe in c['recipes']]
            out['macro_across_recipes'][kind]={'nll_change_vs_linear':float(np.mean([v['nll_change_vs_linear'] for v in rows_])),
                'nll_change_ci95':interval(np.mean([v[0] for v in solver_boot[kind]],axis=0)),
                'score_mae_change_pp':float(np.mean([v['score_mae_change_pp'] for v in rows_])),
                'score_mae_change_ci95_pp':interval(np.mean([v[1] for v in solver_boot[kind]],axis=0))}
        result['solvers'][solver]=out
    for kind in c['new_methods']:
        points=np.mean(macro_points[kind],axis=0);boots=[np.mean([v[j] for v in macro_boot[kind]],axis=0) for j in range(2)]
        result['macro'][kind]={'cells':4,'nll_change_vs_linear':float(points[0]),'nll_change_ci95':interval(boots[0]),
            'score_mae_change_pp':float(points[1]),'score_mae_change_ci95_pp':interval(boots[1]),
            'seed_macro_changes':{seed:{'nll':float(np.mean([x[0] for x in values])),
                                        'score_mae_pp':float(np.mean([x[1] for x in values]))} for seed,values in seed_macro[kind].items()}}
    for pair in c['extra_pairs']:
        points=np.mean(pair_points[pair],axis=0)
        result['macro'][pair]={'nll_change':float(points[0]),
            'nll_change_ci95':interval(np.mean([x[0] for x in pair_boot[pair]],axis=0)),
            'score_mae_change_pp':float(points[1]),
            'score_mae_change_ci95_pp':interval(np.mean([x[1] for x in pair_boot[pair]],axis=0))}
    assert all(result['source_baseline_checks'].values()) and all(result['prior_head_checks'].values())
    write(root/'evaluation.json',result);commit();return result


def verify(commit):
    configure();root,base=roots();c=config();manifest=read(root/'manifest.json');ev=read(root/'evaluation.json');checks={}
    checks['locked_code_unchanged']=manifest['code_sha256']==code_hashes()
    checks['source_artifacts_unchanged']=manifest['source_sha256']==source_hashes()
    checks['all_source_baselines_reproduced']=all(ev['source_baseline_checks'].values())
    checks['all_prior_nonlinear_heads_reproduced']=all(ev['prior_head_checks'].values())
    checks['all_four_cells_reported']=sum(len(v['recipes']) for v in ev['solvers'].values())==4
    checks['synthetic_sanity']=read(root/'sanity.json')['all_passed']
    for solver in c['solvers']:
        dest=root/solver;lock=read(dest/'prediction_lock.json');fit=read(dest/'fit.json');r=np.load(dest/'projected.npy')
        checks[solver+'/fit_frozen']=sha(dest/'fit.json')==lock['fit_sha256']
        checks[solver+'/projection_frozen']=sha(dest/'projection.joblib')==lock['projection_sha256']
        checks[solver+'/projected_data_frozen']=sha(dest/'projected.npy')==lock['projected_sha256']
        prior=Path(c['projection_source_run'])/solver
        checks[solver+'/exact_parent_projection_reused']=sha(dest/'projection.joblib')==sha(prior/'projection.joblib')
        checks[solver+'/exact_parent_projected_data_reused']=sha(dest/'projected.npy')==sha(prior/'projected.npy')
        checks[solver+'/primary_predictions_frozen']=sha(dest/'predictions.npz')==lock['predictions_sha256']
        checks[solver+'/seed_predictions_frozen']=sha(dest/'seed_predictions.npz')==lock['seed_predictions_sha256']
        checks[solver+'/fitting_source_labels_only']=not fit['test_label_files_read_during_fitting'] and all(Path(p).stem in c['source_categories'] for p in fit['source_label_files_read'])
        checks[solver+'/evaluation_after_lock']=ev['evaluation_started_unix']>lock['locked_unix']
        checks[solver+'/no_dev_test_transform_fit']=fit['projection']['dev_test_fit_questions']==0 and fit['projection']['fit_questions']==1000
        source=np.load(base/solver/'logits.npz')
        for recipe,methods in fit['recipes'].items():
            for kind,info in methods.items():
                for t in info['trials']:
                    path=dest/recipe/'trials'/trial_name(kind,t['lambda'],t['seed']);key=solver+'/'+recipe+'/'+path.name
                    checks[key+'/files_frozen']=sha(path/'model.pt')==t['model_sha256'] and sha(path/'predictions.npz')==t['prediction_sha256'] and sha(path/'trace.json')==t['trace_sha256']
                for seed in c['training']['seeds']:
                    path=dest/recipe/'trials'/trial_name(kind,info['selected_lambda'],seed)
                    model=models.make(kind,c);model.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True));model.eval()
                    with torch.inference_mode():z=source[recipe+'__final_logistic']+model(torch.from_numpy(r)).numpy()
                    saved=np.load(path/'predictions.npz')['logits']
                    checks[solver+'/'+recipe+'/'+kind+'/'+str(seed)+'/checkpoint_reproduced']=bool(np.max(np.abs(z-saved))<1e-10)
                    with torch.inference_mode():gate=model.routing(torch.from_numpy(r)).numpy()
                    checks[solver+'/'+recipe+'/'+kind+'/'+str(seed)+'/valid_routing']=bool(np.isfinite(gate).all() and np.allclose(gate.sum(axis=1),1.))
        for cat in c['test_categories']:
            checks[solver+'/'+cat+'/official_labels_unchanged']=sha(base/solver/'labels'/f'{cat}.json')==ev['test_label_hashes'][solver+'/'+cat]
    checks={k:bool(v) for k,v in checks.items()};result={'checks':checks,'passed':sum(checks.values()),'total':len(checks),'all_passed':all(checks.values())}
    assert result['all_passed'],{k:v for k,v in checks.items() if not v}
    write(root/'verification.json',result);commit();return result
