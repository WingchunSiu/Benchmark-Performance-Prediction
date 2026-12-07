"""Joint-suite regression, with support-only fitting and locked predictions."""
import hashlib,json,time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=Path('/runs/cs467-score-confirmation-20261128-v1')
FRESH=Path('/runs/cs467-moe-confirmation-20261129-v1')
CODE=Path('/work/nonagentic_code')
ROOT=Path('/work/joint_suite')

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');t.replace(p)

def audit(commit):
    files={
      'source':OLD/'source_arrays.npz','old_features':OLD/'aligned_readout/query_features.npy',
      'old_metadata':OLD/'query_metadata.json','old_outcomes':OLD/'outcomes.npz',
      'fresh_features':FRESH/'query_features.npy','fresh_metadata':FRESH/'query_metadata.json',
      'fresh_outcomes':FRESH/'outcomes.npz','code_features':CODE/'features.npy',
      'code_policy':CODE/'policy.npy','code_metadata':CODE/'metadata.json',
      'code_support':CODE/'support_labels.json','code_outcomes':CODE/'all_labels.npy',
      'historical_old':Path('/runs/cs467-moe-selection-control-20261130-v1/old637_predictions.npz'),
      'historical_fresh':Path('/runs/cs467-moe-selection-control-20261130-v1/fresh396_predictions.npz'),
      'historical_code':CODE/'code_predictions.npz','source_records':Path('/runs/cs467-general-task-prediction-20261119-v1/execution/records.jsonl'),
      'source_manifest':OLD/'manifest.json','fresh_manifest':FRESH/'manifest.json','code_prepare':CODE/'prepare.json'}
    result={'files':{k:{'path':str(p),'sha256':sha(p)} for k,p in files.items()},'schemas':{}}
    for key in ['source','old_features','old_outcomes','fresh_features','fresh_outcomes','code_features','code_policy','code_outcomes']:
        a=np.load(files[key],allow_pickle=False)
        result['schemas'][key]={k:{'shape':list(a[k].shape),'dtype':str(a[k].dtype)} for k in a.files} if hasattr(a,'files') else {'shape':list(a.shape),'dtype':str(a.dtype)}
    for key in ['old_metadata','fresh_metadata','code_metadata']:
        m=read(files[key]);result['schemas'][key]={'type':type(m).__name__,'n':len(m),'keys':list(m[0]) if isinstance(m,list) else list(m)}
        if isinstance(m,list):
            result['schemas'][key]['suite_counts']={s:sum(r.get('suite')==s for r in m) for s in sorted(set(r.get('suite','') for r in m))}
    source=np.load(files['source']);result['schemas']['source']['groups_values']=sorted(set(source['groups'].tolist()));result['schemas']['source']['role_counts']={s:int((source['roles']==s).sum()) for s in set(source['roles'].tolist())}
    result['summary']={'cached_inputs_available':True,'query_outcome_values_read':False}
    return result

def load_inputs():
    a=np.load(OLD/'source_arrays.npz')
    cm=read(CODE/'metadata.json');om=read(OLD/'query_metadata.json');fm=read(FRESH/'query_metadata.json')
    roles=np.array([r['role'] for r in cm]);support=np.flatnonzero(roles!='query');cq=np.flatnonzero(roles=='query')
    paid=read(CODE/'support_labels.json')
    assert set(map(int,paid))==set(support.tolist())
    groups=np.r_[a['groups'],np.array([cm[i]['suite'] for i in support])]
    train=np.flatnonzero(np.r_[a['roles'],roles[support]]=='train');dev=np.flatnonzero(np.r_[a['roles'],roles[support]]=='dev')
    raw=np.concatenate([a['features'],np.load(CODE/'features.npy')[support]])
    cov=np.concatenate([np.tile([0.,11/13,0.],(len(a['features']),1)),np.load(CODE/'policy.npy')[support]])
    y=np.r_[a['labels'],[paid[str(i)] for i in support]].astype(int)
    qraw=np.concatenate([np.load(OLD/'aligned_readout/query_features.npy'),np.load(FRESH/'query_features.npy'),np.load(CODE/'features.npy')[cq]])
    qcov=np.concatenate([np.tile([0.,11/13,0.],(len(om)+len(fm),1)),np.load(CODE/'policy.npy')[cq]])
    meta=om+fm+[cm[i] for i in cq]
    cohorts=np.array([r['suite'] for r in meta]);qgroups=np.array([r.get('group',r['suite']) for r in meta])
    family=lambda s:'mmlu' if s.startswith('mmlu') else 'gpqa' if s.startswith('gpqa') else s
    families=np.array([family(s) for s in cohorts])
    assert len(y)==2439 and len(train)==2207 and len(dev)==232 and len(qraw)==1955
    assert len(set(r['task_id'] for r in meta))==1955
    family_roles={}
    for r in cm:family_roles.setdefault(r['family_id'],set()).add(r['role'])
    assert all(len(v)==1 for v in family_roles.values())
    assert set(train).isdisjoint(dev) and np.isfinite(raw).all() and np.isfinite(qraw).all() and np.isin(y,[0,1]).all()
    return dict(raw=raw,cov=cov,y=y,groups=groups,train=train,dev=dev,qraw=qraw,qcov=qcov,
                cohorts=cohorts,qgroups=qgroups,families=families,code_query=cq,code_support=support)

def code_hashes():return {p.name:sha(p) for p in [HERE/'protocol.json',HERE/'study.py',HERE/'run_joint.py']}

def check():
    m=read(ROOT/'prepare.json');assert m['code_sha256']==code_hashes()
    for entry in m['parents'].values():assert sha(entry['path'])==entry['sha256'],entry['path']
    return m

def prepare(commit):
    if (ROOT/'prepare.json').exists():return check()
    v=load_inputs();a=audit(commit)
    result={'registered_unix':time.time(),'code_sha256':code_hashes(),'parents':a['files'],
            'summary':{'labels':len(v['y']),'train':len(v['train']),'dev':len(v['dev']),
                       'query_families':{g:int((v['families']==g).sum()) for g in sorted(set(v['families']))}},
            'checks':{'query_ids_unique':True,'code_family_split_disjoint':True,'support_budget_fixed':True,'new_solver_calls':0},
            'data_note':'Original source train/dev and historical reservation audits reused; all query panels are previously inspected.'}
    write(ROOT/'prepare.json',result);commit();return result

def macro_metrics(y,p,groups):
    per=[groups==g for g in sorted(set(groups))]
    p=np.clip(p,1e-7,1-1e-7)
    return {'nll':float(np.mean([np.mean(-y[m]*np.log(p[m])-(1-y[m])*np.log1p(-p[m])) for m in per])),
            'score':float(np.mean([100*abs(p[m].mean()-y[m].mean()) for m in per]))}

def balanced_weights(groups):
    cats=set(groups);return np.array([len(groups)/(len(cats)*int((groups==g).sum())) for g in groups])

def partitions(groups,n):
    return groups if n==5 else np.array([g if g in ['cruxeval_output','mbpp_plus'] else 'knowledge' for g in groups])

def fit(commit):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    check()
    if (ROOT/'fit.json').exists():return read(ROOT/'fit.json')
    t=time.monotonic();v=load_inputs();p=read(HERE/'protocol.json')['selection'];tr,dv=v['train'],v['dev'];g,y=v['groups'],v['y']
    scaler=StandardScaler().fit(v['raw'][tr],sample_weight=balanced_weights(g[tr]))
    x=np.c_[scaler.transform(v['raw']),v['cov']].astype(np.float32)
    qx=np.c_[scaler.transform(v['qraw']),v['qcov']].astype(np.float32)
    folder=ROOT/'heads';folder.mkdir(parents=True,exist_ok=True);joblib.dump(scaler,folder/'scaler.joblib')
    models={};trials={};predictions={};diagnostics={};choices={}
    def train(indices,c,target,weighted=True):
        w=balanced_weights(g[indices]) if weighted else None
        model=LogisticRegression(C=c*2015/len(indices),max_iter=p['max_iter'],tol=p['tol']).fit(x[indices],target,sample_weight=w)
        assert model.n_iter_.max()<p['max_iter']
        return model
    def metrics(pp,dd=dv):return macro_metrics(y[dd],pp[dd],g[dd])
    def choose(rows,rule):return min(rows,key=lambda z:(z[rule],z['c'],z.get('gc',0)))
    pooled={}
    for name,weighted in [('pooled_logistic',True),('pooled_proportional',False)]:
        rows=[]
        for c in p['C_reference']:
            m=train(tr,c,y[tr],weighted);models[f'{name}_{c}']=m
            pp=m.predict_proba(x)[:,1];qp=m.predict_proba(qx)[:,1];pooled[name,c]=(pp,qp)
            rows.append(dict(c=c,**metrics(pp)))
        trials[name]=rows
        for rule in p['rules']:
            z=choose(rows,rule);choices[f'{name}_{rule}']=z;predictions[f'{name}_{rule}']=pooled[name,z['c']][1]
    for n in [3,5]:
        part=partitions(g,n);cats=sorted(set(part));assert len(cats)==n
        ep={};eq={};gp={};gq={};individual={c:[] for c in cats}
        for c in p['C_reference']:
            pp=[];qq=[]
            for cat in cats:
                ii=tr[part[tr]==cat];dd=dv[part[dv]==cat]
                m=train(ii,c,y[ii]);models[f'expert{n}_{cat}_{c}']=m
                pv=m.predict_proba(x)[:,1];qv=m.predict_proba(qx)[:,1];pp.append(pv);qq.append(qv)
                individual[cat].append(dict(c=c,**macro_metrics(y[dd],pv[dd],g[dd])))
            ep[c]=np.column_stack(pp);eq[c]=np.column_stack(qq)
        for gc in p['gate_C_reference']:
            m=train(tr,gc,part[tr]);assert list(m.classes_)==cats
            models[f'gate{n}_{gc}']=m;gp[gc]=m.predict_proba(x);gq[gc]=m.predict_proba(qx)
        rows=[]
        for c in p['C_reference']:
            for gc in p['gate_C_reference']:
                pv=(ep[c]*gp[gc]).sum(1);rows.append(dict(c=c,gc=gc,**metrics(pv)))
        trials[f'moe{n}']=rows;trials[f'expert{n}']=individual
        for rule in p['rules']:
            z=choose(rows,rule);name=f'moe{n}_{rule}';choices[name]=z
            e,gate=eq[z['c']],gq[z['gc']]
            predictions[name]=(e*gate).sum(1)
            predictions[f'{name}_hard']=e[np.arange(len(qx)),gate.argmax(1)]
            predictions[f'{name}_uniform']=e.mean(1)
            diagnostics[name]={str(f):{'expert_order':cats,'gate_mean':gate[v['families']==f].mean(0).tolist(),
                                      'gate_max_mean':float(gate[v['families']==f].max(1).mean()),
                                      'expert_forecasts':e[v['families']==f].mean(0).tolist(),
                                      'hard_route_fractions':(np.bincount(gate[v['families']==f].argmax(1),minlength=n)/(v['families']==f).sum()).tolist()}
                               for f in sorted(set(v['families']))}
            np.savez(ROOT/f'{name}_routing.npz',experts=e,gate=gate)
            if n==3:
                qpart=np.array([f if f in ['cruxeval_output','mbpp_plus'] else 'knowledge' for f in v['families']]);pv=np.zeros(len(qx));cc={}
                for cat in cats:
                    zz=choose(individual[cat],rule);cc[cat]=zz
                    m=models[f'expert{n}_{cat}_{zz["c"]}'];ii=qpart==cat;pv[ii]=m.predict_proba(qx[ii])[:,1]
                predictions[f'separate3_{rule}']=pv;choices[f'separate3_{rule}']=cc
    part=partitions(g,3);qpart=np.array([f if f in ['cruxeval_output','mbpp_plus'] else 'knowledge' for f in v['families']])
    rates={cat:float(y[part==cat].mean()) for cat in sorted(set(part))}
    predictions['support_rate']=np.array([rates[cat] for cat in qpart]);predictions['pooled_rate']=np.full(len(qx),y.mean())
    np.savez(ROOT/'predictions.npz',**predictions)
    for name,m in models.items():joblib.dump(m,folder/(name+'.joblib'))
    result={'locked_unix':time.time(),'seconds':time.monotonic()-t,'choices':choices,'trials':trials,'diagnostics':diagnostics,
            'source_rates':rates,'query_outcomes_read':False,
            'predictions_sha256':sha(ROOT/'predictions.npz'),'weights_sha256':{str(f.relative_to(ROOT)):sha(f) for f in sorted(folder.glob('*'))},
            'summary':{'fits':len(models),'prediction_vectors':len(predictions),'seconds':time.monotonic()-t}}
    write(ROOT/'fit.json',result);commit();return result

def evaluate(commit):
    import joblib
    from sklearn.metrics import roc_auc_score
    check();f=read(ROOT/'fit.json')
    assert sha(ROOT/'predictions.npz')==f['predictions_sha256']
    for name,digest in f['weights_sha256'].items():assert sha(ROOT/name)==digest
    if (ROOT/'evaluate.json').exists():return read(ROOT/'evaluate.json')
    t=time.monotonic();v=load_inputs();pred=dict(np.load(ROOT/'predictions.npz'));folder=ROOT/'heads'
    scaler=joblib.load(folder/'scaler.joblib');qx=np.c_[scaler.transform(v['qraw']),v['qcov']].astype(np.float32)
    replay={}
    for name,z in f['choices'].items():
        if name.startswith('pooled'):
            base=name.rsplit('_',1)[0];pp=joblib.load(folder/f'{base}_{z["c"]}.joblib').predict_proba(qx)[:,1]
        elif name.startswith('separate'):
            pp=np.zeros(len(qx))
            for cat,zz in z.items():
                ii=(v['families']==cat) if cat!='knowledge' else np.isin(v['families'],['mmlu','gpqa'])
                pp[ii]=joblib.load(folder/f'expert3_{cat}_{zz["c"]}.joblib').predict_proba(qx[ii])[:,1]
        else:
            n=int(name[3]);cats=sorted(set(partitions(v['groups'],n)))
            e=np.column_stack([joblib.load(folder/f'expert{n}_{cat}_{z["c"]}.joblib').predict_proba(qx)[:,1] for cat in cats])
            gate=joblib.load(folder/f'gate{n}_{z["gc"]}.joblib').predict_proba(qx)
            pp=(e*gate).sum(1)
            assert np.allclose(e.mean(1),pred[name+'_uniform'],rtol=0,atol=2e-6)
            assert np.allclose(e[np.arange(len(qx)),gate.argmax(1)],pred[name+'_hard'],rtol=0,atol=2e-6)
        replay[name]=float(np.max(abs(pp-pred[name])));assert replay[name]<2e-6
    control=Path('/runs/cs467-moe-selection-control-20261130-v1')
    old=np.load(control/'old637_predictions.npz');fresh=np.load(control/'fresh396_predictions.npz');code=np.load(CODE/'code_predictions.npz')
    for rule in ['nll','score']:
        key=f'2183__logistic_{rule}__s467'
        for tag,arr in [('old',old),('fresh',fresh)]:
            for seed in [468,469]:assert np.allclose(arr[key],arr[f'2183__logistic_{rule}__s{seed}'],atol=2e-6,rtol=0)
        for method in ['pooled_logistic','separate_logistic']:
            pred[f'historical_lr_{rule}_{method}']=np.r_[old[key],fresh[key],code[method][v['code_query']]]
    # Only now open official query outcomes.
    cy=np.load(CODE/'all_labels.npy');paid=read(CODE/'support_labels.json')
    assert all(int(cy[int(i)])==int(y) for i,y in paid.items())
    y=np.r_[np.load(OLD/'outcomes.npz')['y'],np.load(FRESH/'outcomes.npz')['y'],cy[v['code_query']]].astype(int)
    assert np.isin(y,[0,1]).all() and len(y)==len(qx)
    families=v['families'];cohorts=v['cohorts'];groups=v['qgroups'];family_order=sorted(set(families))
    def metric(yy,pp):
        p=np.clip(pp,1e-7,1-1e-7)
        return {'n':len(yy),'correct':int(yy.sum()),'actual_percent':float(100*yy.mean()),'predicted_percent':float(100*pp.mean()),
                'ae_pp':float(100*abs(pp.mean()-yy.mean())),'bias_pp':float(100*(pp.mean()-yy.mean())),
                'nll':float(np.mean(-yy*np.log(p)-(1-yy)*np.log1p(-p))),'brier':float(np.mean((pp-yy)**2)),
                'auroc':float(roc_auc_score(yy,pp)) if len(set(yy.tolist()))==2 else None}
    all_metrics={};primary={};continuity={}
    for name,pp in pred.items():
        assert pp.shape==y.shape and np.isfinite(pp).all() and ((pp>=0)&(pp<=1)).all()
        per={str(s):metric(y[families==s],pp[families==s]) for s in family_order}
        per_cohort={str(s):metric(y[cohorts==s],pp[cohorts==s]) for s in sorted(set(cohorts))}
        all_metrics[name]={'families':per,'cohorts':per_cohort}
        primary[name]=float(np.mean([m['ae_pp'] for m in per.values()]))
        continuity[name]={'old_primary':float(np.mean([per_cohort[s]['ae_pp'] for s in ['gpqa_diamond','mmlu_near']])),
                          'fresh_primary':float(np.mean([per_cohort[s]['ae_pp'] for s in ['gpqa_main_fresh','mmlu_near_fresh']]))}
    names=list(pred);pm=np.array([pred[n] for n in names]);base=names.index('pooled_logistic_nll')
    strata=[np.flatnonzero((cohorts==c)&(groups==g)) for c in sorted(set(cohorts)) for g in sorted(set(groups[cohorts==c]))]
    rng=np.random.default_rng(4671201);boot=[]
    for _ in range(2000):
        ix=np.concatenate([rng.choice(s,len(s),replace=True) for s in strata]);errs=[]
        for fam in family_order:
            ii=ix[families[ix]==fam];errs.append(100*abs(pm[:,ii].mean(1)-y[ii].mean()))
        mae=np.mean(errs,axis=0);boot.append(mae-mae[base])
    boot=np.array(boot)
    deltas={name:{'delta_pp':primary[name]-primary['pooled_logistic_nll'],'ci95':np.quantile(boot[:,i],[.025,.975]).tolist()}
            for i,name in enumerate(names)}
    result={'summary':{'primary_mae_pp':primary,'query_n':len(y),'new_solver_calls':0,'evaluation_seconds':time.monotonic()-t},
            'metrics':all_metrics,'continuity':continuity,'paired_vs_pooled_nll':deltas,'weight_replay_max_delta':replay,
            'checks':{'all_prediction_vectors_finite':True,'support_labels_match_retained_official_outcomes':True,
                      'locked_before_query_outcomes':f['query_outcomes_read'] is False,'all_weight_replays_pass':True,
                      'all_predeclared_families_reported':True},
            'interpretation':'Retrospective joint-suite regression; one fixed support split. Bootstrap conditions on support/weights and fixed benchmark mix.',
            'predictions_sha256':f['predictions_sha256'],'fit_sha256':sha(ROOT/'fit.json')}
    write(ROOT/'evaluate.json',result);commit();return result
