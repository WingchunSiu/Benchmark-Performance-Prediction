import hashlib
import json
import warnings
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT=Path('/runs/cs467-robust-success-20261024-v1')

def write(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2)+'\n')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def rows(path):
    with Path(path).open() as f:return [json.loads(line) for line in f if line.strip()]

def losses(y,p):
    q=np.clip(p,1e-7,1-1e-7)
    return -y*np.log(q)-(1-y)*np.log1p(-q)

def macro(y,p,g):
    loss=losses(y,p)
    return float(np.mean([loss[g==s].mean() for s in sorted(set(g))]))

def metrics(y,p,g):
    return {'n':len(y),'nll':float(losses(y,p).mean()),'macro_subject_nll':macro(y,p,g),
            'brier':float(np.mean((p-y)**2)),
            'auroc':float(roc_auc_score(y,p)) if len(set(y))==2 else None,
            'success':float(y.mean()),'prediction':float(p.mean()),
            'per_subject':{str(s):{'n':int((g==s).sum()),'nll':float(losses(y[g==s],p[g==s]).mean()),
                                 'success':float(y[g==s].mean()),'prediction':float(p[g==s].mean())} for s in sorted(set(g))}}

def prepare(p):
    if (ROOT/'prepared.json').exists():return json.loads((ROOT/'prepared.json').read_text())
    base=Path('/runs')/p['base_run']; shared=Path('/runs')/p['shared_run']
    recs=rows(base/'records.jsonl'); rmap={r['index']:r for r in recs}
    with np.load(base/'features_fit.npz') as a:ids=a['ids'].copy();h=a['h'].astype(np.float32)
    sr=rows(shared/'records.jsonl'); old_test=[r for r in sr if r['split']=='test']
    with np.load(shared/'features_8b.npz') as a:
        assert np.array_equal(a['ids'],np.arange(len(sr)))
        ht=a['h'][[r['index'] for r in old_test]].astype(np.float32)
    ids=np.r_[ids,[r['old_index'] for r in old_test]];h=np.concatenate([h,ht])
    assert len(set(ids))==len(ids)
    rec=[rmap[int(i)] for i in ids];assert len({r['group_id'] for r in rec})==len(rec)
    subject=np.array([r['subject'] for r in rec]);domain=np.array([r['domain'] for r in rec]);original=np.array([r['split'] for r in rec])
    held=np.isin(subject,['mmlu:'+s for s in p['evaluation_subjects']])
    dev=np.isin(subject,['mmlu:'+s for s in p['development_subjects']])
    available=(domain=='mmlu')&~held&~dev
    roles=np.full(len(ids),'unused',dtype='<U20')
    roles[available&(original=='train')]='train'
    roles[available&(original=='validation')]='id_validation'
    roles[available&(original=='test')]='id_test'
    roles[dev&(original!='test')]='development'
    roles[held]='ood_test'
    roles[(domain=='triviaqa')&(original=='train')]='trivia_train'
    labels={r['index']:r['rate'] for split in ['train','validation','test'] for r in json.loads((base/f'labels_{split}.json').read_text())['rows']}
    y=np.array([labels[int(i)] for i in ids],dtype=np.float32)
    np.save(ROOT/'features.npy',h)
    np.savez_compressed(ROOT/'metadata.npz',ids=ids,subject=subject,domain=domain,role=roles)
    # Evaluation labels are stored separately and never loaded during fitting.
    for role in sorted(set(roles)):
        mask=roles==role;np.savez(ROOT/f'labels_{role}.npz',ids=ids[mask],y=y[mask])
    summary={'n':len(ids),'features':h.shape[1],
             'counts':{str(s):int((roles==s).sum()) for s in sorted(set(roles))},
             'subjects_by_role':{str(role):sorted(set(subject[roles==role])) for role in sorted(set(roles))},
             'source_hashes':{str(f):sha(f) for f in [base/'records.jsonl',base/'features_fit.npz',shared/'features_8b.npz']}}
    write(ROOT/'prepared.json',summary);return summary

def load():
    h=np.load(ROOT/'features.npy',mmap_mode='r')
    with np.load(ROOT/'metadata.npz') as a:m={k:a[k].copy() for k in a.files}
    return h,m

def label(role,m):
    with np.load(ROOT/f'labels_{role}.npz') as a:
        assert np.array_equal(a['ids'],m['ids'][m['role']==role]);return a['y'].copy()

def balanced_sample(indices,subjects,n,rng):
    groups=[rng.permutation(indices[subjects[indices]==s]).tolist() for s in sorted(set(subjects[indices]))]
    result=[]
    while len(result)<n:
        for j in rng.permutation(len(groups)):
            if groups[j]:result.append(groups[j].pop())
            if len(result)==n:break
    return np.array(result)

def fit_one(name,train_ids,ytrain,h,m,p,selection_role='development',sample_weight=None):
    dest=ROOT/'fits'/name;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():return json.loads((dest/'result.json').read_text())
    dev=m['role']==selection_role;yd=label(selection_role,m);gd=m['subject'][dev]
    sc=StandardScaler().fit(h[train_ids]);X=sc.transform(h[train_ids]);V=sc.transform(h[dev])
    best=None;trials=[]
    for C in p['C_grid']:
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            lm=LogisticRegression(C=C,max_iter=2000,tol=1e-5).fit(X,ytrain,sample_weight=sample_weight)
        pr=lm.predict_proba(V)[:,1]
        score=macro(yd,pr,gd) if selection_role=='development' else float(losses(yd,pr).mean())
        trials.append({'C':C,'development_macro_nll':score,'iterations':int(lm.n_iter_[0])})
        if best is None or score<best[0]:best=(score,C,lm,pr)
    model={'scaler':sc,'head':best[2]};joblib.dump(model,dest/'model.joblib')
    np.save(dest/'training_ids.npy',m['ids'][train_ids])
    predictions={}; evaluations={}
    for role in ['development','id_validation','ood_test','id_test']:
        mask=m['role']==role;pr=best[3] if role==selection_role else best[2].predict_proba(sc.transform(h[mask]))[:,1]
        predictions[role]=pr
        if role in ['development','id_validation']:
            evaluations[role]=metrics(label(role,m),pr,m['subject'][mask])
    np.savez_compressed(dest/'predictions.npz',**predictions)
    prior=float(ytrain.mean())
    result={'name':name,'training_n':len(train_ids),'training_subjects':sorted(set(m['subject'][train_ids])),
            'training_success':prior,'C':best[1],'trials':trials,'selection_role':selection_role,'metrics':evaluations,
            'development_prior_macro_nll':macro(yd,np.full(len(yd),prior),gd),
            'predictions_sha256':sha(dest/'predictions.npz'),'model_sha256':sha(dest/'model.joblib')}
    if sample_weight is not None:
        result['weighting']={'min':float(sample_weight.min()),'max':float(sample_weight.max()),
                             'sum':float(sample_weight.sum()),'weighted_success':float(np.average(ytrain,weights=sample_weight))}
    write(dest/'result.json',result)
    print(json.dumps({'completed':name,'train_n':len(train_ids),'C':best[1],'development_nll':best[0]}),flush=True)
    return result

def fit(p):
    h,m=load();tr=np.flatnonzero(m['role']=='train');ys=label('train',m)
    ylookup=dict(zip(tr,ys));subj=sorted(set(m['subject'][tr]));seeds=[11,23,37]
    pools={seed:np.random.default_rng(seed).choice(subj,12,replace=False) for seed in seeds}
    budget=min(1000,*[int(np.isin(m['subject'][tr],pool).sum()) for pool in pools.values()])
    specs={}
    for seed in seeds:
        rng=np.random.default_rng(seed)
        narrow=tr[np.isin(m['subject'][tr],pools[seed])]
        specs[f'narrow_{seed}']=balanced_sample(narrow,m['subject'],budget,rng)
        specs[f'broad_{seed}']=balanced_sample(tr,m['subject'],budget,np.random.default_rng(seed))
    specs['broad_all']=tr
    tt=np.flatnonzero(m['role']=='trivia_train');yt=label('trivia_train',m);ylookup.update(dict(zip(tt,yt)))
    specs['broad_plus_trivia']=np.r_[tr,tt]
    result={'matched_budget':budget,'fits':{}}
    for name,idx in specs.items():
        result['fits'][name]=fit_one(name,idx,np.array([ylookup[int(i)] for i in idx]),h,m,p)
    write(ROOT/'linear_development.json',result)
    return result

def paired_boot(d,g,seed=4671024):
    rng=np.random.default_rng(seed);values=[d[g==s] for s in sorted(set(g))]
    means=np.array([v.mean() for v in values]);bs=[]
    for _ in range(2000):bs.append(np.mean([v[rng.integers(len(v),size=len(v))].mean() for v in values]))
    groups=[means[rng.integers(len(means),size=len(means))].mean() for _ in range(2000)]
    return {'macro_nll_difference':float(means.mean()),'within_subject_ci95':np.quantile(bs,[.025,.975]).tolist(),
            'subject_resampling_ci95':np.quantile(groups,[.025,.975]).tolist(),
            'per_subject_difference':dict(zip(sorted(set(g)),means.tolist()))}

def evaluate(p):
    # Explicit candidate lock must exist before evaluation labels are loaded.
    lock=json.loads((ROOT/'candidate_lock.json').read_text())
    h,m=load();names=lock['methods'];result={'lock':lock,'evaluations':{},'comparisons':{}}
    pred={name:dict(np.load(ROOT/'fits'/name/'predictions.npz')) for name in names}
    for name in names:assert sha(ROOT/'fits'/name/'predictions.npz')==lock['prediction_sha256'][name]
    for role in ['ood_test','id_test']:
        y=label(role,m);g=m['subject'][m['role']==role]
        result['evaluations'][role]={name:metrics(y,pred[name][role],g) for name in names}
        for name in names:
            prior=json.loads((ROOT/'fits'/name/'result.json').read_text())['training_success']
            result['evaluations'][role][name]['training_rate_prior_nll']=float(losses(y,np.full(len(y),prior)).mean())
        comparisons={}
        for seed in [11,23,37]:
            a,b=f'broad_{seed}',f'narrow_{seed}'
            comparisons[a+'_minus_'+b]=paired_boot(losses(y,pred[a][role])-losses(y,pred[b][role]),g)
        broad_losses=np.mean([losses(y,pred[f'broad_{s}'][role]) for s in [11,23,37]],axis=0)
        narrow_losses=np.mean([losses(y,pred[f'narrow_{s}'][role]) for s in [11,23,37]],axis=0)
        comparisons['coverage_mean_loss_broad_minus_narrow']=paired_boot(broad_losses-narrow_losses,g)
        comparisons['broad_all_minus_mean_broad_1000']=paired_boot(losses(y,pred['broad_all'][role])-broad_losses,g)
        for a,b in lock['additional_comparisons']:
            comparisons[a+'_minus_'+b]=paired_boot(losses(y,pred[a][role])-losses(y,pred[b][role]),g)
        result['comparisons'][role]=comparisons
        if role=='ood_test':
            mask=np.isin(g,['mmlu:'+s for s in p['math_evaluation_subjects']])
            result['evaluations']['math_test']={name:metrics(y[mask],pred[name][role][mask],g[mask]) for name in names}
    write(ROOT/'evaluation.json',result);return result

def run(stage):
    threadpool_limits(4);ROOT.mkdir(exist_ok=True,parents=True)
    p=json.loads(Path('/root/study/protocol.json').read_text())
    if stage in ['prepare','fit','id_baseline','balanced']:
        code=ROOT/'code';code.mkdir(exist_ok=True)
        for name in ['study.py','remote_run.py','protocol.json']:(code/name).write_bytes((Path('/root/study')/name).read_bytes())
        write(ROOT/'code_hashes.json',{f.name:sha(f) for f in code.iterdir()})
    if stage=='prepare':return prepare(p)
    if stage=='fit':prepare(p);return fit(p)
    if stage=='id_baseline':
        h,m=load();tr=np.flatnonzero(m['role']=='train')
        return fit_one('broad_all_id_selected',tr,label('train',m),h,m,p,selection_role='id_validation')
    if stage=='balanced':
        h,m=load();tr=np.flatnonzero(m['role']=='train');y=label('train',m);g=m['subject'][tr]
        count={s:int((g==s).sum()) for s in set(g)}
        result={}
        for power in [.5,1.]:
            weight=np.array([count[s]**(-power) for s in g]);weight*=len(weight)/weight.sum()
            name='balanced_'+str(power).replace('.','p')
            result[name]=fit_one(name,tr,y,h,m,p,sample_weight=weight)
        write(ROOT/'balanced_development.json',result);return result
    if stage=='evaluate':return evaluate(p)
    if stage=='diagnostics':
        # Fixed-model analysis only, after evaluation. No training or selection.
        h,m=load();y=label('ood_test',m);g=m['subject'][m['role']=='ood_test']
        mask=np.isin(g,['mmlu:'+s for s in p['math_evaluation_subjects']])
        names=['broad_all','balanced_1p0']+[f'{kind}_{s}' for kind in ['broad','narrow'] for s in [11,23,37]]
        pr={name:np.load(ROOT/'fits'/name/'predictions.npz')['ood_test'] for name in names}
        full=losses(y,pr['broad_all']);prior=json.loads((ROOT/'fits/broad_all/result.json').read_text())['training_success']
        comparisons={
            'broad_all_minus_mean_broad_1000':full-np.mean([losses(y,pr[f'broad_{s}']) for s in [11,23,37]],axis=0),
            'broad_all_minus_mean_narrow_1000':full-np.mean([losses(y,pr[f'narrow_{s}']) for s in [11,23,37]],axis=0),
            'broad_all_minus_training_rate_prior':full-losses(y,np.full(len(y),prior)),
            'balanced_selected_minus_broad_all':losses(y,pr['balanced_1p0'])-full}
        result={'math':{k:paired_boot(v[mask],g[mask]) for k,v in comparisons.items()},
                'all_subjects':{k:paired_boot(v,g) for k,v in comparisons.items()}}
        write(ROOT/'fixed_model_diagnostics.json',result);return result
    if stage=='lock':
        requested=json.loads(Path('/root/study/candidate_lock.json').read_text())
        assert not (ROOT/'evaluation.json').exists()
        requested['prediction_sha256']={name:sha(ROOT/'fits'/name/'predictions.npz') for name in requested['methods']}
        write(ROOT/'candidate_lock.json',requested);return requested
    raise ValueError(stage)
