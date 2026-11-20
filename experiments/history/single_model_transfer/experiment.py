"""Two focused analyses of existing data. Source runs are read-only."""
import hashlib
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def read_rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def loss(y, p):
    p = np.clip(p, 1e-7, 1-1e-7)
    return -y*np.log(p)-(1-y)*np.log1p(-p)


def metric(y, p):
    bins = np.minimum((p*5).astype(int), 4)
    return dict(n=len(y), success=float(y.mean()), prediction=float(p.mean()),
                probability_bias=float((p-y).mean()), nll=float(loss(y,p).mean()),
                brier=float(np.mean((p-y)**2)), auroc=float(roc_auc_score(y,p)),
                bins=[dict(lower=b/5, upper=(b+1)/5, n=int((bins==b).sum()),
                           prediction=float(p[bins==b].mean()), success=float(y[bins==b].mean()))
                      for b in range(5) if (bins==b).any()])


def paired(d, seed):
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(len(d),size=len(d))].mean() for _ in range(2000)]
    return dict(difference=float(d.mean()), ci95=np.quantile(bs,[.025,.975]).tolist(), n=len(d))


def calibrator(p, y):
    z = logit(np.clip(p,1e-7,1-1e-7))
    def fg(ab):
        t = ab[0]*z+ab[1]
        e = expit(t)-y
        return np.mean(np.logaddexp(0,t)-y*t), np.array([(e*z).mean(),e.mean()])
    fit = minimize(fg,[1.,0.],jac=True,method='L-BFGS-B',bounds=[(.1,5),(-5,5)])
    assert fit.success, fit.message
    return fit.x


def apply_cal(p, ab):
    return expit(ab[0]*logit(np.clip(p,1e-7,1-1e-7))+ab[1])


def choose(X,V,y,yv,p):
    trials=[]; best=None
    for c in p['C_grid']:
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            lm=LogisticRegression(C=c,max_iter=p['max_iter'],tol=1e-5).fit(X,y)
        pred=lm.predict_proba(V)[:,1]
        score=float(loss(yv,pred).mean())
        trials.append(dict(C=c,validation_nll=score,iterations=int(lm.n_iter_[0])))
        if best is None or score<best[0]: best=(score,lm,pred,c)
    return best,trials


def transfer(base,out,p):
    recs={r['index']:r for r in read_rows(base/'records.jsonl')}
    labels={r['index']:r['rate'] for split in ['train','validation']
            for r in json.loads((base/f'labels_{split}.json').read_text())['rows']}
    with np.load(base/'features_fit.npz') as a:
        ids=a['ids']; h=a['h'].astype(np.float32)
    records=[recs[int(i)] for i in ids]
    assert all(r['split'] in ['train','validation'] for r in records)
    assert len({r['group_id'] for r in records})==len(records)
    y=np.array([labels[int(i)] for i in ids])
    domain=np.array([r['domain'] for r in records])
    text=np.array([r['problem'] for r in records])
    # Stable hash boundaries do not inspect correctness, text features, or source counts.
    u=np.array([int(hashlib.sha256(f"{p['seed']}:{r['group_id']}".encode()).hexdigest()[:16],16)/2**64 for r in records])
    split=np.where(u<.7,'train',np.where(u<.8,'validation','test'))
    np.savez_compressed(out/'split.npz',ids=ids,split=split,domain=domain)
    report={'counts':{d:{s:int(((domain==d)&(split==s)).sum()) for s in ['train','validation','test']} for d in p['sources']},
            'selection':{},'evaluation':{},'comparisons':{}}
    models={}; predictions={}
    for source in p['sources']:
        tr=(domain==source)&(split=='train'); va=(domain==source)&(split=='validation'); te=split=='test'
        assert not np.any(tr&te) and not np.any(va&te)
        prior=y[tr].mean()
        predictions[source+'_prior']=np.full(te.sum(),prior)
        for kind in ['features','tfidf']:
            if kind=='features':
                transform=StandardScaler().fit(h[tr]); X=transform.transform(h[tr]); V=transform.transform(h[va]); T=transform.transform(h[te])
            else:
                transform=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=30000,sublinear_tf=True)
                X=transform.fit_transform(text[tr]); V=transform.transform(text[va]); T=transform.transform(text[te])
            best,trials=choose(X,V,y[tr],y[va],p)
            ab=calibrator(best[2],y[va]); pred=best[1].predict_proba(T)[:,1]
            key=source+'_'+kind; predictions[key]=pred;predictions[key+'_calibrated']=apply_cal(pred,ab)
            models[key]=dict(transform=transform,head=best[1],calibration=ab)
            report['selection'][key]=dict(C=best[3],trials=trials,calibration=ab.tolist(),train_n=int(tr.sum()),validation_n=int(va.sum()))
            print(json.dumps({'fit_complete':key,'C':best[3]}),flush=True)
    # All fitting and selection completed before test metrics are calculated.
    joblib.dump(models,out/'transfer_heads.joblib')
    np.savez_compressed(out/'transfer_predictions.npz',ids=ids[te],y=y[te],domain=domain[te],**predictions)
    for dest in p['sources']:
        mask=domain[te]==dest; yy=y[te][mask]
        report['evaluation'][dest]={name:metric(yy,pr[mask]) for name,pr in predictions.items()}
        other=next(d for d in p['sources'] if d!=dest)
        pairs=[(source+'_features',source+'_'+baseline) for source in p['sources'] for baseline in ['prior','tfidf']]
        pairs += [(other+'_features',dest+'_features'),(other+'_features_calibrated',dest+'_features_calibrated')]
        report['comparisons'][dest]={a+'_minus_'+b:paired(loss(yy,predictions[a][mask])-loss(yy,predictions[b][mask]),p['seed']) for a,b in pairs}
    report['source_sha256']={name:sha(base/name) for name in ['records.jsonl','features_fit.npz','labels_train.json','labels_validation.json']}
    return report


def self_comparison(root,p):
    manifest=json.loads((root/'manifest.json').read_text()); names=manifest['target_names']
    with np.load(root/'labels_test.npz') as a: ids=a['ids']; y=a['y'].astype(float)
    with np.load(root/'test_predictions.npz') as a:
        assert np.array_equal(ids,a['ids'])
        pred={e:a[e+'_heads'].copy() for e in ['4b','8b']}
    heads=joblib.load(root/'assessor_heads.joblib'); raw={}
    for e in ['4b','8b']:
        obj=heads[e+'_heads']
        with np.load(root/f'features_{e}.npz') as a:
            assert np.array_equal(a['ids'],np.arange(len(a['ids'])))
            H=obj['transformer'].transform(a['h'][ids])
        raw[e]=np.column_stack([m.predict_proba(H)[:,1] for m in obj['heads']])
        reconstructed=np.column_stack([apply_cal(raw[e][:,j],obj['calibration'][j]) for j in range(len(names))])
        assert np.max(np.abs(reconstructed-pred[e]))<1e-6
    report={}
    for kind,ps in [('raw',raw),('calibrated',pred)]:
        delta=loss(y,ps['8b'])-loss(y,ps['4b'])
        report[kind]={'per_target':{name:{'4b':metric(y[:,j],ps['4b'][:,j]),'8b':metric(y[:,j],ps['8b'][:,j]),
                                        '8b_minus_4b_nll':paired(delta[:,j],p['seed'])} for j,name in enumerate(names)},
                      'self_extra_advantage':paired(delta[:,0]-delta[:,1:].mean(1),p['seed'])}
    report['interpretation']='Negative 8b_minus_4b means 8B features perform better. Negative self_extra_advantage means a larger observed 8B advantage on itself than the mean advantage on the other two targets; NOT causal identification of self-knowledge (size, task difficulty, and target policy remain confounded).'
    return report


def run(base,shared,out,p):
    threadpool_limits(4)
    out.mkdir(parents=True,exist_ok=True)
    report={'protocol':p,'transfer':transfer(base,out,p),'self_comparison':self_comparison(shared,p)}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
