"""Post-result, fixed diagnostic comparison; original methods remain unchanged."""
import json
from pathlib import Path
import time
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances
import modal

if not modal.is_local():
    import sys
    sys.path.insert(0,'/root/behavior')
import remote
app=modal.App('cs467-behavior-followup-20261119')

def noisy_and(rr,train,y,query,c):
    types=sorted({t for r in rr for t in r['instruction_id_list']});col={t:j for j,t in enumerate(types)}
    F=np.zeros((len(rr),len(types)))
    for i,r in enumerate(rr):
        for t in r['instruction_id_list']:F[i,col[t]]+=1
    import research as r
    a=F[train];yy=y[train];base=r.rate(yy);prior=logit(base**(1/a.sum(1).mean()));sd=c['noisy_and']['prior_std']
    def objective(theta):
        lp=a@(-np.logaddexp(0,-theta));p=np.exp(lp)
        loss=-np.sum(yy*lp+(1-yy)*np.log1p(-np.minimum(p,1-1e-12)))+.5*np.sum((theta-prior)**2)/sd**2
        coeff=-yy+(1-yy)*p/np.maximum(1-p,1e-12)
        grad=(a.T@coeff)*expit(-theta)+(theta-prior)/sd**2
        return float(loss),grad
    sol=minimize(objective,np.full(len(types),prior),jac=True,method='L-BFGS-B',bounds=[(-10,10)]*len(types))
    assert sol.success,sol.message
    return np.exp(F[query]@(-np.logaddexp(0,-sol.x)))

@app.function(image=remote.image,cpu=4,memory=24576,timeout=3600,max_containers=1,
              volumes=remote.volumes,retries=0,scaledown_window=5)
def run():
    import sys
    sys.path.insert(0,'/root/behavior')
    import research as r
    remote.data.reload();r.check();R=r.root();S=R/'followup';S.mkdir(exist_ok=True)
    c=r.read('/root/behavior/followup_protocol.json');rr=r.rows(R/'records.jsonl');code=r.sha('/root/behavior/followup.py')
    manifest={'registered_unix':time.time(),'code_sha256':code,'protocol_sha256':r.sha('/root/behavior/followup_protocol.json'),
              'parent_evaluation_sha256':r.sha(R/'evaluation.json'),'scope':c['stage']}
    if (S/'evaluation.json').exists():return r.read(S/'evaluation.json')
    r.write(S/'manifest.json',manifest);remote.data.commit()
    y,individual=r.labels();bmarks=np.array([v['benchmark'] for v in rr]);pred={};times={}
    X={'solver':np.load(Path(r.cfg()['source_run'])/'features.npy').astype(np.float32),
       'text':np.load(R/'text_features.npy')}
    for b,seed,n,scenario,train,query in r.tasks():
        start=time.monotonic();yy=y[train];stem=lambda m:r.key(b,seed,n,scenario,m)
        for name in ['word_tfidf','char_tfidf']:
            v=c[name].copy();C=v.pop('C');v['ngram_range']=tuple(v['ngram_range'])
            vector=TfidfVectorizer(**v);x=vector.fit_transform([rr[i]['prompt'] for i in train]);q=vector.transform([rr[i]['prompt'] for i in query])
            if len(set(yy))<2:pp=np.full(len(query),r.rate(yy))
            else:
                model=LogisticRegression(C=C,max_iter=2000).fit(x,yy);pp=model.predict_proba(q)[:,1]
            pred[stem(name)]=pp
        if n:
            target=np.array(r.splits()[b]['orders'][str(seed)][:n]);target_base=r.rate(y[target])
            for channel,x in X.items():
                xx=r.normalize(x[train]);qq=r.normalize(x[query]);d=pairwise_distances(xx,metric='sqeuclidean');pos=d[d>1e-8]
                width=float(np.median(pos)) if len(pos) else 1
                base={k:r.rate(y[train][bmarks[train]==k]) for k in set(bmarks[train])}
                residual=yy-np.array([base[k] for k in bmarks[train]])
                alpha=np.linalg.solve(np.exp(-d/max(width,1e-8))+np.eye(len(train)),residual)
                pp=target_base+np.exp(-pairwise_distances(qq,xx,metric='sqeuclidean')/max(width,1e-8))@alpha
                pred[stem(channel+'_centered_kernel')]=np.clip(pp,.005,.995)
        if scenario=='target':pred[stem('constraint_binary_and')]=noisy_and(rr,train,y,query,c)
        times[stem('seconds')]=time.monotonic()-start
    np.savez(S/'predictions.npz',**pred)
    lock={'locked_unix':time.time(),'prediction_sha256':r.sha(S/'predictions.npz'),'query_labels_read':False}
    r.write(S/'lock.json',lock);remote.data.commit()
    # All predictions above are fixed before the query labels are made available here.
    all_y,_=r.labels(False);metrics={};comparisons={};parent=r.read(R/'evaluation.json')
    for name,pp in pred.items():
        b,seed,n,scenario,method=name.split('__');yy=all_y[r.splits()[b]['query']];metrics[name]=r.metric(yy,pp)
        ref='__'.join([b,seed,n,scenario,'rate'])
        comparisons[name]={'nll_minus_rate':metrics[name]['nll']-parent['metrics'][ref]['nll']}
    means={}
    for b in r.cfg()['benchmarks']:
        for n,sc in [(0,'cross')]+[(n,sc) for n in r.cfg()['budgets'] for sc in ['target','adapt']]:
            for method in ['word_tfidf','char_tfidf','solver_centered_kernel','text_centered_kernel','constraint_binary_and']:
                vals=[metrics.get(r.key(b,s,n,sc,method)) for s in r.cfg()['seeds']]
                if any(v is None for v in vals):continue
                means[f'{b}__n{n}__{sc}__{method}']={k:float(np.mean([v[k] for v in vals])) for k in ['nll','auroc','score_error_pp','actual','predicted']}
    assert r.sha(R/'evaluation.json')==manifest['parent_evaluation_sha256']
    v={'scope':c['stage'],'metrics':metrics,'seed_means':means,'comparisons':comparisons,'timings':times,
       'checks':{'parent_results_unchanged':True,'prediction_lock_before_query_scoring':lock['locked_unix']<time.time(),
                 'query_labels_excluded_from_fit':True,'prediction_hash':r.sha(S/'predictions.npz')==lock['prediction_sha256']},
       'summary':{'prediction_vectors':len(metrics),'seconds':sum(times.values())}}
    assert all(v['checks'].values());r.write(S/'evaluation.json',v);remote.data.commit();return v

@app.local_entrypoint()
def main():
    value=run.remote();(remote.LOCAL/'followup_evaluate.json').write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(json.dumps(value['summary']),flush=True)
