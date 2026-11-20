"""Aggregate audit only. Local logistic IRLS capacity is a diagnostic, not a bound."""
import hashlib
import json
from pathlib import Path
import time
import unicodedata
import re
import numpy as np
import pandas as pd
import joblib
from scipy.linalg import eigvalsh
from scipy.special import expit

BASE=Path('/runs/cs467-official-coverage-20261107-v1')
DOMAIN=Path('/runs/cs467-domain-experts-20261107-v1')
OUT=Path('/runs/cs467-sample-scale-sizing-20261107-v1')
CATEGORIES=['chemistry','engineering','math']
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canon(s):return re.sub(r'\s+','',unicodedata.normalize('NFKC',s)).casefold()

def degrees(x,p,C):
    w=p*(1-p);assert w.sum()>0
    centered=x-np.average(x,axis=0,weights=w)
    a=centered*np.sqrt(w)[:,None];mu=np.maximum(eigvalsh(a@a.T,check_finite=False),0.)
    shrink=mu/(mu+1/C)
    return {'local_effective_df':float(1+shrink.sum()),'slope_effective_df':float(shrink.sum()),
            'unpenalized_intercept_df':1,'sum_loss_l2_precision':float(1/C),
            'mean_loss_l2_lambda':float(1/(len(x)*C)),
            'weighted_spectrum_trace':float(mu.sum()),'largest_weighted_eigenvalue':float(mu[-1])}

def sanity():
    rng=np.random.default_rng(467110715);x=rng.normal(size=(17,4));p=expit(rng.normal(size=17));C=.13
    z=np.column_stack([np.ones(len(x)),x]);h=z.T@(p[:,None]*(1-p[:,None])*z)
    penalty=np.diag([0.]+[1/C]*x.shape[1]);direct=np.trace(np.linalg.solve(h+penalty,h))
    fast=degrees(x,p,C)['local_effective_df']
    checks={'dual_gram_equals_direct_augmented_hessian':bool(abs(direct-fast)<1e-11),
            'large_penalty_retains_only_intercept':bool(abs(degrees(x,p,1e-12)['local_effective_df']-1)<1e-9),
            'small_penalty_recovers_full_rank':bool(abs(degrees(x,p,1e12)['local_effective_df']-5)<.01)}
    assert all(checks.values()),checks
    return checks

def inspect_capacity():
    started=time.time();assert read(DOMAIN/'verification.json')['all_passed']
    rr=[json.loads(line) for line in (BASE/'records.jsonl').open()]
    cats=np.array([row['official']['category'] for row in rr]);use=np.array(['mixed' in row['recipes'] for row in rr]);dev=np.array([row['role']=='dev' for row in rr])
    result={'scope':'Local IRLS effective degrees of freedom for the already fitted L2-logistic success heads. Diagnostic approximation; does not estimate an exact sufficient sample size.',
            'formula':'df_local = 1 + sum_j mu_j / (mu_j + 1/C), mu_j eigenvalues of weighted-centered X^T W X, W_i=p_i*(1-p_i). Intercept unpenalized.',
            'objective':'Sum BCE + ||w||^2/(2*C), equivalently mean BCE + ||w||^2/(2*n*C).',
            'checks':sanity(),'solvers':{},'available':{},'sources':{}}
    for solver in ['qwen17','qwen8']:
        source=BASE/solver;parent=joblib.load(source/'fits/mixed__final_logistic.joblib')
        domain=joblib.load(DOMAIN/solver/'heads.joblib')
        x=parent['transform'].transform(np.load(source/'features.npy').astype(np.float32)).astype(np.float64)
        y=np.full(len(rr),np.nan)
        for cat in CATEGORIES:
            value=read(source/'labels'/f'{cat}.json');y[value['indices']]=value['labels']
        models={'pooled':(parent['head'],use,dev)}
        for cat,expert in zip(CATEGORIES,domain['experts']):models['expert_'+cat]=(expert,use&(cats==cat),dev&(cats==cat))
        result['solvers'][solver]={}
        for name,(model,tr,dv) in models.items():
            z=model.decision_function(x);p=expit(z)
            value=degrees(x[tr],p[tr],model.C);n=int(tr.sum());params=int(model.coef_.size+model.intercept_.size)
            value.update({'train_questions':n,'successes':int(y[tr].sum()),'failures':int(n-y[tr].sum()),
                          'nominal_parameters':params,'C':float(model.C),'questions_per_local_df':n/value['local_effective_df'],
                          'train_nll':float((np.logaddexp(0,z[tr])-y[tr]*z[tr]).mean()),
                          'dev_nll':float((np.logaddexp(0,z[dv])-y[dv]*z[dv]).mean())})
            result['solvers'][solver][name]=value
        result['sources'][solver]={'features':sha(source/'features.npy'),'pooled_head':sha(source/'fits/mixed__final_logistic.joblib'),
                                   'domain_heads':sha(DOMAIN/solver/'heads.joblib')}
    raw=list((BASE/'source_cache').rglob('test-00000-of-00001.parquet'));assert len(raw)==1
    records=pd.read_parquet(raw[0]).to_dict('records');reserved=set()
    for pattern in ['cs467-*/reserve.jsonl','cs467-*/records.jsonl']:
        for path in Path('/runs').glob(pattern):
            for line in path.open():
                r=json.loads(line);stem=r.get('official',{}).get('question',r.get('stem',r.get('problem','')))
                if stem:reserved.add(canon(stem))
    for cat in CATEGORIES:
        fresh={canon(r['question']) for r in records if r['category']==cat and canon(r['question']) not in reserved}
        existing=int(((cats==cat)&np.array([r['role']=='train' for r in rr])).sum())
        result['available'][cat]={'already_labeled_official_train':existing,'fresh_unique_unreserved':len(fresh),
                                   'maximum_train_pool':existing+len(fresh)}
    result['balanced_maximum_per_domain']=min(v['maximum_train_pool'] for v in result['available'].values())
    result['planned_sizes']=[600,1200,2100]
    result['planned_per_domain']=[200,400,700]
    result['new_questions_for_2100']=sum(max(0,700-v['already_labeled_official_train']) for v in result['available'].values())
    result['new_outcomes_for_both_solvers']=2*result['new_questions_for_2100']
    result['statistical_se_ratio_700_over_200']=float(np.sqrt(200/700))
    result['seconds']=time.time()-started;return result
