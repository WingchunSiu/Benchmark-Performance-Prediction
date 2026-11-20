"""Frozen-feature probability heads; only development labels select settings."""
import json,time
from pathlib import Path
import numpy as np
from numba import njit
from scipy.special import expit
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from scipy.stats import spearmanr
import joblib
import experiment as ex

SEEDS=[4671030,4671031,4671032]
EPOCHS=20

@njit(cache=True)
def online(x,y,order,alpha0,theta,initial=-1.):
 """Sutton (1992), equations 1--4; theta=0 is matched fixed-step LMS."""
 d=x.shape[1];w=np.zeros(d);w[-1]=y.mean() if initial<0 else initial
 beta=np.full(d,np.log(alpha0));h=np.zeros(d);clamps=0
 for t in range(len(order)):
  i=order[t];delta=y[i]-np.dot(w,x[i])
  if not np.isfinite(delta) or abs(delta)>1e6:return w,beta,False,clamps
  for j in range(d):
   db=theta*delta*x[i,j]*h[j]
   # The original paper recommends limiting individual meta-updates.
   if abs(db)>2:clamps+=1
   beta[j]=max(-10.,min(2.,beta[j]+max(-2.,min(2.,db))))
   a=np.exp(beta[j]);ax=a*x[i,j]
   w[j]+=ax*delta
   h[j]=h[j]*max(0.,1.-ax*x[i,j])+ax*delta
 return w,beta,True,clamps

def clip(p):return np.clip(p,.005,.995)
def losses(y,p):
 p=clip(p);return -y*np.log(p)-(1-y)*np.log1p(-p)

def metrics(y,p):
 if not np.isfinite(p).all():return dict(questions=len(y),valid=False,nll=None,frequency_mae=None,reason='online training diverged')
 p=clip(p);order=np.argsort(p);n=len(y)
 return dict(questions=n,nll=float(losses(y,p).mean()),frequency_mae=float(np.abs(y-p).mean()),
  brier=float(np.mean(p*p-2*p*y+y)),predicted=float(p.mean()),observed=float(y.mean()),
  forecast_error=float(abs(p.mean()-y.mean())),
  attempt_auc=float(roc_auc_score(np.r_[np.ones(n),np.zeros(n)],np.r_[p,p],sample_weight=np.r_[y,1-y])) if 0<y.mean()<1 else None,
  frequency_spearman=float(spearmanr(y,p).statistic) if np.std(p)>1e-10 and np.std(y)>0 else None,
  quintiles=[dict(questions=len(ix),predicted=float(p[ix].mean()),observed=float(y[ix].mean())) for ix in np.array_split(order,5) if len(ix)])

def grid(method):
 if method=='logistic':return [dict(C=c) for c in [10.,100.,1000.,10000.,100000.]]
 if method=='ridge':return [dict(alpha=a) for a in [1.,.1,.01,.001,.0001]]
 if method=='lms':return [dict(alpha0=a,theta=0.) for a in [.01,.1,.3]]
 if method=='idbd':return [dict(alpha0=a,theta=t) for a in [.01,.1,.3] for t in [.01,.1,1.,10.,100.]]
 return [{}]

def fit_head(raw,y,method,params,seed=SEEDS[0],domain=None):
 weights=np.ones(len(y))/len(y)
 if domain is not None:
  weights=np.array([.5/np.sum(domain==g) for g in domain])
 scaler=StandardScaler().fit(raw,sample_weight=weights)
 x=np.ascontiguousarray(scaler.transform(raw)/np.sqrt(raw.shape[1]),dtype=np.float64)
 prior=float(np.dot(weights,y));extra={};beta=None
 if method=='constant':head=prior
 elif method=='logistic':
  head=LogisticRegression(C=params['C'],max_iter=2000,tol=1e-7).fit(np.r_[x,x],np.r_[np.ones(len(y)),np.zeros(len(y))],sample_weight=np.r_[weights*y,weights*(1-y)])
 elif method=='ridge':head=Ridge(alpha=params['alpha'],solver='lsqr',tol=1e-8).fit(x,y,sample_weight=weights)
 else:
  x=np.ascontiguousarray(np.c_[x,np.ones(len(x))]);rng=np.random.default_rng(seed)
  if domain is None:order=np.concatenate([rng.permutation(len(y)) for _ in range(EPOCHS)])
  else:
   a=np.flatnonzero(domain==0);b=np.flatnonzero(domain==1)
   order=np.concatenate([rng.permutation(np.r_[rng.permutation(a),rng.choice(b,len(a),replace=True)]) for _ in range(EPOCHS)])
  head,beta,valid,clamps=online(x,y,order,params['alpha0'],params['theta'],prior)
  extra=dict(valid=bool(valid),meta_step_clamps=int(clamps),learning_rate_quantiles=np.quantile(np.exp(beta),[0,.1,.5,.9,1]).tolist(),updates=len(order))
  if not valid:head[:]=np.nan
 return dict(method=method,scaler=scaler,head=head,params=params,seed=seed,extra=extra,log_learning_rates=beta)

def predict(obj,raw):
 x=obj['scaler'].transform(raw)/np.sqrt(raw.shape[1]);method=obj['method'];head=obj['head']
 if method=='constant':p=np.full(len(raw),head)
 elif method=='logistic':p=head.predict_proba(x)[:,1]
 elif method=='ridge':p=head.predict(x)
 else:p=np.c_[x,np.ones(len(x))]@head
 return clip(p)

def choose(raw,y,tr,dev,method,groups,domain=None):
 trials=[];best=None
 for params in grid(method):
  obj=fit_head(raw[tr],y[tr],method,params,domain=domain)
  p=predict(obj,raw[dev]);score=float(np.mean([losses(y[dev][groups[dev]==g],p[groups[dev]==g]).mean() for g in sorted(set(groups[dev]))])) if np.isfinite(p).all() else 1e20
  trials.append(dict(params=params,dev_macro_nll=score,**obj['extra']))
  if best is None or score<best[0]:best=(score,obj)
 return best[1],trials

def implementation_checks():
 rng=np.random.default_rng(918);x=np.c_[rng.normal(size=(12,6))*.2,np.ones(12)];y=rng.random(12);order=np.tile(np.arange(12),4)
 w,b,valid,_=online(x,y,order,.03,0.);ref=np.zeros(7);ref[-1]=y.mean()
 for i in order:ref+=.03*(y[i]-ref@x[i])*x[i]
 assert valid and np.allclose(w,ref,rtol=1e-12,atol=1e-12)
 w,b,valid,_=online(x,y,order,.03,.1);ref=np.zeros(7);ref[-1]=y.mean();br=np.full(7,np.log(.03));h=np.zeros(7)
 for i in order:
  delta=y[i]-ref@x[i];br=np.clip(br+np.clip(.1*delta*x[i]*h,-2,2),-10,2);a=np.exp(br)
  ref+=a*delta*x[i];h=h*np.maximum(0,1-a*x[i]**2)+a*delta*x[i]
 assert valid and np.allclose(w,ref,rtol=1e-12,atol=1e-12) and np.allclose(b,br)
 return dict(zero_meta_rate_matches_lms=True,scalar_reference_matches=True)

def run(commit):
 from threadpoolctl import threadpool_limits
 threadpool_limits(6);start=time.monotonic();checks=implementation_checks();root=ex.ROOT
 rr=ex.rows();grades=json.loads((root/'grades.json').read_text());by={r['index']:r for r in grades}
 assert all(by[i]['n']>0 for i in range(len(rr)))
 y=np.array([by[i]['successes']/by[i]['n'] for i in range(len(rr))]);raw=np.load(root/'features.npz')['final32'].astype(float)
 roles=np.array([r['role'] for r in rr]);groups=np.array([r['group'] for r in rr]);source=np.array([r['source'] for r in rr])
 train=np.flatnonzero(roles=='train');dev=np.flatnonzero(np.char.startswith(roles,'dev'));test=np.flatnonzero(np.char.startswith(roles,'test'))
 recipes={'old_2396':train[source[train]!='deepmath'],'expanded_4000':train};assert len(recipes['old_2396'])==2396 and len(train)==4000
 methods=['constant','logistic','ridge','lms','idbd'];result={'implementation_checks':checks,'math':{},'selection':{},'stability':{},'swe':{}};fitted={};preds={}
 signature=ex.sha(root/'grades.json')+ex.sha(root/'features.npz')
 for recipe,tr in recipes.items():
  for method in methods:
   name=recipe+'_'+method;dest=root/'fits'/name;dest.mkdir(parents=True,exist_ok=True)
   if (dest/'selection.json').exists() and json.loads((dest/'selection.json').read_text()).get('data_signature')==signature:obj=joblib.load(dest/'head.joblib');selection=json.loads((dest/'selection.json').read_text())
   else:
    obj,trials=choose(raw,y,tr,dev,method,groups);selection=dict(params=obj['params'],trials=trials,train_questions=len(tr),data_signature=signature)
    joblib.dump(obj,dest/'head.joblib');ex.write(dest/'selection.json',selection);commit()
   fitted[name]=obj;preds[name]=predict(obj,raw);result['selection'][name]=selection
   # Hyperparameters are locked before any test metric is computed.
   np.save(dest/'predictions.npy',preds[name]);result['math'][name]={panel:metrics(y[ix],preds[name][ix]) for panel,ix in {'train':tr,'dev':dev,'test':test,**{g:np.flatnonzero((groups==g)&np.char.startswith(roles,'test')) for g in sorted(set(groups[test]))},'math_counting_probability':np.flatnonzero(roles=='test_ood'),'external_aime':np.flatnonzero(roles=='test_external')}.items() if len(ix)}
   if method in ['lms','idbd']:
    st=[dict(seed=SEEDS[0],test=result['math'][name]['test'],extra=obj['extra'])]
    for seed in SEEDS[1:]:
     other=fit_head(raw[tr],y[tr],method,obj['params'],seed=seed);p=predict(other,raw[test]);st.append(dict(seed=seed,test=metrics(y[test],p),extra=other['extra']));joblib.dump(other,dest/f'head_seed{seed}.joblib')
    result['stability'][name]=st
   print(json.dumps({'fitted':name,'params':obj['params'],'dev_nll':result['math'][name]['dev']['nll'],'test_nll':result['math'][name]['test']['nll']}),flush=True);ex.write(root/'progress.json',result);commit()
 # Text baseline uses training-only vocabulary and development-only C selection.
 from sklearn.feature_extraction.text import TfidfVectorizer
 from scipy.sparse import vstack
 text=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=20000,sublinear_tf=True);xt=text.fit_transform([rr[i]['problem'] for i in train]);xa=text.transform([r['problem'] for r in rr]);best=None
 for c in [.01,.1,1,10,100]:
  head=LogisticRegression(C=c,max_iter=2000,tol=1e-6).fit(vstack([xt,xt]),np.r_[np.ones(len(train)),np.zeros(len(train))],sample_weight=np.r_[y[train],1-y[train]])
  p=head.predict_proba(xa)[:,1];score=np.mean([losses(y[dev][groups[dev]==g],p[dev][groups[dev]==g]).mean() for g in sorted(set(groups[dev]))])
  if best is None or score<best[0]:best=(score,c,head,p)
 _,c,head,p=best;preds['text']=p;joblib.dump((text,head),root/'text.joblib');result['selection']['text']={'C':c};result['math']['text']={panel:metrics(y[ix],p[ix]) for panel,ix in {'test':test,'math_counting_probability':np.flatnonzero(roles=='test_ood'),'external_aime':np.flatnonzero(roles=='test_external')}.items() if len(ix)}
 np.savez(root/'math_predictions.npz',**preds,y=y)
 ex.write(root/'math_results.json',result);commit()
 result=swe_comparison(result,raw,y,train,fitted,commit)
 result['seconds']=time.monotonic()-start;result['feature_sha256']=ex.sha(root/'features.npz');result['grades_sha256']=ex.sha(root/'grades.json')
 rng=np.random.default_rng(SEEDS[0]);bs=rng.integers(0,len(test),(2000,len(test)));result['paired_math_comparisons']={}
 for a,b in [('expanded_4000_logistic','old_2396_logistic'),('expanded_4000_idbd','expanded_4000_lms'),('expanded_4000_idbd','expanded_4000_logistic'),('expanded_4000_logistic','expanded_4000_constant')]:
  delta=losses(y[test],preds[a][test])-losses(y[test],preds[b][test]);result['paired_math_comparisons'][a+'_minus_'+b]=dict(nll_difference=float(delta.mean()),task_bootstrap95=np.quantile(delta[bs].mean(1),[.025,.975]).tolist())
 for f in ['experiment.py','learning.py','remote_run.py','PROTOCOL.md']:(root/f).write_bytes((Path('/root/experiment')/f).read_bytes())
 ex.write(root/'fit.json',result);commit();return result

def swe_comparison(result,math_raw,math_y,math_train,fitted,commit):
 root=ex.ROOT;sr=json.loads((ex.SWE/'records.json').read_text());raw=np.load(ex.SWE/'features.npz')['final32'].astype(float);y=np.array([r['successes']/r['scored'] for r in sr]);ids={r['task']:i for i,r in enumerate(sr)}
 folds=json.loads((ex.SWE/'folds.json').read_text());folds=[(np.array([ids[t] for t in f['train']]),np.array([ids[t] for t in f['test']])) for f in folds]
 predictions={};selections={};signature=ex.sha(root/'grades.json')+ex.sha(root/'features.npz')+ex.sha(ex.SWE/'records.json')
 for method in ['constant','logistic','ridge','lms','idbd']:
  math_obj=fitted['expanded_4000_'+method];predictions['math_only_'+method]=predict(math_obj,raw)
  for setting in ['swe_only','joint']:
   name=setting+'_'+method;p=np.zeros(len(y));details=[]
   for fold,(tr,te) in enumerate(folds):
    dest=root/'swe_fits'/f'{name}_{fold}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'head.joblib').exists() and json.loads((dest/'selection.json').read_text()).get('data_signature')==signature:obj=joblib.load(dest/'head.joblib');detail=json.loads((dest/'selection.json').read_text())
    else:
     if setting=='swe_only':
      # SWE-only settings selected without outer-fold labels.
      scores=[]
      for params in grid(method):
       losses_all=[]
       for a,b in KFold(3,shuffle=True,random_state=SEEDS[0]+fold).split(tr):
        o=fit_head(raw[tr[a]],y[tr[a]],method,params);q=predict(o,raw[tr[b]])
        losses_all.extend(losses(y[tr[b]],q) if np.isfinite(q).all() else np.full(len(b),1e20))
       scores.append(float(np.mean(losses_all)))
      params=grid(method)[int(np.argmin(scores))];obj=fit_head(raw[tr],y[tr],method,params);detail=dict(params=params,inner_scores=scores)
     else:
      # Transfer optimizer settings selected on math development data, then
      # retain both domains with equal objective mass; no SWE test selection.
      params=math_obj['params'];xx=np.r_[math_raw[math_train],raw[tr]];yy=np.r_[math_y[math_train],y[tr]];domain=np.r_[np.zeros(len(math_train),dtype=int),np.ones(len(tr),dtype=int)]
      obj=fit_head(xx,yy,method,params,domain=domain);detail=dict(params=params,selection='math development',math_questions=len(math_train),swe_tasks=len(tr))
     detail['data_signature']=signature;joblib.dump(obj,dest/'head.joblib');ex.write(dest/'selection.json',detail);commit()
    p[te]=predict(obj,raw[te]);details.append(detail)
   predictions[name]=p;selections[name]=details
   print(json.dumps({'swe':name,'nll':metrics(y,p)['nll'],'mae':metrics(y,p)['frequency_mae']}),flush=True)
 result['swe']={name:metrics(y,p) for name,p in predictions.items()};result['swe_selection']=selections
 result['swe_counts']=dict(tasks=len(sr),scored=sum(r['scored'] for r in sr));np.savez(root/'swe_predictions.npz',**predictions,y=y)
 return result

def existing_math(commit):
 """Optimizer-only comparison on the already audited Qwen3-8B collection."""
 from threadpoolctl import threadpool_limits
 threadpool_limits(6);start=time.monotonic();root=ex.ROOT/'existing_8b';root.mkdir(parents=True,exist_ok=True)
 rr=[json.loads(s) for s in (ex.OLD/'records.jsonl').read_text().splitlines()]
 grades=json.loads((ex.OLD/'grades.json').read_text());y=np.array([g['successes']/g['n'] for g in grades]);assert [g['index'] for g in grades]==list(range(len(rr)))
 raw=np.load(ex.OLD/'features.npy')[:,1].astype(float);role=np.array([r['role'] for r in rr]);groups=np.array([r['group'] for r in rr])
 excluded=json.loads((ex.OLD/'quality_decisions.json').read_text())['exclude_training_indices']
 train=np.flatnonzero((role=='train')&~np.isin(np.arange(len(rr)),excluded));dev=np.flatnonzero(np.char.startswith(role,'dev'));test=np.flatnonzero(np.char.startswith(role,'test'))
 result=dict(model='Qwen/Qwen3-8B',train_questions=len(train),feature='final normalized layer 36',checks=implementation_checks(),methods={},selection={},stability={});preds={}
 for method in ['constant','logistic','ridge','lms','idbd']:
  dest=root/method;dest.mkdir(exist_ok=True)
  if (dest/'selection.json').exists() and len(json.loads((dest/'selection.json').read_text()))==len(grid(method)):obj=joblib.load(dest/'head.joblib');trials=json.loads((dest/'selection.json').read_text())
  else:
   obj,trials=choose(raw,y,train,dev,method,groups);joblib.dump(obj,dest/'head.joblib');ex.write(dest/'selection.json',trials);commit()
  p=predict(obj,raw);preds[method]=p;result['selection'][method]=dict(params=obj['params'],trials=trials)
  result['methods'][method]={name:metrics(y[ix],p[ix]) for name,ix in {'train':train,'test_all':test,'test_id':np.flatnonzero(role=='test_id'),'test_ood':np.flatnonzero(role=='test_ood')}.items()}
  if method in ['lms','idbd']:
   result['stability'][method]=[dict(seed=SEEDS[0],test=result['methods'][method]['test_all'],extra=obj['extra'])]
   for seed in SEEDS[1:]:
    other=fit_head(raw[train],y[train],method,obj['params'],seed);q=predict(other,raw[test]);result['stability'][method].append(dict(seed=seed,test=metrics(y[test],q),extra=other['extra']));joblib.dump(other,dest/f'head{seed}.joblib')
  ex.write(root/'progress.json',result);commit();print(json.dumps({'existing_8b':method,'params':obj['params'],'test_nll':result['methods'][method]['test_all']['nll']}),flush=True)
 np.savez(root/'predictions.npz',**preds,y=y);result['seconds']=time.monotonic()-start;ex.write(root/'results.json',result);commit();return result

def joint_tuned(commit):
 """Select joint-head regularization on inner SWE folds, same as SWE-only."""
 from threadpoolctl import threadpool_limits
 threadpool_limits(6);root=ex.ROOT;start=time.monotonic()
 rr=ex.rows();trm=np.array([r['index'] for r in rr if r['role']=='train']);grades={g['index']:g for g in json.loads((root/'grades.json').read_text())}
 mx=np.load(root/'features.npz')['final32'][trm].astype(float);my=np.array([grades[i]['successes']/grades[i]['n'] for i in trm])
 sr=json.loads((ex.SWE/'records.json').read_text());sx=np.load(ex.SWE/'features.npz')['final32'].astype(float);sy=np.array([r['successes']/r['scored'] for r in sr]);ids={r['task']:i for i,r in enumerate(sr)}
 folds=[(np.array([ids[t] for t in f['train']]),np.array([ids[t] for t in f['test']])) for f in json.loads((ex.SWE/'folds.json').read_text())]
 predictions=np.zeros(len(sy));details=[];dest=root/'joint_tuned';dest.mkdir(exist_ok=True)
 def fit(tr,params):return fit_head(np.r_[mx,sx[tr]],np.r_[my,sy[tr]],'logistic',params,domain=np.r_[np.zeros(len(mx),dtype=int),np.ones(len(tr),dtype=int)])
 for fold,(tr,te) in enumerate(folds):
  scores=[]
  for params in grid('logistic'):
   ll=[]
   for a,b in KFold(3,shuffle=True,random_state=SEEDS[0]+fold).split(tr):
    obj=fit(tr[a],params);p=predict(obj,sx[tr[b]]);ll.extend(losses(sy[tr[b]],p))
   scores.append(float(np.mean(ll)))
  params=grid('logistic')[int(np.argmin(scores))];obj=fit(tr,params);predictions[te]=predict(obj,sx[te]);joblib.dump(obj,dest/f'fold{fold}.joblib')
  details.append(dict(fold=fold,params=params,inner_scores=scores));commit();print(json.dumps({'joint_tuned_fold':fold,'C':params['C']}),flush=True)
 previous=np.load(root/'swe_predictions.npz');base=previous['swe_only_logistic'];delta=losses(sy,predictions)-losses(sy,base);rng=np.random.default_rng(SEEDS[0]);bs=rng.integers(0,len(sy),(4000,len(sy)))
 result=dict(method='joint logistic, nested SWE regularization selection',metrics=metrics(sy,predictions),swe_only=metrics(sy,base),selection=details,nll_difference_vs_swe_only=float(delta.mean()),task_bootstrap95=np.quantile(delta[bs].mean(1),[.025,.975]).tolist(),seconds=time.monotonic()-start)
 np.save(dest/'predictions.npy',predictions);ex.write(root/'joint_tuned.json',result);commit();return result

def existing_generalization(commit):
 root=ex.ROOT/'existing_8b';general=ex.GENERAL
 rr=[json.loads(s) for s in (general/'records.jsonl').read_text().splitlines()];gg=json.loads((general/'grades.json').read_text())
 excluded={v['index'] for v in json.loads((general/'quality_decisions.json').read_text())['quarantine']};keep=np.array([i for i in json.loads((general/'eligibility.json').read_text())['eligible_indices'] if i not in excluded])
 raw=np.load(general/'features.npy')[:,1].astype(float);y=np.array([g['successes']/g['n'] for g in gg]);groups=np.array([r['panel'] for r in rr]);result={'questions':len(keep),'methods':{},'description':'Apply fixed 8B heads without refitting to the existing audited nine-panel evaluation'};preds={}
 for method in ['constant','logistic','ridge','lms','idbd']:
  obj=joblib.load(root/method/'head.joblib');p=predict(obj,raw);preds[method]=p
  panels={name:metrics(y[ix],p[ix]) for name,ix in [('all',keep)]+[(g,keep[groups[keep]==g]) for g in sorted(set(groups[keep]))]}
  result['methods'][method]=dict(panels=panels,macro_nll=float(np.mean([v['nll'] for k,v in panels.items() if k!='all'])),macro_forecast_error=float(np.mean([v['forecast_error'] for k,v in panels.items() if k!='all'])))
 np.savez(root/'generalization_predictions.npz',**preds,y=y,keep=keep);ex.write(root/'generalization.json',result);commit();return result
