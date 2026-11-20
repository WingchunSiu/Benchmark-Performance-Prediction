"""Domain-partitioned heads. Raw data remain on Modal; return only aggregates."""
import copy
import hashlib
import json
from pathlib import Path
import random
import time
from collections import Counter
import numpy as np
import joblib
from scipy.special import expit,logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import official_io as io

CODE=Path('/root/domain_experts')
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def config():return read(CODE/'protocol.json')
def roots():
    c=config();return Path(c['run']),Path(c['source_run'])
def initialize_io():
    io.CODE=CODE;io.ROOT=roots()[0]

def pool():
    import pandas as pd
    c=config();root,base=roots();manifest=read(base/'manifest.json')
    candidates=list((base/'source_cache').rglob('test-00000-of-00001.parquet'))
    assert len(candidates)==1,candidates
    assert sha(candidates[0])==manifest['source_sha256']['test']
    rows=pd.read_parquet(candidates[0]).to_dict('records')
    reserved=set();sources={}
    for pattern in ['cs467-*/reserve.jsonl','cs467-*/records.jsonl']:
        for p in sorted(Path('/runs').glob(pattern)):
            if p.parent==root:continue
            sources[str(p)]=sha(p)
            for line in p.open():
                r=json.loads(line)
                stem=r.get('official',{}).get('question',r.get('stem',r.get('problem','')))
                if stem:reserved.add(io.canon(stem))
    selected={};counts={};seen=set()
    for cat in c['categories']:
        raw=sorted([r for r in rows if r['category']==cat],key=lambda r:int(r['question_id']))
        fresh=[]
        for r in raw:
            stem=io.canon(r['question'])
            if stem in reserved or stem in seen:continue
            seen.add(stem);fresh.append(r)
        counts[cat]={'dataset':len(raw),'unreserved_unique':len(fresh),'required':c['new_test_per_category']}
        random.Random(str(c['seed'])+'/'+cat).shuffle(fresh)
        selected[cat]=fresh[:c['new_test_per_category']]
    return selected,counts,sources,sha(candidates[0])

def audit(commit):
    _,counts,sources,digest=pool()
    return {'available':counts,'enough_for_fixed_plan':all(v['unreserved_unique']>=v['required'] for v in counts.values()),
            'source_parquet_sha256':digest,'reservation_files':len(sources),
            'existing_training_per_domain':config()['reuse_training'],'new_train_rollouts_needed':0,
            'new_test_questions_planned':sum(v['required'] for v in counts.values()),'new_outcomes_planned':2*sum(v['required'] for v in counts.values()),
            'scope':'Availability audit only; no samples saved, labels read or GPU jobs started.'}

def code_hashes():
    names=['research.py','official_io.py','remote.py','protocol.json','DESIGN.md','official_sources.json',
           'official/evaluate_from_local.py','official/cot_prompt_lib/initial_prompt.txt','official/LICENSE']
    return {name:sha(CODE/name) for name in names}

def source_hashes():
    _,base=roots();c=config();names=['records.jsonl','manifest.json','validation.json','verification.json',
                                  'code/protocol.json','code/official_sources.json']
    for s in c['solvers']:
        names += [s+'/'+n for n in ['features.npy','features.json','prompts.jsonl','logits.npz','fit.json','prediction_lock.json']]
        names += [f'{s}/fits/mixed__{name}.joblib' for name in ['final_logistic','length','tfidf']]
        names += [f'{s}/labels/{cat}.json' for cat in c['categories']]
    return {name:sha(base/name) for name in names}

def prepare(commit):
    from transformers import AutoTokenizer
    initialize_io();c=config();root,base=roots();root.mkdir(exist_ok=True)
    if (root/'manifest.json').exists():
        v=read(root/'manifest.json');assert v['code_sha256']==code_hashes() and v['source_sha256']==source_hashes();return v
    assert read(base/'verification.json')['all_passed'];sanity_checks=sanity()
    assert sha(CODE/'official_io.py')==sha(base/'code/research.py')
    chosen,counts,reservations,parquet_hash=pool()
    assert all(v['unreserved_unique']>=v['required'] for v in counts.values()),counts
    module=io.official();rr=[]
    for cat in c['categories']:
        raw=copy.deepcopy(chosen[cat])
        for row in raw:
            row['options']=list(row['options']);row['answer_index']=int(row['answer_index']);row['question_id']=int(row['question_id'])
        for row in module.preprocess(raw):rr.append({'index':len(rr),'role':'test','official':row})
    assert len(rr)==600 and len({io.canon(r['official']['question']) for r in rr})==600
    (root/'records.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rr))
    (root/'reserve.jsonl').write_text(''.join(json.dumps({'stem':row['official']['question'],'role':'test'})+'\n' for row in rr))
    (root/'validation.json').write_bytes((base/'validation.json').read_bytes());examples=read(root/'validation.json')
    prompt_stats={}
    for solver,spec in c['solvers'].items():
        tok=AutoTokenizer.from_pretrained(spec['model'],revision=spec['revision'])
        pp=[io.fit_prompt(module,tok,examples,row['official']) for row in rr];dest=root/solver;dest.mkdir(exist_ok=True)
        (dest/'prompts.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in pp));lengths=[len(p['tokens']) for p in pp]
        prompt_stats[solver]={'sha256':sha(dest/'prompts.jsonl'),'minimum_tokens':min(lengths),'maximum_tokens':max(lengths),
                              'demonstrations':dict(Counter(p['demonstrations'] for p in pp))}
    for name in code_hashes():
        p=root/'code'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((CODE/name).read_bytes())
    value={'registered_unix':time.time(),'scope':c['scope'],'code_sha256':code_hashes(),'source_sha256':source_hashes(),
           'records_sha256':sha(root/'records.jsonl'),'reserve_sha256':sha(root/'reserve.jsonl'),
           'validation_sha256':sha(root/'validation.json'),'source_parquet_sha256':parquet_hash,
           'reservation_sources':reservations,'availability':counts,'new_questions':600,'new_outcomes_planned':1200,
           'train_questions':600,'dev_questions':180,'train_per_domain':c['reuse_training'],
           'prompt_stats':prompt_stats,'outcomes_exist':False,'primary_comparison':c['primary_comparison'],
           'sanity':sanity_checks}
    write(root/'manifest.json',value);commit();return value

def old_rows():return [json.loads(line) for line in (roots()[1]/'records.jsonl').open()]
def old_prompts(solver):return [json.loads(line) for line in (roots()[1]/solver/'prompts.jsonl').open()]
def old_labels(solver):
    rr=old_rows();y=np.full(len(rr),np.nan);_,base=roots()
    for cat in config()['categories']:
        v=read(base/solver/'labels'/f'{cat}.json');ii=v['indices']
        assert all(rr[i]['official']['category']==cat for i in ii);y[ii]=v['labels']
    use=np.array(['mixed' in r['recipes'] for r in rr]);dev=np.array([r['role']=='dev' for r in rr])
    assert use.sum()==600 and dev.sum()==180 and np.isfinite(y[use|dev]).all()
    assert np.isnan(y[[r['role']=='test' for r in rr]]).all()
    return y,use,dev

def ll(y,z):return np.logaddexp(0.,z)-y*z
def macro_ll(y,z,cats):return float(np.mean([ll(y[cats==cat],z[cats==cat]).mean() for cat in config()['categories']]))
def linear(C,x,y):
    model=LogisticRegression(C=C,max_iter=3000,tol=1e-5,solver='lbfgs',random_state=config()['seed'])
    model.fit(x,y);assert model.n_iter_.max()<3000;return model
def category_indices(cats):
    lookup={cat:i for i,cat in enumerate(config()['categories'])};return np.array([lookup[cat] for cat in cats])
def length_features(rr,pp):
    body=[r['official']['question']+'\n'+'\n'.join(r['official']['options']) for r in rr]
    values=np.array([[np.log1p(len(p['tokens'])),np.log1p(len(text)),np.log1p(sum(ch.isdigit() for ch in text)),np.log1p(text.count('\n'))] for p,text in zip(pp,body)])
    return body,values
def soft_logits(experts,gate,x):
    ze=np.column_stack([model.decision_function(x) for model in experts])
    assert list(gate.classes_)==config()['categories']
    a=gate.decision_function(x);logg=a-logsumexp(a,axis=1,keepdims=True)
    z=logsumexp(logg-np.logaddexp(0.,-ze),axis=1)-logsumexp(logg-np.logaddexp(0.,ze),axis=1)
    direct=(np.exp(logg)*expit(ze)).sum(axis=1)
    assert np.allclose(expit(z),direct,rtol=1e-12,atol=1e-14)
    return z

def sanity():
    """Check probability mixing against an independent numeric calculation."""
    class Expert:
        def __init__(self,z):self.z=np.asarray(z)
        def decision_function(self,x):return self.z
    class Gate:
        def __init__(self,a):self.a=np.asarray(a);self.classes_=np.array(config()['categories'])
        def decision_function(self,x):return self.a
    ze=np.array([[-4.,.5,2.],[3.,-2.,.2],[0.,1.,-1.]])
    a=np.array([[.2,-.7,1.],[2.,0.,-1.],[-.5,.4,.1]]);x=np.zeros((3,1));experts=[Expert(z) for z in ze.T]
    numerator=np.exp(a-a.max(axis=1,keepdims=True));g=numerator/numerator.sum(axis=1,keepdims=True)
    independent=(g/(1+np.exp(-ze))).sum(axis=1)
    z=soft_logits(experts,Gate(a),x)
    checks={'mixture_matches_independent_probability':bool(np.allclose(expit(z),independent,atol=1e-14)),
            'probability_mixing_differs_from_logit_mixing':bool(not np.allclose(z,(g*ze).sum(axis=1))),
            'single_expert_limit':bool(np.allclose(soft_logits(experts,Gate(np.tile([1000.,-1000.,-1000.],(3,1))),x),ze[:,0],atol=1e-12)),
            'uniform_gate_is_probability_average':bool(np.allclose(expit(soft_logits(experts,Gate(np.zeros((3,3))),x)),expit(ze).mean(axis=1),atol=1e-14))}
    extremes=np.array([[1000.,-1000.,500.],[-1000.,1000.,-500.]])
    extreme_z=soft_logits([Expert(z) for z in extremes.T],Gate(np.zeros((2,3))),np.zeros((2,1)))
    checks['extreme_logits_finite']=bool(np.isfinite(extreme_z).all())
    assert all(checks.values()),checks
    return {'checks':checks,'passed':sum(checks.values()),'total':len(checks),'all_passed':True}

def predict(bundle,features,rr,pp,include_metadata=True):
    c=config();x=bundle['transform'].transform(features.astype(np.float32));body,length=length_features(rr,pp)
    out={'pooled_linear':bundle['pooled']['head'].decision_function(x),
         'global_constant':np.full(len(rr),bundle['global_constant']),
         'domain_soft':soft_logits(bundle['experts'],bundle['gate'],x)}
    for name,data in [('length',length),('tfidf',body)]:
        b=bundle['baselines'][name];out[name]=b['head'].decision_function(b['transform'].transform(data))
    if include_metadata:
        cats=np.array([r['official']['category'] for r in rr]);ci=category_indices(cats)
        values=np.column_stack([model.decision_function(x) for model in bundle['experts']])
        out['domain_hard']=values[np.arange(len(rr)),ci]
        out['domain_constant']=bundle['domain_constant'][ci]
        onehot=np.eye(len(c['categories']))[ci]
        xp=np.column_stack([x,bundle['domain_transform'].transform(onehot)])
        out['pooled_domain_intercepts']=bundle['metadata_head'].decision_function(xp)
    assert all(np.isfinite(z).all() for z in out.values())
    return out

def fit(solver,commit):
    c=config();root,base=roots();dest=root/solver;manifest=read(root/'manifest.json')
    assert manifest['code_sha256']==code_hashes() and manifest['source_sha256']==source_hashes()
    if (dest/'prediction_lock.json').exists():return read(dest/'fit.json')
    started=time.monotonic();rr=old_rows();pp=old_prompts(solver);y,use,dev=old_labels(solver)
    cats=np.array([r['official']['category'] for r in rr]);source=np.load(base/solver/'features.npy')
    pooled=joblib.load(base/solver/'fits/mixed__final_logistic.joblib');transform=pooled['transform'];x=transform.transform(source.astype(np.float32))
    oldz=np.load(base/solver/'logits.npz');assert np.max(np.abs(pooled['head'].decision_function(x)-oldz['mixed__final_logistic']))<1e-10
    details={'expert_trials':[],'gate_trials':[],'metadata_trials':[]};expert_candidates=[]
    for C in c['expert_C_grid']:
        heads=[];bycat={}
        for cat in c['categories']:
            tr=use&(cats==cat);dv=dev&(cats==cat);assert tr.sum()==200 and dv.sum()==60
            model=linear(C,x[tr],y[tr]);heads.append(model)
            bycat[cat]=float(ll(y[dv],model.decision_function(x[dv])).mean())
        details['expert_trials'].append({'C':C,'dev_macro_nll':float(np.mean(list(bycat.values()))),'category_nll':bycat})
        expert_candidates.append(heads)
    ei=min(range(len(expert_candidates)),key=lambda j:details['expert_trials'][j]['dev_macro_nll']);experts=expert_candidates[ei]
    gate_candidates=[]
    for C in c['gate_C_grid']:
        gate=linear(C,x[use],cats[use]);assert list(gate.classes_)==c['categories']
        lp=gate.predict_log_proba(x[dev]);ci=category_indices(cats[dev]);nll=-lp[np.arange(dev.sum()),ci]
        bycat={cat:float(nll[cats[dev]==cat].mean()) for cat in c['categories']}
        details['gate_trials'].append({'C':C,'dev_macro_cross_entropy':float(np.mean(list(bycat.values()))),
                                      'category_cross_entropy':bycat,'dev_accuracy':float((gate.predict(x[dev])==cats[dev]).mean())})
        gate_candidates.append(gate)
    gi=min(range(len(gate_candidates)),key=lambda j:details['gate_trials'][j]['dev_macro_cross_entropy']);gate=gate_candidates[gi]
    source_mask=use|dev;ci=category_indices(cats[source_mask]);hot=np.eye(len(c['categories']))[ci]
    dt=StandardScaler().fit(hot[use[source_mask]])
    xm=np.column_stack([x[source_mask],dt.transform(hot)]);ym=y[source_mask];cm=cats[source_mask];um=use[source_mask];dm=dev[source_mask]
    metadata_candidates=[]
    for C in c['expert_C_grid']:
        model=linear(C,xm[um],ym[um]);score=macro_ll(ym[dm],model.decision_function(xm[dm]),cm[dm])
        details['metadata_trials'].append({'C':C,'dev_macro_nll':score});metadata_candidates.append(model)
    mi=min(range(len(metadata_candidates)),key=lambda j:details['metadata_trials'][j]['dev_macro_nll'])
    rates=[float(y[use&(cats==cat)].mean()) for cat in c['categories']];rate=float(y[use].mean())
    assert all(0<p<1 for p in rates) and 0<rate<1
    bundle={'transform':transform,'pooled':pooled,'experts':experts,'gate':gate,'domain_transform':dt,
            'metadata_head':metadata_candidates[mi],'domain_constant':np.log(np.array(rates)/(1-np.array(rates))),
            'global_constant':float(np.log(rate/(1-rate))),
            'baselines':{name:joblib.load(base/solver/'fits'/f'mixed__{name}.joblib') for name in ['length','tfidf']}}
    newrr=io.rows();newpp=io.prompts(solver);newfeatures=np.load(dest/'features.npy')
    predictions=predict(bundle,newfeatures,newrr,newpp)
    np.savez(dest/'logits.npz',**predictions);joblib.dump(bundle,dest/'heads.joblib')
    # Cached OOD prediction requires no unknown-domain metadata and no OOD labels.
    shift=predict(bundle,source,rr,pp,include_metadata=False);np.savez(dest/'cached_logits.npz',**shift)
    subset=[rr[i] for i in np.where(source_mask)[0]];subpp=[pp[i] for i in np.where(source_mask)[0]]
    dev_predictions=predict(bundle,source[source_mask],subset,subpp)
    details.update({'selected_expert_C':c['expert_C_grid'][ei],'selected_gate_C':c['gate_C_grid'][gi],
                    'selected_metadata_C':c['expert_C_grid'][mi],'training_rate':rate,
                    'domain_training_rates':dict(zip(c['categories'],rates)),
                    'dev_nll':{name:macro_ll(ym[dm],z[dm],cm[dm]) for name,z in dev_predictions.items()},
                    'fitting_label_categories':c['categories'],'test_labels_read':False,
                    'train_questions':int(use.sum()),'dev_questions':int(dev.sum()),'expert_training_counts':{cat:int((use&(cats==cat)).sum()) for cat in c['categories']},
                    'gate_parameters':int(gate.coef_.size+gate.intercept_.size),'expert_parameters':int(sum(m.coef_.size+m.intercept_.size for m in experts)),
                    'pooled_parameters':int(pooled['head'].coef_.size+pooled['head'].intercept_.size),
                    'seconds':time.monotonic()-started})
    write(dest/'fit.json',details)
    lock={'locked_unix':time.time(),'code_sha256':code_hashes(),'source_sha256':manifest['source_sha256'],
          'fit_sha256':sha(dest/'fit.json'),'heads_sha256':sha(dest/'heads.joblib'),
          'features_sha256':sha(dest/'features.npy'),'logits_sha256':sha(dest/'logits.npz'),
          'cached_logits_sha256':sha(dest/'cached_logits.npz'),
          'new_test_outcomes_exist':any((dest/'categories'/f'{cat}.json').exists() for cat in c['categories'])}
    assert not lock['new_test_outcomes_exist'];write(dest/'prediction_lock.json',lock);commit()
    print(json.dumps({'solver':solver,'heads_locked':True,'seconds':details['seconds'],'dev_nll':details['dev_nll']}),flush=True)
    return details

def freeze(commit):
    c=config();root,_=roots()
    if (root/'global_prediction_lock.json').exists():return read(root/'global_prediction_lock.json')
    locks={s:read(root/s/'prediction_lock.json') for s in c['solvers']}
    assert all(not any((root/s/'categories'/f'{cat}.json').exists() for cat in c['categories']) for s in c['solvers'])
    for s,lock in locks.items():assert sha(root/s/'logits.npz')==lock['logits_sha256']
    value={'locked_unix':time.time(),'code_sha256':code_hashes(),'per_solver_locks':{s:sha(root/s/'prediction_lock.json') for s in c['solvers']},'any_new_test_outcomes_exist':False}
    assert all(v['locked_unix']<value['locked_unix'] for v in locks.values())
    write(root/'global_prediction_lock.json',value);commit();return value

def pipeline_solver(solver,commit,phase='generate'):
    import torch
    from huggingface_hub import snapshot_download
    initialize_io();c=config();root,_=roots();dest=root/solver;manifest=read(root/'manifest.json')
    assert manifest['code_sha256']==code_hashes() and manifest['source_sha256']==source_hashes()
    assert phase in ['predict','generate']
    if phase=='generate' and (dest/'complete.json').exists():return read(dest/'complete.json')
    features=io.extract(solver,commit);fits=fit(solver,commit);lock=read(dest/'prediction_lock.json')
    assert lock['logits_sha256']==sha(dest/'logits.npz')
    if phase=='predict':return {'solver':solver,'features':features,'fit':fits,'predictions_locked_unix':lock['locked_unix']}
    barrier=read(root/'global_prediction_lock.json');assert barrier['code_sha256']==code_hashes()
    assert all(sha(root/s/'prediction_lock.json')==h for s,h in barrier['per_solver_locks'].items())
    module=io.official();spec=c['solvers'][solver]
    weights=snapshot_download(spec['model'],revision=spec['revision'],allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken','merges.txt'])
    module.args.model=weights;author_llm=module.LLM
    def resource_llm(**kwargs):return author_llm(**kwargs,max_num_seqs=64,max_num_batched_tokens=8192)
    module.LLM=resource_llm;random.seed(str(c['seed'])+'/'+solver)
    model,tok=module.load_model()
    assert model[1].temperature==0 and model[1].max_tokens==2048 and model[1].stop==['Question:']
    generation_started=time.time()
    generations={cat:io.run_category(solver,cat,module,model,tok,commit) for cat in c['categories']}
    result={'solver':solver,'features':features,'fit':fits,'generation':generations,
            'gpu':torch.cuda.get_device_name(0),'generation_started_unix':generation_started,'completed_unix':time.time()}
    write(dest/'complete.json',result);commit();return result

def metric(y,z,cats,categories):
    p=expit(z);bycat={cat:io.metric(y[cats==cat],z[cats==cat]) for cat in categories}
    result=io.metric(y,z);result['categories']=bycat
    result['score_mae_pp']=float(np.mean([abs(v['bias_pp']) for v in bycat.values()]))
    result['macro_category_auroc']=float(np.mean([v['auroc'] for v in bycat.values() if v['auroc'] is not None]))
    return result
def ci(values):return [float(v) for v in np.quantile(values,[.025,.975])]
def bootstrap(y,z,cats,draws,categories):
    loss=ll(y,z)[draws].mean(axis=1);bias=100*(expit(z)-y);errors=[];offset=0
    for cat in categories:
        n=int((cats==cat).sum());indices=draws[:,offset:offset+n];offset+=n
        errors.append(np.abs(bias[indices].mean(axis=1)))
    return loss,np.mean(errors,axis=0)
def new_labels(solver):
    root,_=roots();rr=io.rows();y=np.full(len(rr),np.nan)
    for cat in config()['categories']:
        value=read(root/solver/'labels'/f'{cat}.json');ii=value['indices']
        assert all(rr[i]['official']['category']==cat for i in ii);y[ii]=value['labels']
    assert np.isfinite(y).all() and np.isin(y,[0,1]).all();return y
def pairs():
    return {'soft_vs_pooled':('domain_soft','pooled_linear'),
            'hard_vs_pooled':('domain_hard','pooled_linear'),
            'hard_vs_intercepts':('domain_hard','pooled_domain_intercepts'),
            'soft_vs_domain_constant':('domain_soft','domain_constant'),
            'soft_vs_hard':('domain_soft','domain_hard')}
def evaluate(commit):
    initialize_io();c=config();root,base=roots();manifest=read(root/'manifest.json')
    assert manifest['code_sha256']==code_hashes() and manifest['source_sha256']==source_hashes()
    if (root/'evaluation.json').exists():return read(root/'evaluation.json')
    started=time.time();rr=io.rows();cats=np.array([r['official']['category'] for r in rr]);rng=np.random.default_rng(c['bootstrap_seed'])
    draws=np.concatenate([rng.choice(np.where(cats==cat)[0],size=(c['bootstrap_draws'],int((cats==cat).sum())),replace=True) for cat in c['categories']],axis=1)
    for s in c['solvers']:assert read(root/s/'prediction_lock.json')['locked_unix']<started
    result={'scope':c['scope'],'evaluation_started_unix':started,'new_test_questions_per_solver':len(rr),
            'bootstrap':{'draws':c['bootstrap_draws'],'seed':c['bootstrap_seed'],'unit':'Whole questions, stratified within domain; common draws across solvers/methods; conditional on fitted heads.'},
            'solvers':{},'macro':{},'cached_shift':{},'test_label_sha256':{},'source_baseline_replay_checks':{}}
    point_values={key:[] for key in pairs()};boot_values={key:[] for key in pairs()}
    for solver in c['solvers']:
        dest=root/solver;lock=read(dest/'prediction_lock.json');assert lock['logits_sha256']==sha(dest/'logits.npz')
        y=new_labels(solver);zz=dict(np.load(dest/'logits.npz'));assert set(zz)==set(c['methods'])
        mm={name:metric(y,z,cats,c['categories']) for name,z in zz.items()}
        bb={name:bootstrap(y,z,cats,draws,c['categories']) for name,z in zz.items()};comparisons={}
        for key,(left,right) in pairs().items():
            dn=mm[left]['nll']-mm[right]['nll'];dm=mm[left]['score_mae_pp']-mm[right]['score_mae_pp']
            bn=bb[left][0]-bb[right][0];bm=bb[left][1]-bb[right][1]
            comparisons[key]={'nll_change':dn,'nll_change_ci95':ci(bn),'score_mae_change_pp':dm,'score_mae_change_ci95_pp':ci(bm)}
            point_values[key].append((dn,dm));boot_values[key].append((bn,bm))
        bundle=joblib.load(dest/'heads.joblib');x=bundle['transform'].transform(np.load(dest/'features.npy').astype(np.float32))
        gate=bundle['gate'];guess=gate.predict(x);weights=gate.predict_proba(x)
        routing={'accuracy':float((guess==cats).mean()),'classes':list(gate.classes_),'by_domain':{}}
        for cat in c['categories']:
            use=cats==cat
            routing['by_domain'][cat]={'questions':int(use.sum()),'accuracy':float((guess[use]==cat).mean()),
                                      'mean_gate_weights':weights[use].mean(axis=0).tolist(),
                                      'predicted_counts':dict(Counter(guess[use]))}
        result['solvers'][solver]={'methods':mm,'comparisons':comparisons,'routing':routing}
        for cat in c['categories']:result['test_label_sha256'][solver+'/'+cat]=sha(dest/'labels'/f'{cat}.json')
        # Known cached shift: no domain metadata is supplied to these readouts.
        oldrr=old_rows();test=np.array([r['role']=='test' for r in oldrr]);oldcats=np.array([r['official']['category'] for r in oldrr])[test]
        oldy=np.full(len(oldrr),np.nan)
        for cat in c['cached_shift_test']:
            v=read(base/solver/'labels'/f'{cat}.json');oldy[v['indices']]=v['labels']
        oldy=oldy[test];assert np.isfinite(oldy).all();oldzz=dict(np.load(dest/'cached_logits.npz'))
        shift={name:metric(oldy,z[test],oldcats,list(c['cached_shift_test'])) for name,z in oldzz.items()}
        result['cached_shift'][solver]={'scope':'Previously studied biology/physics outcomes, kept separate from fresh within-domain test.',
                                       'methods':shift,'soft_minus_pooled_nll':shift['domain_soft']['nll']-shift['pooled_linear']['nll'],
                                       'soft_minus_pooled_score_mae_pp':shift['domain_soft']['score_mae_pp']-shift['pooled_linear']['score_mae_pp']}
        oldz=np.load(base/solver/'logits.npz')
        for name,parent in [('pooled_linear','final_logistic'),('global_constant','training_constant'),('length','length'),('tfidf','tfidf')]:
            result['source_baseline_replay_checks'][solver+'/'+name]=bool(np.max(np.abs(oldzz[name]-oldz['mixed__'+parent]))<1e-10)
    for key in pairs():
        values=np.mean(point_values[key],axis=0)
        result['macro'][key]={'nll_change':float(values[0]),'nll_change_ci95':ci(np.mean([x[0] for x in boot_values[key]],axis=0)),
                             'score_mae_change_pp':float(values[1]),'score_mae_change_ci95_pp':ci(np.mean([x[1] for x in boot_values[key]],axis=0))}
    assert all(result['source_baseline_replay_checks'].values())
    write(root/'evaluation.json',result);commit();return result

def verify(commit):
    initialize_io();c=config();root,base=roots();manifest=read(root/'manifest.json');ev=read(root/'evaluation.json');rr=io.rows();checks={}
    checks['code_unchanged']=manifest['code_sha256']==code_hashes()
    checks['source_unchanged']=manifest['source_sha256']==source_hashes()
    checks['official_io_exact_upstream_copy']=sha(CODE/'official_io.py')==sha(base/'code/research.py')
    checks['official_files_exact']=all(sha(CODE/'official'/name)==info['sha256'] for name,info in read(CODE/'official_sources.json')['files'].items())
    checks['test_questions_fixed']=sha(root/'records.jsonl')==manifest['records_sha256'] and len(rr)==600
    checks['unique_test_stems']=len({io.canon(r['official']['question']) for r in rr})==600
    checks['source_baselines_reproduced']=all(ev['source_baseline_replay_checks'].values())
    barrier=read(root/'global_prediction_lock.json')
    checks['all_models_frozen_before_any_new_outcomes']=not barrier['any_new_test_outcomes_exist'] and all(read(root/s/'prediction_lock.json')['locked_unix']<barrier['locked_unix']<read(root/s/'complete.json')['generation_started_unix'] for s in c['solvers'])
    checks['synthetic_probability_checks']=manifest['sanity']['all_passed']
    checks['all_solvers_and_methods_reported']=set(ev['solvers'])==set(c['solvers']) and all(set(v['methods'])==set(c['methods']) for v in ev['solvers'].values())
    reserved=set()
    for path,digest in manifest['reservation_sources'].items():
        p=Path(path);assert sha(p)==digest
        for line in p.open():
            r=json.loads(line);stem=r.get('official',{}).get('question',r.get('stem',r.get('problem','')))
            if stem:reserved.add(io.canon(stem))
    checks['no_tracked_historical_stem_overlap']=not any(io.canon(r['official']['question']) in reserved for r in rr)
    for solver in c['solvers']:
        dest=root/solver;lock=read(dest/'prediction_lock.json');fit=read(dest/'fit.json');bundle=joblib.load(dest/'heads.joblib')
        for key,name in [('fit_sha256','fit.json'),('heads_sha256','heads.joblib'),('features_sha256','features.npy'),('logits_sha256','logits.npz'),('cached_logits_sha256','cached_logits.npz')]:
            checks[solver+'/'+name+'/unchanged']=sha(dest/name)==lock[key]
        checks[solver+'/new_outcomes_after_lock']=not lock['new_test_outcomes_exist']
        checks[solver+'/fitting_source_only']=not fit['test_labels_read'] and fit['expert_training_counts']==c['reuse_training']
        checks[solver+'/all_three_experts_distinct']=any(not np.array_equal(bundle['experts'][0].coef_,m.coef_) for m in bundle['experts'][1:])
        newz=predict(bundle,np.load(dest/'features.npy'),rr,io.prompts(solver));saved=dict(np.load(dest/'logits.npz'))
        for name in c['methods']:checks[solver+'/'+name+'/checkpoint_reproduced']=bool(np.max(np.abs(newz[name]-saved[name]))<1e-10)
        for cat in c['categories']:
            generation=read(dest/'categories'/f'{cat}.json');label=read(dest/'labels'/f'{cat}.json');answers=read(dest/'answers'/f'{cat}.json');state=read(dest/'rng'/f'{cat}.json')
            reproduced,after=io.replay_author_labels(answers,state['before'])
            checks[solver+'/'+cat+'/official_returned_labels_reproduced']=reproduced==label['labels'] and after==state['after'] and sum(reproduced)==generation['correct']
            checks[solver+'/'+cat+'/labels_unchanged']=sha(dest/'labels'/f'{cat}.json')==ev['test_label_sha256'][solver+'/'+cat]
            checks[solver+'/'+cat+'/answers_unchanged']=sha(dest/'answers'/f'{cat}.json')==generation['answers_sha256']
            checks[solver+'/'+cat+'/all_questions_retained']=generation['questions']==c['new_test_per_category'] and len(label['indices'])==c['new_test_per_category']
            checks[solver+'/'+cat+'/forecast_before_outcome']=lock['locked_unix']<generation['completed_unix']<ev['evaluation_started_unix']
    checks={k:bool(v) for k,v in checks.items()};result={'checks':checks,'passed':sum(checks.values()),'total':len(checks),'all_passed':all(checks.values())}
    assert result['all_passed'],{k:v for k,v in checks.items() if not v}
    write(root/'verification.json',result);commit();return result
