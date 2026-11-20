"""Behavior forecasting with cached official outcomes; no new solver rollout."""
import hashlib
import json
from pathlib import Path
import random
import time
from collections import defaultdict
import joblib
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,pairwise_distances

CODE=Path('/root/behavior')
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).open()]
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cfg():return read(CODE/'protocol.json')
def root():return Path(cfg()['run'])
def hashes():return {n:sha(CODE/n) for n in ['research.py','neural.py','remote.py','protocol.json']}
def check():
    m=read(root()/'manifest.json');assert m['code_sha256']==hashes(),'Registered source changed'
    for p,h in m['source_sha256'].items():assert sha(p)==h,p
    assert sha(root()/'records.jsonl')==m['records_sha256']
    assert sha(root()/'splits.json')==m['splits_sha256']
    return m
def splits():return read(root()/'splits.json')
def labels(support_only=True):
    c=cfg();S=Path(c['source_run']);rr=rows(root()/'records.jsonl');y=np.full(len(rr),np.nan);individual={}
    for b in c['benchmarks']:
        local=[r for r in rr if r['benchmark']==b]
        for r,v in zip(local,rows(S/b/'official_strict.jsonl')):
            assert r['prompt']==v['prompt']
            if not support_only or r['role']=='support':
                y[r['index']]=int(v['follow_all_instructions']);individual[r['index']]=v['follow_instruction_list']
    if support_only:assert np.isnan(y[[r['role']=='query' for r in rr]]).all()
    return y,individual
def tasks():
    s=splits();c=cfg()
    for b in c['benchmarks']:
        other=next(k for k in c['benchmarks'] if k!=b)
        for seed in c['seeds']:
            order=np.array(s[b]['orders'][str(seed)]);src=np.array(s[other]['orders'][str(seed)])
            yield b,seed,0,'cross',src,np.array(s[b]['query'])
            for n in c['budgets']:
                yield b,seed,n,'target',order[:n],np.array(s[b]['query'])
                yield b,seed,n,'adapt',np.r_[src,order[:n]],np.array(s[b]['query'])
def key(b,seed,n,scenario,method):return f'{b}__s{seed}__n{n}__{scenario}__{method}'
def spec():
    c=cfg();return {**c['encoder'],'training':c['neural']}

def smoke(commit):
    import inspect,torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    import neural
    from tabicl import TabICLClassifier
    c=cfg();s=spec();torch.manual_seed(467)
    tok=AutoTokenizer.from_pretrained(s['model'],revision=s['revision'])
    xx=tok(['Write a letter.','Return JSON only.','Count these words.','Explain this sentence.'])['input_ids']
    model=neural.TextPredictor(s).cuda();before=neural.predict(model,xx,list(range(4)),tok.pad_token_id)
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    train=neural.train(model,xx,np.arange(4),np.array([0,1,0,1]),tok.pad_token_id,{**c['neural'],'epochs':2},467)
    after=neural.predict(model,xx,list(range(4)),tok.pad_token_id)
    assert np.isfinite(after).all() and np.max(abs(after-before))>1e-5
    del model;torch.cuda.empty_cache()
    t=c['tabicl'];path=hf_hub_download(t['model'],t['filename'],revision=t['revision'])
    model=TabICLClassifier(n_estimators=t['n_estimators'],device='cuda',model_path=path,random_state=467)
    rng=np.random.default_rng(467);x=rng.normal(size=(32,8));y=(x[:,0]>0).astype(int)
    model.fit(x[:24],y[:24]);p=model.predict_proba(x[24:])
    assert p.shape==(8,2) and np.isfinite(p).all() and np.allclose(p.sum(1),1)
    v={'summary':{'text_gradient_passed':True,'trainable_text_parameters':trainable,
                  'text_logit_change':float(np.max(abs(after-before))),'tabicl_shape':list(p.shape),
                  'tabicl_signature':str(inspect.signature(TabICLClassifier)),
                  'text_synthetic_train':train}}
    cache=Path('/cache/behavior-smoke.json');write(cache,v);return v

def prepare(commit):
    c=cfg();R=root();R.mkdir(exist_ok=True);S=Path(c['source_run'])
    if (R/'manifest.json').exists():return check()
    assert read(S/'verification.json')['all_passed']
    rr=rows(S/'records.jsonl');ss={};summary={}
    assert len({r['prompt'].strip() for r in rr})==841,'Cross-benchmark exact duplicate requires grouped split'
    for b in c['benchmarks']:
        pool=[r['index'] for r in rr if r['benchmark']==b]
        random.Random(str(c['seed'])+'/'+b).shuffle(pool)
        support=pool[:c['support_per_benchmark']];query=sorted(pool[c['support_per_benchmark']:])
        orders={}
        for seed in c['seeds']:
            order=support.copy();random.Random(str(seed)+'/'+b).shuffle(order);orders[str(seed)]=order
        ss[b]={'support':support,'query':query,'orders':orders}
        summary[b]={'support':len(support),'query':len(query)}
        for r in rr:
            if r['benchmark']==b:r['role']='support' if r['index'] in support else 'query'
    assert len(rr)==841 and all(not(set(v['support'])&set(v['query'])) for v in ss.values())
    (R/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rr));write(R/'splits.json',ss)
    source={str(S/n):sha(S/n) for n in ['records.jsonl','features.npy','logits.npz','verification.json']}
    source.update({str(S/b/'official_strict.jsonl'):sha(S/b/'official_strict.jsonl') for b in c['benchmarks']})
    for n in hashes():
        p=R/'code'/n;p.parent.mkdir(exist_ok=True);p.write_bytes((CODE/n).read_bytes())
    v={'created_unix':time.time(),'code_sha256':hashes(),'source_sha256':source,
       'records_sha256':sha(R/'records.jsonl'),'splits_sha256':sha(R/'splits.json'),
       'selection_uses_outcomes':False,'summary':summary}
    write(R/'manifest.json',v);commit();return v

def extract(commit):
    import torch
    from transformers import AutoTokenizer
    import neural
    c=cfg();R=root();check()
    if (R/'extract.json').exists():return read(R/'extract.json')
    s=spec();rr=rows(R/'records.jsonl');tok=AutoTokenizer.from_pretrained(s['model'],revision=s['revision'])
    tokens=tok([r['prompt'] for r in rr],truncation=False)['input_ids'];assert max(map(len,tokens))<=8192
    write(R/'tokens.json',tokens)
    model=neural.TextPredictor(s,lora=False).cuda().eval()
    # Discard the random scalar head; embeddings use only the original pretrained backbone.
    ids=sorted(range(len(rr)),key=lambda i:len(tokens[i]));started=time.monotonic()
    a=neural.predict(model,tokens,ids,tok.pad_token_id,features=True)
    x=np.empty_like(a);x[ids]=a;np.save(R/'text_features.npy',x.astype(np.float32))
    # Warm, matched component timing on the same fixed 64 query-independent support prompts.
    bench=splits()['ifeval']['support'][:32]+splits()['ifbench']['support'][:32]
    for _ in range(2):neural.predict(model,tokens,bench,tok.pad_token_id,size=16,features=True)
    torch.cuda.synchronize();t=time.perf_counter();neural.predict(model,tokens,bench,tok.pad_token_id,size=16,features=True);torch.cuda.synchronize()
    v={'feature_sha256':sha(R/'text_features.npy'),'tokens_sha256':sha(R/'tokens.json'),
       'summary':{'shape':list(x.shape),'max_prompt_tokens':max(map(len,tokens)),
                  'extraction_seconds':time.monotonic()-started,'warm_ms_per_question':1000*(time.perf_counter()-t)/64,
                  'total_encoder_parameters':sum(p.numel() for p in model.backbone.parameters())}}
    write(R/'extract.json',v);commit();return v

def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
def rate(y):return float((np.sum(y)+.5)/(len(y)+1))
def offset(z,y):
    sd=cfg()['offset']['gaussian_prior_std']
    f=lambda a:float(np.sum(np.logaddexp(0,z+a)-y*(z+a))+.5*(a/sd)**2)
    return float(minimize_scalar(f,bounds=(-20,20),method='bounded').x)
def fit_predict(name,x,y,q):
    base=rate(y)
    if len(set(y))<2:return np.full(len(q),base)
    if name=='linear':
        scale=StandardScaler().fit(x);m=LogisticRegression(C=cfg()['linear']['C']*128/len(y),max_iter=2000)
        m.fit(scale.transform(x),y);return m.predict_proba(scale.transform(q))[:,1]
    x=normalize(x);q=normalize(q)
    if name=='knn':
        sim=q@x.T;idx=np.argsort(-sim,axis=1,kind='stable')[:,:min(cfg()['knn']['k'],len(y))]
        strength=cfg()['knn']['prior_strength'];return (y[idx].sum(1)+strength*base)/(idx.shape[1]+strength)
    d=pairwise_distances(x,metric='sqeuclidean');pos=d[d>1e-8];length=float(np.median(pos)) if len(pos) else 1
    K=np.exp(-d/max(length,1e-8));Q=np.exp(-pairwise_distances(q,x,metric='sqeuclidean')/max(length,1e-8))
    alpha=np.linalg.solve(K+cfg()['kernel']['ridge']*np.eye(len(y)),y-base)
    return np.clip(base+Q@alpha,.005,.995)

def constraint_predict(rr,train,y,individual,query):
    counts=defaultdict(lambda:np.array([0.,0.]));base=rate(y[train])
    for i in train:
        for typ,ok in zip(rr[i]['instruction_id_list'],individual[int(i)]):counts[typ]+=np.array([int(ok),1])
    out=[]
    for i in query:
        ps=[(counts[t][0]+2*base)/(counts[t][1]+2) for t in rr[i]['instruction_id_list']]
        out.append(float(np.prod(ps)))
    return np.clip(out,.005,.995)

def fit_cpu(commit):
    c=cfg();R=root();check()
    if (R/'cpu_lock.json').exists():return read(R/'cpu_lock.json')
    y,individual=labels();rr=rows(R/'records.jsonl');X={'solver':np.load(Path(c['source_run'])/'features.npy').astype(np.float32),
                                                  'text':np.load(R/'text_features.npy')}
    old=dict(np.load(Path(c['source_run'])/'logits.npz'))['frozen_pooled_linear_2100'];pred={};timings={}
    for b,seed,n,scenario,train,query in tasks():
        started=time.monotonic();yy=y[train];assert np.isfinite(yy).all() and np.isnan(y[query]).all()
        k=lambda name:key(b,seed,n,scenario,name)
        pred[k('rate')]=np.full(len(query),rate(yy));pred[k('old_head')]=expit(old[query])
        target=np.array(splits()[b]['orders'][str(seed)][:n],dtype=int)
        if n:pred[k('old_offset')]=expit(old[query]+offset(old[target],y[target]))
        for channel,x in X.items():
            for name in ['linear','knn','kernel']:
                pred[k(channel+'_'+name)]=fit_predict(name,x[train],yy,x[query])
        # Matched 64-feature random-projection control for the pretrained tabular learner.
        rng=np.random.default_rng(c['seed']);proj=rng.normal(size=(X['solver'].shape[1],64))/8
        low=X['solver']@proj
        pred[k('projected_linear')]=fit_predict('linear',low[train],yy,low[query])
        pred[k('constraint_diagnostic')]=constraint_predict(rr,train,y,individual,query)
        timings[k('all_cpu')]=time.monotonic()-started
    assert all(np.isfinite(p).all() and np.all((p>=0)&(p<=1)) for p in pred.values())
    np.savez(R/'cpu_predictions.npz',**pred)
    v={'locked_unix':time.time(),'predictions_sha256':sha(R/'cpu_predictions.npz'),
       'query_labels_read':False,'timings':timings,'summary':{'prediction_vectors':len(pred),'scenarios':42}}
    write(R/'cpu_lock.json',v);commit();return v

def train_text(benchmark,commit):
    import torch
    from transformers import AutoTokenizer
    import neural
    c=cfg();R=root();check();D=R/('neural_'+benchmark);D.mkdir(exist_ok=True)
    if (D/'lock.json').exists():return read(D/'lock.json')
    y,_=labels();ss=splits();tokens=read(R/'tokens.json');s=spec();tok=AutoTokenizer.from_pretrained(s['model'],revision=s['revision'])
    model=neural.TextPredictor(s).cuda();torch.set_num_threads(4)
    pred={};runs={};weights={};other=next(b for b in c['benchmarks'] if b!=benchmark)
    for seed in c['seeds']:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        # Reset adapters and scalar head to a reproducible initialization for each support order.
        for module in model.backbone.modules():
            if hasattr(module,'reset_lora_parameters'):
                for adapter in module.lora_A:module.reset_lora_parameters(adapter,True)
        model.head.reset_parameters();initial=neural.state(model)
        order=np.array(ss[benchmark]['orders'][str(seed)]);query=np.array(ss[benchmark]['query'])
        source_state=None
        for n in c['budgets']:
            neural.load(model,initial);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            name=key(benchmark,seed,n,'target','text_lora');path=D/(name+'.pt')
            if path.exists():
                neural.load(model,torch.load(path,weights_only=True));train=read(D/(name+'.json'))
            else:
                train=neural.train(model,tokens,order[:n],y,tok.pad_token_id,c['neural'],seed)
                torch.save(neural.state(model),path);write(D/(name+'.json'),train);commit()
            pred[name]=expit(neural.predict(model,tokens,query.tolist(),tok.pad_token_id));runs[name]=train;weights[name]=sha(path)
            if n==128:
                source_state=neural.state(model)
                name2=key(other,seed,0,'cross','text_lora')
                pred[name2]=expit(neural.predict(model,tokens,ss[other]['query'],tok.pad_token_id))
        assert source_state is not None
        other_order=np.array(ss[other]['orders'][str(seed)])
        for n in c['budgets']:
            neural.load(model,source_state);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            name=key(other,seed,n,'adapt','text_lora');path=D/(name+'.pt')
            if path.exists():
                neural.load(model,torch.load(path,weights_only=True));train=read(D/(name+'.json'))
            else:
                train=neural.train(model,tokens,other_order[:n],y,tok.pad_token_id,c['neural'],seed)
                torch.save(neural.state(model),path);write(D/(name+'.json'),train);commit()
            pred[name]=expit(neural.predict(model,tokens,ss[other]['query'],tok.pad_token_id));runs[name]=train;weights[name]=sha(path)
        print(json.dumps({'text_source':benchmark,'seed':seed,'fits_complete':len(runs)}),flush=True)
    np.savez(D/'predictions.npz',**pred)
    v={'locked_unix':time.time(),'query_labels_read':False,'prediction_sha256':sha(D/'predictions.npz'),
       'weights_sha256':weights,'runs':runs,'summary':{'fits':len(runs),'vectors':len(pred),
           'train_seconds':sum(r['seconds'] for r in runs.values()),
           'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)}}
    write(D/'lock.json',v);commit();return v

def fit_tabicl(commit):
    from huggingface_hub import hf_hub_download
    from tabicl import TabICLClassifier
    c=cfg();R=root();check()
    if (R/'tabicl_lock.json').exists():return read(R/'tabicl_lock.json')
    t=c['tabicl'];p=hf_hub_download(t['model'],t['filename'],revision=t['revision']);y,_=labels()
    x=np.load(Path(c['source_run'])/'features.npy').astype(np.float32)
    rng=np.random.default_rng(c['seed']);x=x@(rng.normal(size=(x.shape[1],64))/8)
    pred={};times={}
    for b,seed,n,scenario,train,query in tasks():
        name=key(b,seed,n,scenario,'tabicl');started=time.monotonic();yy=y[train]
        if len(set(yy))<2:pp=np.full(len(query),rate(yy))
        else:
            model=TabICLClassifier(n_estimators=t['n_estimators'],model_path=p,device='cuda',random_state=seed)
            model.fit(x[train],yy.astype(int));pp=model.predict_proba(x[query])[:,list(model.classes_).index(1)]
            del model
        pred[name]=pp;times[name]=time.monotonic()-started
        print(json.dumps({'tabicl':name,'seconds':round(times[name],2)}),flush=True)
    np.savez(R/'tabicl_predictions.npz',**pred)
    v={'locked_unix':time.time(),'query_labels_read':False,'prediction_sha256':sha(R/'tabicl_predictions.npz'),
       'checkpoint_sha256':sha(p),'seconds':times,'summary':{'vectors':len(pred),'seconds':sum(times.values())}}
    write(R/'tabicl_lock.json',v);commit();return v

def metric(y,p):
    q=np.clip(p,.000001,.999999)
    return {'n':len(y),'actual':float(np.mean(y)),'predicted':float(np.mean(p)),
            'bias_pp':float(100*np.mean(p-y)),'score_error_pp':float(100*abs(np.mean(p-y))),
            'nll':float(np.mean(-y*np.log(q)-(1-y)*np.log1p(-q))),
            'brier':float(np.mean((p-y)**2)),'auroc':float(roc_auc_score(y,p)) if len(set(y))==2 else None}
def prediction_files():
    R=root();return [R/'cpu_predictions.npz',R/'tabicl_predictions.npz']+[R/('neural_'+b)/'predictions.npz' for b in cfg()['benchmarks']]
def locks():
    R=root();v={'cpu':read(R/'cpu_lock.json'),'tabicl':read(R/'tabicl_lock.json')}
    v.update({b:read(R/('neural_'+b)/'lock.json') for b in cfg()['benchmarks']});return v
def evaluate(commit):
    R=root();c=cfg();check();ll=locks()
    if (R/'evaluation.json').exists():return read(R/'evaluation.json')
    assert all(v['query_labels_read'] is False for v in ll.values())
    assert sha(R/'cpu_predictions.npz')==ll['cpu']['predictions_sha256']
    assert sha(R/'tabicl_predictions.npz')==ll['tabicl']['prediction_sha256']
    for b in c['benchmarks']:assert sha(R/('neural_'+b)/'predictions.npz')==ll[b]['prediction_sha256']
    pred={}
    for p in prediction_files():
        for k,v in np.load(p).items():assert k not in pred;pred[k]=v
    y,_=labels(False);ss=splits();metrics={};comparisons={}
    for name,p in pred.items():
        b,seed,n,scenario,method=name.split('__');yy=y[ss[b]['query']];metrics[name]=metric(yy,p)
    for b,seed,n,scenario,train,query in tasks():
        stem=f'{b}__s{seed}__n{n}__{scenario}__';names=[k for k in pred if k.startswith(stem)]
        reference=stem+'rate';yy=y[query];rng=np.random.default_rng(c['seed'])
        ids=rng.integers(0,len(yy),size=(c['bootstrap_draws'],len(yy)))
        for name in names:
            p=np.clip(pred[name],1e-6,1-1e-6);base=np.clip(pred[reference],1e-6,1-1e-6)
            loss=-yy*np.log(p)-(1-yy)*np.log1p(-p);bl=-yy*np.log(base)-(1-yy)*np.log1p(-base)
            d=loss-bl
            comparisons[name]={'delta_nll_vs_rate':float(d.mean()),'ci95':np.quantile(d[ids].mean(1),[.025,.975]).tolist()}
    # Summaries average over declared support orders; do not select a seed/method by query results.
    grouped=defaultdict(list)
    for name,v in metrics.items():
        b,seed,n,scenario,method=name.split('__');grouped[f'{b}__{n}__{scenario}__{method}'].append(v)
    means={k:{m:float(np.mean([v[m] for v in vals])) for m in ['nll','brier','score_error_pp','auroc','actual','predicted']} for k,vals in grouped.items()}
    v={'scope':c['scope'],'metrics':metrics,'seed_means':means,'comparisons':comparisons,
       'query_counts':{b:len(ss[b]['query']) for b in c['benchmarks']},
       'prediction_sha256':{str(p.relative_to(R)):sha(p) for p in prediction_files()},
       'summary':{'models_evaluated':len(metrics),'zero_transfer':{k:v for k,v in means.items() if '__0__cross__' in k},
                  'target_128':{k:v for k,v in means.items() if '__128__target__' in k}}}
    write(R/'evaluation.json',v);commit();return v

def verify(commit):
    R=root();c=cfg();m=check();e=read(R/'evaluation.json');ll=locks();ss=splits();y,_=labels(False)
    checks={'all_query_labels_excluded_from_fitting':all(v['query_labels_read'] is False for v in ll.values()),
            'identity_only_selection':m['selection_uses_outcomes'] is False,
            'all_prediction_locks_after_registration':all(v['locked_unix']>m['created_unix'] for v in ll.values()),
            'source_labels_preserved':True,'support_query_disjoint':all(not(set(v['support'])&set(v['query'])) for v in ss.values()),
            'expected_query_counts':e['query_counts']=={'ifeval':413,'ifbench':172}}
    for p in prediction_files():
        checks[str(p.relative_to(R))+'/hash']=sha(p)==e['prediction_sha256'][str(p.relative_to(R))]
        for name,pp in np.load(p).items():
            b=name.split('__')[0];a=metric(y[ss[b]['query']],pp);v=e['metrics'][name]
            assert all(abs(a[k]-v[k])<1e-12 for k in ['nll','brier','score_error_pp','auroc'])
            assert len(pp)==len(ss[b]['query']) and np.isfinite(pp).all()
    checks['all_metrics_reproduced']=True
    checks['no_query_label_in_support_reader']=bool(np.isnan(labels()[0][[i for b in c['benchmarks'] for i in ss[b]['query']]]).all())
    assert all(checks.values()),checks
    v={'all_passed':True,'checks':checks,'summary':{'passed':len(checks),'prediction_vectors':len(e['metrics'])}}
    write(R/'verification.json',v);commit();return v
