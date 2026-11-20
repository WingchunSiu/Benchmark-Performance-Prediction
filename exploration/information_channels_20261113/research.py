"""Remote experiment; only aggregate outputs leave Modal."""
import copy
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time
import joblib
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import official_io as io

CODE = Path('/root/channels')
def read(p): return json.loads(Path(p).read_text())
def rows(p): return [json.loads(s) for s in Path(p).open()]
def write(p, v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def cfg(): return read(CODE/'protocol.json')
def root(): return Path(cfg()['run'])
def code_hashes():
    names=['research.py','readers.py','remote.py','protocol.json','DESIGN.md','history_hashes.json',
           'official_io.py','official_sources.json','official/evaluate_from_local.py',
           'official/cot_prompt_lib/initial_prompt.txt','official/LICENSE']
    return {n:sha(CODE/n) for n in names}
def check():
    m=read(root()/'manifest.json')
    assert m['code_sha256']==code_hashes(), 'Registered source changed'
    for p,h in m['source_sha256'].items(): assert sha(p)==h, p
    assert sha(root()/'records.jsonl')==m['records_sha256']
    assert sha(root()/'prompts.jsonl')==m['prompts_sha256']
    return m
def masks(rr):
    role=np.array([r['role'] for r in rr]);cats=np.array([r['official']['category'] for r in rr])
    transform=np.array([r['role']=='train' and r['source']=='official' for r in rr])
    return role,cats,transform
def old_labels(rr,wanted):
    c=cfg();locations={'official':Path(c['official_run']), 'domain_test':Path(c['domain_run']),
                     'fresh':Path(c['source_run'])/'fresh'}
    needed={(r['source'],r['official']['category']) for r in rr if r['role'] in wanted and r['source']!='confirmation'}
    tables={}
    for source,cat in needed:
        v=read(locations[source]/'qwen17/labels'/f'{cat}.json')
        tables[(source,cat)]=dict(zip(v['indices'],v['labels']))
    return np.array([tables[(r['source'],r['official']['category'])][r['source_index']]
                     if r['role'] in wanted and r['source']!='confirmation' else np.nan for r in rr])
def ll(y,z): return np.logaddexp(0.,z)-y*z
def macro(y,z,cats): return float(np.mean([ll(y[cats==k],z[cats==k]).mean() for k in sorted(set(cats))]))

def reservations():
    hashes=set(read(CODE/'history_hashes.json')['stem_sha256']);sources={}
    files=[]
    for p in Path('/runs').glob('cs467-*/**/*.jsonl'):
        if root() in p.parents:continue
        if p.name in ['records.jsonl','reserve.jsonl','questions.jsonl','train.jsonl','dev.jsonl','test.jsonl','manifest.jsonl']:files.append(p)
    files+=list(Path('/scaled').rglob('records.jsonl'))
    for p in sorted(files):
        sources[str(p)]=sha(p)
        for r in rows(p):
            if not isinstance(r,dict):continue
            for obj in [r,r.get('official',{}),r.get('record',{}),r.get('task',{})]:
                if not isinstance(obj,dict):continue
                for key in ['question','stem','problem','raw_question']:
                    s=obj.get(key)
                    if isinstance(s,str) and s:hashes.add(hashlib.sha256(io.canon(s).encode()).hexdigest())
    return hashes,sources

def prepare(commit):
    import pandas as pd
    from transformers import AutoTokenizer
    from readers import sanity
    R=root();R.mkdir(exist_ok=True);c=cfg()
    if (R/'manifest.json').exists():return check()
    io.CODE=CODE;io.ROOT=R/'confirmation';module=io.official()
    S=Path(c['source_run']);B=Path(c['official_run']);L=Path(c['layer_run'])
    assert read(S/'verification.json')['all_passed']
    rr=rows(S/'records.jsonl');pp=rows(L/'prompts.jsonl')
    assert len(rr)==len(pp)==3392
    role,cats,tr=masks(rr);assert tr.sum()==1000 and (role=='train').sum()==2100
    blocked,sources=reservations()
    parquet=list((B/'source_cache').rglob('test-00000-of-00001.parquet'))[0]
    assert sha(parquet)==read(B/'manifest.json')['source_sha256']['test']
    source=pd.read_parquet(parquet).to_dict('records');fresh=[];availability={}
    seen=set()
    for cat,n in c['fresh_counts'].items():
        pool=[]
        for row in sorted([r for r in source if r['category']==cat],key=lambda r:int(r['question_id'])):
            key=hashlib.sha256(io.canon(row['question']).encode()).hexdigest()
            if key in blocked or key in seen:continue
            pool.append(row);seen.add(key)
        availability[cat]=len(pool);assert len(pool)>=n,(cat,len(pool),n)
        random.Random(str(c['seed'])+'/'+cat).shuffle(pool)
        for row in pool[:n]:
            row=copy.deepcopy(row);row['options']=list(row['options'])
            for k in ['question_id','answer_index']:row[k]=int(row[k])
            fresh.append({'index':len(fresh),'role':'fresh','official':module.preprocess([row])[0]})
    assert len(fresh)==660
    F=R/'confirmation';(F/'qwen17').mkdir(parents=True,exist_ok=True)
    (F/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in fresh))
    (R/'reserve.jsonl').write_text(''.join(json.dumps({'stem':r['official']['question'],'role':'fresh'})+'\n' for r in fresh))
    (F/'validation.json').write_bytes((B/'validation.json').read_bytes())
    tok=AutoTokenizer.from_pretrained(**{'pretrained_model_name_or_path':c['solvers']['qwen17']['model'],'revision':c['solvers']['qwen17']['revision']})
    newpp=[io.fit_prompt(module,tok,read(F/'validation.json'),r['official']) for r in fresh]
    (F/'qwen17/prompts.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in newpp))
    for r in fresh:rr.append({'index':len(rr),'role':'fresh','source':'confirmation','source_index':r['index'],'official':r['official']})
    pp+=newpp
    assert len({io.canon(r['official']['question']) for r in rr})==len(rr)==4052
    (R/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rr))
    (R/'prompts.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in pp))
    src=[S/'records.jsonl',S/'qwen17/features.npy',S/'qwen17/n2100/heads.joblib',S/'qwen17/n2100/fit.json',L/'prompts.jsonl',B/'code/official_sources.json']
    for name in code_hashes():
        dest=R/'code'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((CODE/name).read_bytes())
    v={'registered_unix':time.time(),'code_sha256':code_hashes(),'source_sha256':{str(p):sha(p) for p in src},
       'records_sha256':sha(R/'records.jsonl'),'prompts_sha256':sha(R/'prompts.jsonl'),
       'reservation_sources':sources,'blocked_stem_hashes':len(blocked),'fresh_availability':availability,
       'counts':dict(Counter(r['role'] for r in rr)),'fresh_counts':c['fresh_counts'],
       'fresh_sha256':sha(F/'records.jsonl'),'scope':c['scope'],'synthetic':sanity()}
    write(R/'manifest.json',v);commit();return v

def extract(commit):
    import torch,gc
    from transformers import AutoModel,AutoTokenizer
    R=root();c=cfg();check()
    if (R/'extract.json').exists():return read(R/'extract.json')
    pp=rows(R/'prompts.jsonl');rr=rows(R/'records.jsonl');role,cats,tr=masks(rr)
    result={};benchmark_ids=np.random.default_rng(c['seed']).choice(np.flatnonzero(role=='train'),64,replace=False).tolist()
    for channel,spec in [('solver',c['solvers']['qwen17']),('semantic',c['semantic'])]:
        start=time.monotonic();tok=AutoTokenizer.from_pretrained(spec['model'],revision=spec['revision'],padding_side='left')
        encoded=tok([p['text'] for p in pp],return_offsets_mapping=channel=='solver',truncation=False)
        ids_list=encoded['input_ids'];assert max(map(len,ids_list))<32768
        if channel=='solver':assert all(a==p['tokens'] for a,p in zip(ids_list,pp))
        n=len(pp);d=spec['hidden_size'];last=np.empty((n,d),dtype=np.float16)
        if channel=='solver':
            starts=[];meta=[];counts=[]
            for p,r,offset in zip(pp,rr,encoded['offset_mapping']):
                # Find the final problem exactly; this excludes exemplars, not question content.
                body='Question:\n'+r['official']['question']+'\nOptions:\n'
                char=p['text'].rfind(body);assert char>=0
                option=char+len(body)-len('Options:\n');cue=p['text'].rfind("Answer: Let's think step by step.")
                start_idx=next(i for i,(a,b) in enumerate(offset) if b>char)
                mm=[];m=len(offset)-start_idx
                for j,(a,b) in enumerate(offset[start_idx:]):
                    mm.append([j/max(m-1,1),float(a<option),float(option<=a<cue),float(a>=cue)])
                starts.append(start_idx);counts.append(m);meta.extend(mm)
            offsets=np.r_[0,np.cumsum(counts)]
            tokens=np.lib.format.open_memmap(R/'tokens.npy',mode='w+',dtype=np.float16,shape=(int(offsets[-1]),d))
            np.save(R/'token_offsets.npy',offsets);np.save(R/'token_meta.npy',np.asarray(meta,dtype=np.float16))
        model=AutoModel.from_pretrained(spec['model'],revision=spec['revision'],torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
        assert model.config.hidden_size==d
        def batch(ii):
            width=max(len(ids_list[i]) for i in ii)
            ids=torch.full((len(ii),width),tok.pad_token_id,device='cuda',dtype=torch.long);mask=torch.zeros_like(ids)
            for j,i in enumerate(ii):
                ids[j,-len(ids_list[i]):]=torch.tensor(ids_list[i],device='cuda');mask[j,-len(ids_list[i]):]=1
            return {'input_ids':ids,'attention_mask':mask,'position_ids':(mask.cumsum(-1)-1).clamp_min(0),'use_cache':False}
        with torch.inference_mode():
            for _ in range(2):model(**batch(benchmark_ids[:8]))
            times=[]
            for j in range(0,64,8):
                inp=batch(benchmark_ids[j:j+8]);torch.cuda.synchronize();t=time.perf_counter()
                out=model(**inp);torch.cuda.synchronize();times.append((time.perf_counter()-t)/8)
            del out
            forward_start=time.monotonic();order=sorted(range(n),key=lambda i:len(ids_list[i]))
            for k in range(0,n,c['extraction_batch_size']):
                ii=order[k:k+c['extraction_batch_size']];out=model(**batch(ii)).last_hidden_state
                raw=out[:,-1].float()
                if channel=='semantic':raw=torch.nn.functional.normalize(raw,p=2,dim=-1)
                last[ii]=raw.cpu().numpy()
                if channel=='solver':
                    for j,i in enumerate(ii):tokens[offsets[i]:offsets[i+1]]=out[j,-counts[i]:].float().cpu().numpy()
                del out,raw
                if k%(c['extraction_batch_size']*20)==0:print(json.dumps({'extract':channel,'completed':min(k+len(ii),n),'total':n}),flush=True)
        np.save(R/f'{channel}.npy',last)
        v={'total_seconds':time.monotonic()-start,'forward_and_export_seconds':time.monotonic()-forward_start,
           'gpu':torch.cuda.get_device_name(0),'peak_bytes':torch.cuda.max_memory_allocated(),'shape':list(last.shape),
           'benchmark_ms_per_question':1000*float(np.mean(times)), 'benchmark_batch8_ms_per_question':[1000*t for t in times],
           'benchmark_questions':64,'benchmark_ids_sha256':hashlib.sha256(json.dumps(benchmark_ids).encode()).hexdigest(),
           'max_prompt_tokens':max(map(len,ids_list)), 'feature_sha256':sha(R/f'{channel}.npy')}
        if channel=='solver':
            tokens.flush();assert np.isfinite(tokens).all()
            cached=np.load(Path(c['source_run'])/'qwen17/features.npy').astype(np.float64);fresh=last[:3392].astype(np.float64)
            co=np.sum(cached*fresh,axis=1)/np.sqrt(np.sum(cached**2,axis=1)*np.sum(fresh**2,axis=1))
            ref=joblib.load(Path(c['source_run'])/'qwen17/n2100/heads.joblib')
            oldz=ref['pooled']['head'].decision_function(ref['transform'].transform(cached.astype(np.float32)))
            newz=ref['pooled']['head'].decision_function(ref['transform'].transform(fresh.astype(np.float32)))
            v['control']={'mean_cosine':float(co.mean()),'p99_abs_logit':float(np.quantile(abs(oldz-newz),.99)),
                          'mean_probability_difference':float(abs(expit(oldz[role[:3392]=='test']).mean()-expit(newz[role[:3392]=='test']).mean()))}
            assert v['control']['mean_cosine']>.999 and v['control']['p99_abs_logit']<.05
            assert v['control']['mean_probability_difference']<.002
            means=[];seconds=[]
            for i in np.flatnonzero(tr):
                a=np.asarray(tokens[offsets[i]:offsets[i+1]],dtype=np.float64)
                means.append(a.mean(0));seconds.append((a*a).mean(0))
            mean=np.mean(means,axis=0);scale=np.sqrt(np.maximum(np.mean(seconds,axis=0)-mean**2,1e-8))
            np.savez(R/'token_transform.npz',mean=mean.astype(np.float32),scale=scale.astype(np.float32))
            v.update({'token_shape':list(tokens.shape),'token_bytes':int(tokens.nbytes),'token_count_quantiles':np.quantile(counts,[0,.5,.95,1]).tolist(),
                      'token_sha256':sha(R/'tokens.npy'),'offsets_sha256':sha(R/'token_offsets.npy')})
            del tokens
        result[channel]=v
        write(R/f'extract_{channel}.json',v);commit()
        del model;gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    result['summary']={k:{'ms_per_question':v['benchmark_ms_per_question'],'seconds':v['total_seconds']} for k,v in result.items()}
    write(R/'extract.json',result);commit();return result

def fit_linear(commit):
    R=root();c=cfg();check()
    if (R/'fit_linear.json').exists():return read(R/'fit_linear.json')
    rr=rows(R/'records.jsonl');pp=rows(R/'prompts.jsonl');role,cats,tr=masks(rr);train=role=='train';dev=role=='dev'
    y=old_labels(rr,{'train','dev'});assert np.isnan(y[~(train|dev)]).all()
    ref=joblib.load(Path(c['source_run'])/'qwen17/n2100/heads.joblib')
    fresh=np.load(R/'solver.npy').astype(np.float32);cached=fresh.copy();cached[:3392]=np.load(Path(c['source_run'])/'qwen17/features.npy')
    X=ref['transform'].transform(cached);base=ref['pooled']['head'].decision_function(X)
    body=[r['official']['question']+'\n'+'\n'.join(r['official']['options']) for r in rr]
    lengths=np.array([[np.log1p(len(p['tokens'])),np.log1p(len(b)),np.log1p(sum(ch.isdigit() for ch in b)),np.log1p(b.count('\n'))] for p,b in zip(pp,body)])
    pred={'cached_linear':base,'global_constant':np.full(len(rr),ref['global_constant'])}
    lookup=dict(zip(c['covered_categories'],ref['domain_constant']))
    pred['domain_constant']=np.array([lookup.get(k,ref['global_constant']) for k in cats])
    for name,data in [('length',lengths),('tfidf',body)]:
        b=ref['baselines'][name];pred[name]=b['head'].decision_function(b['transform'].transform(data))
    semantic=np.load(R/'semantic.npy').astype(np.float32);ss=StandardScaler().fit(semantic[tr]);SX=ss.transform(semantic)
    fs=StandardScaler().fit(fresh[tr]);FX=fs.transform(fresh)
    features={'fresh_linear':FX,'semantic_linear':SX,'hybrid_linear':np.column_stack([X,SX])}
    bundles={};summary={'trials':{},'selected':{},'train_nll':{},'dev_nll':{},'test_labels_read':False}
    t=time.monotonic()
    for name,x in features.items():
        heads=[];trials=[]
        for cref in c['reference_C_grid']:
            head=LogisticRegression(C=cref*c['C_actual_multiplier'],max_iter=3000,tol=1e-5,random_state=c['seed']).fit(x[train],y[train])
            assert head.n_iter_.max()<3000
            trials.append({'C_reference':cref,'C_actual':head.C,'dev_nll':macro(y[dev],head.decision_function(x[dev]),cats[dev])});heads.append(head)
        j=min(range(len(trials)),key=lambda j:trials[j]['dev_nll']);bundles[name]=heads[j]
        pred[name]=heads[j].decision_function(x);summary['trials'][name]=trials;summary['selected'][name]=trials[j]
    for name,z in pred.items():
        summary['train_nll'][name]=macro(y[train],z[train],cats[train]);summary['dev_nll'][name]=macro(y[dev],z[dev],cats[dev])
    np.savez(R/'linear_predictions.npz',**pred);np.save(R/'last_standardized.npy',X.astype(np.float32))
    joblib.dump({'heads':bundles,'semantic_scaler':ss,'fresh_scaler':fs},R/'linear_heads.joblib')
    summary['seconds']=time.monotonic()-t;summary['summary']=summary['dev_nll'];write(R/'fit_linear.json',summary);commit();return summary

def fit_readers(commit):
    from readers import fit
    check();return fit(commit)

def lock(commit):
    R=root();check()
    if (R/'prediction_lock.json').exists():return read(R/'prediction_lock.json')
    pp={k:v for k,v in np.load(R/'linear_predictions.npz').items()};pp.update(dict(np.load(R/'reader_predictions.npz')))
    rr=rows(R/'records.jsonl');role,cats,_=masks(rr);dev=role=='dev';y=old_labels(rr,{'train','dev'})
    candidates=['cached_linear','semantic_linear','hybrid_linear','last_reader','mean_reader','attention_reader']
    scores={k:macro(y[dev],pp[k][dev],cats[dev]) for k in candidates};selected=min(candidates,key=lambda k:scores[k])
    pp['dev_selected']=pp[selected].copy();assert all(np.isfinite(z).all() and len(z)==len(rr) for z in pp.values())
    np.savez(R/'predictions.npz',**pp)
    v={'locked_unix':time.time(),'selected':selected,'dev_scores':scores,'predictions_sha256':sha(R/'predictions.npz'),
       'code_sha256':code_hashes(),'fit_sha256':{n:sha(R/n) for n in ['fit_linear.json','fit_readers.json']},
       'methods':list(pp),'test_labels_read':False,'summary':{'selected':selected,'dev_scores':scores}}
    write(R/'prediction_lock.json',v);commit();return v

def generate(commit):
    import torch
    from huggingface_hub import snapshot_download
    R=root();c=cfg();check();locked=read(R/'prediction_lock.json')
    assert sha(R/'predictions.npz')==locked['predictions_sha256']
    if (R/'generate.json').exists():return read(R/'generate.json')
    io.CODE=CODE;io.ROOT=R/'confirmation';module=io.official();spec=c['solvers']['qwen17']
    weights=snapshot_download(spec['model'],revision=spec['revision'],allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken','merges.txt'])
    module.args.model=weights;original=module.LLM
    module.LLM=lambda **kw:original(**kw,max_num_seqs=64,max_num_batched_tokens=8192)
    random.seed(str(c['seed'])+'/official');model,tok=module.load_model()
    assert model[1].temperature==0 and model[1].max_tokens==2048 and model[1].stop==['Question:']
    start=time.time();summaries={}
    for cat in c['fresh_counts']:summaries[cat]=io.run_category('qwen17',cat,module,model,tok,commit)
    v={'generation_started_unix':start,'completed_unix':time.time(),'categories':summaries,
       'gpu':torch.cuda.get_device_name(0),'summary':{k:{'n':v['questions'],'official_score':v['accuracy']} for k,v in summaries.items()}}
    write(R/'generate.json',v);commit();return v

def all_labels(rr):
    y=old_labels(rr,{'train','dev','test','shift'});tables={}
    for cat in cfg()['fresh_counts']:
        v=read(root()/'confirmation/qwen17/labels'/f'{cat}.json');tables.update(zip(v['indices'],v['labels']))
    for i,r in enumerate(rr):
        if r['source']=='confirmation':y[i]=tables[r['source_index']]
    assert np.isin(y,[0,1]).all();return y
def metric(y,z,cats):
    p=expit(z);by={}
    for cat in sorted(set(cats)):
        m=cats==cat;yy=y[m];qq=p[m]
        by[cat]={'n':int(m.sum()),'observed':float(yy.mean()),'predicted':float(qq.mean()),
                 'nll':float(ll(yy,z[m]).mean()),'brier':float(np.mean((qq-yy)**2)),
                 'bias_pp':100*float((qq-yy).mean()),'auroc':float(roc_auc_score(yy,qq)) if len(set(yy))==2 else None}
    return {'n':len(y),'nll':float(np.mean([b['nll'] for b in by.values()])),
            'score_mae_pp':float(np.mean([abs(b['bias_pp']) for b in by.values()])),
            'brier':float(np.mean([b['brier'] for b in by.values()])),
            'macro_auroc':float(np.mean([b['auroc'] for b in by.values() if b['auroc'] is not None])), 'subjects':by}
def evaluate(commit):
    R=root();c=cfg();check();lock=read(R/'prediction_lock.json')
    assert sha(R/'predictions.npz')==lock['predictions_sha256']
    if (R/'evaluate.json').exists():return read(R/'evaluate.json')
    rr=rows(R/'records.jsonl');role,cats,_=masks(rr);y=all_labels(rr);p=dict(np.load(R/'predictions.npz'))
    covered=np.isin(cats,c['covered_categories'])
    suites={'fresh_all':role=='fresh','fresh_covered':(role=='fresh')&covered,
            'fresh_shift':(role=='fresh')&~covered,'cached_covered':role=='test','cached_shift':role=='shift'}
    comparisons={'semantic_vs_cached':('semantic_linear','cached_linear'),'hybrid_vs_cached':('hybrid_linear','cached_linear'),
                 'attention_vs_last':('attention_reader','last_reader'),'attention_vs_mean':('attention_reader','mean_reader'),
                 'attention_vs_cached':('attention_reader','cached_linear'),'mean_vs_cached':('mean_reader','cached_linear'),
                 'selected_vs_cached':('dev_selected','cached_linear'),'cached_vs_domain':('cached_linear','domain_constant'),
                 'semantic_vs_tfidf':('semantic_linear','tfidf'),'fresh_vs_cached':('fresh_linear','cached_linear')}
    out={'selected':lock['selected'],'suites':{},'uncertainty':'Paired stratified question bootstrap, fixed fitted heads and named subjects; seed variability reported separately.'}
    for suite,m in suites.items():
        yy=y[m];cc=cats[m];pred={k:z[m] for k,z in p.items()};metrics={k:metric(yy,z,cc) for k,z in pred.items()}
        rng=np.random.default_rng(c['seed']);draws={cat:rng.choice(np.flatnonzero(cc==cat),size=(c['bootstrap_draws'],int((cc==cat).sum())),replace=True) for cat in sorted(set(cc))}
        boot={}
        for name,z in pred.items():
            losses=ll(yy,z);bias=100*(expit(z)-yy)
            boot[name]=(np.mean([losses[d].mean(1) for d in draws.values()],axis=0),
                        np.mean([abs(bias[d].mean(1)) for d in draws.values()],axis=0))
        contrasts={}
        for key,(a,b) in comparisons.items():
            contrasts[key]={}
            for j,measure in enumerate(['nll','score_mae_pp']):
                contrasts[key][measure]={'change':metrics[a][measure]-metrics[b][measure],
                                         'ci95':np.quantile(boot[a][j]-boot[b][j],[.025,.975]).tolist()}
        calibration={}
        for name in ['cached_linear','semantic_linear','hybrid_linear','attention_reader','dev_selected']:
            q=expit(pred[name]);bins=[]
            for lo in np.arange(0,1,.1):
                take=(q>=lo)&(q<lo+.1);n=int(take.sum())
                if n:bins.append({'low':float(lo),'n':n,'predicted':float(q[take].mean()),'observed':float(yy[take].mean())})
            calibration[name]=bins
        out['suites'][suite]={'methods':metrics,'comparisons':contrasts,'calibration':calibration}
    seeds=dict(np.load(R/'reader_seed_predictions.npz'))
    out['seed_results']={k:{suite:metric(y[m],z[m],cats[m]) for suite,m in suites.items()} for k,z in seeds.items()}
    out['summary']={s:{k:{m:v[m] for m in ['nll','score_mae_pp']} for k,v in x['methods'].items() if k in ['cached_linear','semantic_linear','hybrid_linear','last_reader','mean_reader','attention_reader']} for s,x in out['suites'].items()}
    write(R/'evaluate.json',out);commit();return out

def verify(commit):
    R=root();c=cfg();m=check();lock=read(R/'prediction_lock.json');g=read(R/'generate.json');e=read(R/'evaluate.json')
    rr=rows(R/'records.jsonl');role,cats,tr=masks(rr);checks={}
    checks['locked_predictions_unchanged']=sha(R/'predictions.npz')==lock['predictions_sha256']
    checks['predictions_before_new_generation']=lock['locked_unix']<g['generation_started_unix']
    checks['fresh_records_unchanged']=sha(R/'confirmation/records.jsonl')==m['fresh_sha256']
    checks['unique_stems']=len({io.canon(r['official']['question']) for r in rr})==4052
    checks['training_counts']=dict(Counter(cats[role=='train']))=={k:700 for k in c['covered_categories']}
    checks['dev_counts']=dict(Counter(cats[role=='dev']))=={k:60 for k in c['covered_categories']}
    checks['fresh_counts']=dict(Counter(cats[role=='fresh']))==c['fresh_counts']
    checks['transform_train_only']=int(tr.sum())==1000 and all(role[tr]=='train')
    blocked=set(read(CODE/'history_hashes.json')['stem_sha256'])
    for path,h in m['reservation_sources'].items():
        assert sha(path)==h,path
        for r in rows(path):
            if not isinstance(r,dict):continue
            for obj in [r,r.get('official',{}),r.get('record',{}),r.get('task',{})]:
                if not isinstance(obj,dict):continue
                for key in ['question','stem','problem','raw_question']:
                    s=obj.get(key)
                    if isinstance(s,str) and s:blocked.add(hashlib.sha256(io.canon(s).encode()).hexdigest())
    checks['fresh_disjoint_from_tracked_history']=all(hashlib.sha256(io.canon(r['official']['question']).encode()).hexdigest() not in blocked for r in rr if r['role']=='fresh')
    for name,info in read(CODE/'official_sources.json')['files'].items():checks['official/'+name]=sha(CODE/'official'/name)==info['sha256']
    for cat in c['fresh_counts']:
        p=R/'confirmation/qwen17';ans=read(p/'answers'/f'{cat}.json');state=read(p/'rng'/f'{cat}.json')
        yy,after=io.replay_author_labels(ans,state['before']);lab=read(p/'labels'/f'{cat}.json')
        checks[cat+'/official_replay']=yy==lab['labels'] and after==state['after'] and sum(yy)==g['categories'][cat]['correct']
    old=read(Path(c['layer_run'])/'evaluate.json')
    for name,prev in [('cached_covered','test'),('cached_shift','shift')]:
        ref=old['suites'][prev]['methods']['cached_final'];new=e['suites'][name]['methods']['cached_linear']
        for measure in ['nll','score_mae_pp']:checks[name+'/'+measure+'/baseline_anchor']=abs(new[measure]-ref[measure])<1e-9
    for name,pred in np.load(R/'predictions.npz').items():checks[name+'/predictions_finite']=len(pred)==4052 and bool(np.isfinite(pred).all())
    checks['test_labels_masked_during_fit']=read(R/'fit_linear.json')['test_labels_read'] is False and read(R/'fit_readers.json')['test_labels_read'] is False
    v={'checks':checks,'passed':int(sum(checks.values())),'total':len(checks),'all_passed':bool(all(checks.values()))}
    assert v['all_passed'],v;write(R/'verify.json',v);commit();return v
