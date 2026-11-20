"""One frozen small predictor, many target-model outcome heads."""
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scale_core import read_jsonl,write_json,sha,digest,utc,scores,calibration,calibrate,scores_nll


def normalized(text):
    return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',text)).strip().casefold()

def task_key(prompt):
    # The releases use model-specific instructions before the same task body.
    # Preserve the complete question AND options; remove only the instruction prefix.
    return normalized(prompt.split('\n\n\n',1)[-1])


def prepare(root,p):
    from huggingface_hub import hf_hub_download
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.json').exists():
        m=json.loads((root/'manifest.json').read_text());assert m['protocol_sha256']==digest(p)
        assert sha(root/'records.jsonl')==m['records_sha256'];return m
    base=Path('/runs')/p['base_run']
    original=[r for r in read_jsonl(base/'records.jsonl') if r['domain']=='mmlu']
    target_names=list(p['targets']); maps={}; source_meta={}
    for name,src in p['targets'].items():
        path=Path(hf_hub_download(src['dataset'],'graded_dataset_generations.jsonl',repo_type='dataset',revision=src['revision'],cache_dir='/runs/gcm-audit-v1/raw_cache'))
        rows=read_jsonl(path); table=defaultdict(list)
        for i,r in enumerate(rows):
            assert r['is_correct'] in ['yes','no']
            table[task_key(r['input_prompt'])].append((i,r))
        maps[name]=table;source_meta[name]={'rows':len(rows),'sha256':sha(path),'bytes':path.stat().st_size,
            'example_instruction_prefix':rows[0]['input_prompt'].split('\n\n\n',1)[0]}
    records=[]; labels=defaultdict(list); missing=Counter(); count=defaultdict(Counter)
    for r in original:
        key=task_key(r['problem']); pair=[]; refs=[]; provenance=[]
        for name in target_names:
            matches=maps[name].get(key,[])
            if not matches:missing[name]+=1;break
            original_id=int(r['source_index'].split(':')[1])
            selected=next((v for v in matches if v[0]==original_id),None)
            if selected is None:selected=min(matches,key=lambda v:digest([p['seed'],name,v[0]]))
            i,s=selected;pair.append(int(s['is_correct']=='yes'));refs.append(s['correct_answer']);provenance.append(i)
        if len(pair)!=len(target_names):continue
        # Same question/options AND consistent reference answers across targets.
        assert all(normalized(json.dumps(ref,sort_keys=True))==normalized(json.dumps(refs[0],sort_keys=True)) for ref in refs)
        rec={**r,'index':len(records),'old_index':r['index'],'target_source_rows':provenance}
        records.append(rec);labels[r['split']].append(pair)
        for name,y in zip(target_names,pair):count[r['split']+':'+name]['success' if y else 'failure']+=1
    audit={'matched_questions':len(records),'sources':source_meta,'missing_matches':dict(missing),
        'splits':dict(Counter(r['split'] for r in records))}
    write_json(root/'preparation_audit.json',audit);print(json.dumps(audit),flush=True)
    assert len(records)>10000 and len({r['group_id'] for r in records})==len(records),audit
    (root/'records.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    for split,ys in labels.items():
        ids=np.array([r['index'] for r in records if r['split']==split]);np.savez(root/f'labels_{split}.npz',ids=ids,y=np.array(ys,dtype=np.int8))
    write_json(root/'protocol.json',p)
    m={'created_utc':utc(),'protocol_sha256':digest(p),'records_sha256':sha(root/'records.jsonl'),
        'label_sha256':{s:sha(root/f'labels_{s}.npz') for s in labels},'questions':len(records),
        'splits':dict(Counter(r['split'] for r in records)),'target_names':target_names,'outcomes':{k:dict(v) for k,v in count.items()},
        'missing_matches':dict(missing),'sources':source_meta,'new_solver_generations':0,'outcome_selection':False}
    write_json(root/'manifest.json',m);return m


def tensor_batch(tokens,tokenizer):
    import torch
    n=max(map(len,tokens));x=torch.full((len(tokens),n),tokenizer.pad_token_id,device='cuda',dtype=torch.long);mask=torch.zeros_like(x)
    for i,t in enumerate(tokens):x[i,-len(t):]=torch.tensor(t,device='cuda');mask[i,-len(t):]=1
    return {'input_ids':x,'attention_mask':mask,'position_ids':(mask.cumsum(-1)-1).clamp_min(0)}


def extract(root,p,encoder):
    import torch
    from transformers import AutoModel,AutoTokenizer
    root=Path(root);dest=root/f'features_{encoder}.npz';meta=dest.with_suffix('.json')
    if dest.exists():
        d=json.loads(meta.read_text());assert d['records_sha256']==sha(root/'records.jsonl');return d
    start=time.monotonic();spec=p['predictors'][encoder]
    tokenizer=AutoTokenizer.from_pretrained(spec['id'],revision=spec['revision'])
    model=AutoModel.from_pretrained(spec['id'],revision=spec['revision'],torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    model.config.use_cache=False
    records=read_jsonl(root/'records.jsonl');tokens=[]
    for r in records:
        prompt=tokenizer.apply_chat_template([{'role':'user','content':r['problem']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if encoder=='8b':assert prompt==r['prompt']
        t=tokenizer.encode(prompt,add_special_tokens=False);assert len(t)<=p['input_limit'];tokens.append(t)
    h=np.empty((len(records),model.config.hidden_size),dtype=np.float32);present=np.zeros(len(records),dtype=bool)
    if encoder=='8b':
        base=Path('/runs')/p['base_run'];old={r['index']:r for r in read_jsonl(base/'records.jsonl')}
        with np.load(base/'features_fit.npz') as f:
            positions={int(i):j for j,i in enumerate(f['ids'])};cached=f['h']
            for r in records:
                i=r['index']; oi=r['old_index']
                if oi in positions:
                    assert old[oi]['prompt']==r['prompt'];h[i]=cached[positions[oi]];present[i]=True
    benchmark=[r['index'] for r in records if r['split']=='train'][:64]
    samples=[tokens[i] for i in benchmark];timing={}
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for size in [1,8]:
            batches=[tensor_batch(samples[i:i+size],tokenizer) for i in range(0,len(samples),size)]
            for b in batches[:min(4,len(batches))]:model(**b,use_cache=False)
            elapsed=[]
            for b in batches:
                torch.cuda.synchronize();t0=time.perf_counter();model(**b,use_cache=False);torch.cuda.synchronize();elapsed.append((time.perf_counter()-t0)*1000)
            timing[str(size)]={'batch_size':size,'batches':len(batches),'mean_batch_ms':float(np.mean(elapsed)),
                'p50_batch_ms':float(np.median(elapsed)),'p95_batch_ms':float(np.percentile(elapsed,95)),
                'questions_per_second':float(len(samples)/(sum(elapsed)/1000))}
        missing=np.flatnonzero(~present)
        for off in range(0,len(missing),16):
            ids=missing[off:off+16];out=model(**tensor_batch([tokens[int(i)] for i in ids],tokenizer),use_cache=False).last_hidden_state[:,-1]
            h[ids]=out.float().cpu().numpy()
            if off%512==0:print(json.dumps({'encoder':encoder,'new_features':off+len(ids),'new_total':len(missing),'cached':int(present.sum())}),flush=True)
    assert np.isfinite(h).all()
    temp=dest.with_suffix('.partial')
    with temp.open('wb') as f:np.savez_compressed(f,ids=np.array([r['index'] for r in records]),h=h)
    temp.replace(dest)
    result={'encoder':encoder,'model':spec,'dimensions':h.shape[1],'questions':len(h),'cached_questions':int(present.sum()),
        'new_questions':int((~present).sum()),'seconds':time.monotonic()-start,'parameter_count':sum(v.numel() for v in model.parameters()),
        'gpu':torch.cuda.get_device_name(),'peak_allocated_gpu_bytes':torch.cuda.max_memory_allocated(),
        'resident_forward_benchmark':timing,'benchmark_questions':len(samples),'benchmark_mean_input_tokens':float(np.mean([len(t) for t in samples])),
        'cost_scope':p['cost'],'records_sha256':sha(root/'records.jsonl'),'sha256':sha(dest)}
    write_json(meta,result);return result


def fit_logistic(X,q,C,max_iter):
    from sklearn.linear_model import LogisticRegression
    from scipy import sparse
    q=np.asarray(q)
    if np.all((q==0)|(q==1)):
        model=LogisticRegression(C=C,max_iter=max_iter,tol=1e-5,solver='lbfgs').fit(X,q.astype(int))
    else:
        xx=sparse.vstack([X,X]) if sparse.issparse(X) else np.concatenate([X,X])
        model=LogisticRegression(C=C,max_iter=max_iter,tol=1e-5,solver='lbfgs').fit(xx,np.r_[np.ones(len(q)),np.zeros(len(q))],sample_weight=np.r_[q,1-q])
    return model


def fit(root,p):
    import joblib
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_extraction.text import TfidfVectorizer
    from threadpoolctl import threadpool_limits
    threadpool_limits(6);root=Path(root)
    if (root/'fit.json').exists():return json.loads((root/'fit.json').read_text())
    records=read_jsonl(root/'records.jsonl'); manifest=json.loads((root/'manifest.json').read_text());target_names=manifest['target_names']
    tr=np.array([r['split']=='train' for r in records]);va=np.array([r['split']=='validation' for r in records]);te=~(tr|va)
    with np.load(root/'labels_train.npz') as f:
        assert np.array_equal(f['ids'],np.flatnonzero(tr));yt=f['y'].astype(float)
    with np.load(root/'labels_validation.npz') as f:
        assert np.array_equal(f['ids'],np.flatnonzero(va));yv=f['y'].astype(float)
    # Test outcome labels are deliberately not opened by fitting.
    predictions={'model_prior':np.tile(yt.mean(0),(te.sum(),1))};dev={'model_prior':np.tile(yt.mean(0),(va.sum(),1))};models={};diagnostics={}
    subjects=np.array([r['subject'] for r in records]);subject_prior=np.empty((te.sum(),len(target_names)));subject_dev=np.empty_like(yv)
    for j in range(len(target_names)):
        prior={s:(yt[subjects[tr]==s,j].sum()+20*yt[:,j].mean())/((subjects[tr]==s).sum()+20) for s in set(subjects[tr])}
        subject_prior[:,j]=[prior.get(s,yt[:,j].mean()) for s in subjects[te]];subject_dev[:,j]=[prior.get(s,yt[:,j].mean()) for s in subjects[va]]
    predictions['subject_prior']=subject_prior;dev['subject_prior']=subject_dev
    for encoder in ['4b','8b','tfidf']:
        if encoder=='tfidf':
            vector=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=30000,sublinear_tf=True)
            texts=np.array([r['problem'] for r in records]);X=vector.fit_transform(texts[tr]);V=vector.transform(texts[va]);T=vector.transform(texts[te]);transformer=vector
        else:
            with np.load(root/f'features_{encoder}.npz') as f:
                assert np.array_equal(f['ids'],np.arange(len(records)));h=f['h'].astype(np.float32)
            transformer=StandardScaler().fit(h[tr]);X=transformer.transform(h[tr]);V=transformer.transform(h[va]);T=transformer.transform(h[te]);del h
        def choose(target,validation):
            candidates=[];best=None
            for C in p['baseline_C']:
                lm=fit_logistic(X,target,C,p['head_max_iter']);pred=lm.predict_proba(V)[:,1];value=scores_nll(pred,validation)
                candidates.append({'C':C,'validation_nll':value,'iterations':lm.n_iter_.tolist()})
                if best is None or value<best[0]:best=(value,lm,pred,C)
            assert max(best[1].n_iter_)<p['head_max_iter'],'Selected head did not converge'
            return best,candidates
        if encoder!='tfidf':
            best,trials=choose(yt.mean(1),yv.mean(1));sval=best[2];stest=best[1].predict_proba(T)[:,1]
            pars=[calibration(sval,yv[:,j]) for j in range(len(target_names))]
            name=encoder+'_shared';predictions[name]=np.column_stack([calibrate(stest,v) for v in pars]);dev[name]=np.column_stack([calibrate(sval,v) for v in pars])
            models[name]={'transformer':transformer,'head':best[1],'calibration':pars}
            diagnostics[name]={'C':best[3],'trials':trials,'parameters':int(best[1].coef_.size+1+2*len(target_names))}
        heads=[];params=[];pv=[];pt=[];trials_by_target={}
        for j,target in enumerate(target_names):
            best,trials=choose(yt[:,j],yv[:,j]);pars=calibration(best[2],yv[:,j]);heads.append(best[1]);params.append(pars)
            pv.append(calibrate(best[2],pars));pt.append(calibrate(best[1].predict_proba(T)[:,1],pars))
            trials_by_target[target]={'C':best[3],'trials':trials}
        name=encoder+'_heads';predictions[name]=np.column_stack(pt);dev[name]=np.column_stack(pv)
        models[name]={'transformer':transformer,'heads':heads,'calibration':params}
        diagnostics[name]={'targets':trials_by_target,'parameters':int(sum(m.coef_.size+1 for m in heads)+2*len(target_names))}
        print(json.dumps({'fit_encoder':encoder,'validation_macro_nll':float(np.mean([scores_nll(dev[name][:,j],yv[:,j]) for j in range(len(target_names))]))}),flush=True)
    joblib.dump(models,root/'assessor_heads.joblib');np.savez(root/'test_predictions.npz',ids=np.flatnonzero(te),**predictions)
    np.savez(root/'validation_predictions.npz',ids=np.flatnonzero(va),**dev)
    result={'completed_utc':utc(),'target_names':target_names,'diagnostics':diagnostics,
        'validation':{name:{target_names[j]:scores(v[:,j],yv[:,j]) for j in range(len(target_names))} for name,v in dev.items()},
        'selection':'Validation only; same calibration partition for every learned predictor.',
        'prediction_sha256':sha(root/'test_predictions.npz'),'heads_sha256':sha(root/'assessor_heads.joblib'),'manifest_sha256':sha(root/'manifest.json')}
    write_json(root/'fit.json',result);write_json(root/'PREDICTIONS_LOCK.json',{'utc':utc(),'sha256':result['prediction_sha256'],'heads_sha256':result['heads_sha256']});return result


def evaluate(root,p):
    from scipy.special import logit,expit
    root=Path(root);lock=json.loads((root/'PREDICTIONS_LOCK.json').read_text());assert sha(root/'test_predictions.npz')==lock['sha256']
    manifest=json.loads((root/'manifest.json').read_text());assert sha(root/'labels_test.npz')==manifest['label_sha256']['test']
    with np.load(root/'labels_test.npz') as f:ids=f['ids'].copy();y=f['y'].astype(float)
    with np.load(root/'test_predictions.npz') as f:
        assert np.array_equal(ids,f['ids']);pred={k:f[k].copy() for k in f.files if k!='ids'}
    names=manifest['target_names'];methods={};nll={};rng=np.random.default_rng(p['seed'])
    for name,pr in pred.items():
        per={target:scores(pr[:,j],y[:,j]) for j,target in enumerate(names)}
        methods[name]={'per_target':per,'macro':{metric:float(np.mean([v[metric] for v in per.values()])) for metric in ['nll','brier','auroc','accuracy_at_0_5']}}
        pp=np.clip(pr,1e-7,1-1e-7);nll[name]=-y*np.log(pp)-(1-y)*np.log1p(-pp)
    comparisons={}
    for a,b in p['comparisons']:
        delta=nll[a]-nll[b];mean_delta=delta.mean(1);bs=[float(mean_delta[rng.integers(0,len(y),len(y))].mean()) for _ in range(2000)]
        comparisons[a+'_minus_'+b]={'macro_nll_difference':float(mean_delta.mean()),'paired_question_ci95':np.percentile(bs,[2.5,97.5]).tolist(),
            'per_target_difference':dict(zip(names,delta.mean(0).tolist()))}
    # Supplemental conditional score on questions where exactly one recorded outcome succeeds.
    pairwise={}
    for j in range(len(names)):
        for k in range(j+1,len(names)):
            mask=y[:,j]!=y[:,k];truth=y[mask,j]
            pairwise[names[j]+'_vs_'+names[k]]={'questions':int(mask.sum()),'fraction':float(mask.mean()),'first_model_win_rate':float(truth.mean()),
                'methods':{name:scores(expit(logit(np.clip(v[mask,j],1e-7,1-1e-7))-logit(np.clip(v[mask,k],1e-7,1-1e-7))),truth) for name,v in pred.items()}}
    result={'completed_utc':utc(),'questions':len(y),'target_names':names,'methods':methods,'comparisons':comparisons,'pairwise_disagreements':pairwise,
        'cost':{e:json.loads((root/f'features_{e}.json').read_text()) for e in ['4b','8b']},
        'primary':'Equal-model mean calibrated Bernoulli NLL','new_solver_generations':0,'scope':p['label_policy'],'uncertainty':p['uncertainty']}
    write_json(root/'metrics.json',result)
    lines=['# Shared pre-generation assessor','',f'Test questions: {len(y)}; same questions for {len(names)} target models. No new answers generated.','',
        '| Predictor | Macro NLL | Macro Brier | Macro AUROC |','|---|---:|---:|---:|']
    for name,v in methods.items():
        s=v['macro'];lines.append(f"| {name} | {s['nll']:.5f} | {s['brier']:.5f} | {s['auroc']:.4f} |")
    lines+=['','The shared-score predictor produces one question score followed by target-specific monotone calibration. The heads predictor uses the same single encoder pass with a separate small linear readout per target. Both use validation-only calibration. Raw labels are published historical acceptance; results are exploratory.','',
        'Cost benchmarks measure warmed resident encoder forward passes on identical prompts. They exclude loading, tokenization and network effects; no end-to-end solver speedup was measured.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');return result
