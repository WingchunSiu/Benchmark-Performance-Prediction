import hashlib
import json
import time
from pathlib import Path
import numpy as np

CODE=Path('/root/experiment')
P=json.loads((CODE/'protocol.json').read_text())
ROOT=Path('/runs')/P['run_id']
SOURCE=Path('/runs')/P['source_run']

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.partial');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def metadata():
    with np.load(ROOT/'metadata.npz') as f:return {k:f[k].copy() for k in f.files}

def labels(role,m):
    with np.load(SOURCE/f'labels_{role}.npz') as f:
        assert np.array_equal(f['ids'],m['ids'][m['role']==role])
        return f['y'].astype(float)

def nll(y,p):
    p=np.clip(p,1e-7,1-1e-7);return -y*np.log(p)-(1-y)*np.log1p(-p)

def metric(y,p,g):
    from sklearn.metrics import roc_auc_score
    l=nll(y,p)
    return {'n':len(y),'macro_nll':float(np.mean([l[g==s].mean() for s in sorted(set(g))])),
            'nll':float(l.mean()),'brier':float(np.mean((p-y)**2)),
            'auc':float(roc_auc_score(y,p)),'observed':float(y.mean()),'predicted':float(p.mean()),
            'per_subject':{str(s):{'n':int((g==s).sum()),'nll':float(l[g==s].mean()),
                                 'observed':float(y[g==s].mean()),'predicted':float(p[g==s].mean())} for s in sorted(set(g))}}

def extract_features(commit):
    import torch
    from transformers import AutoModel,AutoTokenizer
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'extract.json').exists():return json.loads((ROOT/'extract.json').read_text())
    for file in ['protocol.json','remote_run.py','experiment.py']:
        (ROOT/file).write_bytes((CODE/file).read_bytes())
    with np.load(SOURCE/'metadata.npz') as f:
        keep=np.isin(f['role'],P['roles']);m={k:f[k][keep].copy() for k in f.files}
    np.savez(ROOT/'metadata.npz',**m)
    with (Path('/runs')/P['records_run']/'records.jsonl').open() as f:
        records={r['index']:r for r in (json.loads(line) for line in f)}
    selected=[records[int(i)] for i in m['ids']]
    assert len(set(r['group_id'] for r in selected))==len(selected)
    spec=P['model'];tok=AutoTokenizer.from_pretrained(spec['id'],revision=spec['revision'])
    tokens=[];content=[]
    for r in selected:
        prompt=tok.apply_chat_template([{'role':'user','content':r['problem']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        assert prompt==r['prompt']
        enc=tok(prompt,add_special_tokens=False,return_offsets_mapping=True)
        begin=prompt.index(r['problem']);end=begin+len(r['problem'])
        cm=[b>begin and a<end for a,b in enc['offset_mapping']]
        assert sum(cm)>0 and len(cm)==len(enc['input_ids']) and len(cm)<=2048
        tokens.append(enc['input_ids']);content.append(cm)
    model=AutoModel.from_pretrained(spec['id'],revision=spec['revision'],torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    assert len(model.layers)==36
    d=model.config.hidden_size;n=len(tokens)
    cache=np.empty((n,3,2,d),dtype=np.float16)
    context={};captured={}
    def capture(layer):
        def hook(module,args,out):
            hidden=out[0] if isinstance(out,tuple) else out
            last=hidden[:,-1].float()
            mean=(hidden.float()*context['content'].unsqueeze(-1)).sum(1)/context['content'].sum(1,keepdim=True)
            captured[layer]=torch.stack([last,mean],dim=1).cpu().numpy()
        return hook
    hooks=[model.layers[11].register_forward_hook(capture(12)),model.layers[23].register_forward_hook(capture(24)),
           model.norm.register_forward_hook(capture(36))]
    # Sorting by input length reduces padding; rows are written back to original order.
    order=sorted(range(n),key=lambda i:len(tokens[i]));started=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for offset in range(0,n,16):
            ii=order[offset:offset+16];width=max(len(tokens[i]) for i in ii)
            ids=torch.full((len(ii),width),tok.pad_token_id,device='cuda',dtype=torch.long)
            mask=torch.zeros_like(ids);cm=torch.zeros_like(ids,dtype=torch.float32)
            for j,i in enumerate(ii):
                length=len(tokens[i]);ids[j,-length:]=torch.tensor(tokens[i],device='cuda');mask[j,-length:]=1
                cm[j,-length:]=torch.tensor(content[i],device='cuda',dtype=torch.float32)
            context['content']=cm
            model(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False)
            for j,layer in enumerate(P['layers']):cache[ii,j]=captured[layer]
            if offset%1024==0:print(json.dumps({'extracted':offset+len(ii),'total':n,'seconds':time.monotonic()-started}),flush=True)
    for hook in hooks:hook.remove()
    assert np.isfinite(cache).all()
    np.save(ROOT/'features.npy',cache)
    old=np.load(SOURCE/'features.npy',mmap_mode='r')[keep]
    new=cache[:,2,0].astype(np.float32)
    cosine=(old*new).sum(1)/(np.linalg.norm(old,axis=1)*np.linalg.norm(new,axis=1))
    result={'n':n,'shape':list(cache.shape),'layers':P['layers'],'layer_definition':'Outputs after decoder blocks 12 and 24; final RMS-normalized output after block 36',
            'roles':{str(r):int((m['role']==r).sum()) for r in set(m['role'])},
            'seconds':time.monotonic()-started,'gpu':torch.cuda.get_device_name(),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'old_last_vector_cosine_median':float(np.median(cosine)),'old_last_vector_cosine_min':float(cosine.min()),
            'old_last_vector_mean_absolute_difference':float(np.mean(np.abs(old-new))),
            'features_sha256':sha(ROOT/'features.npy'),'metadata_sha256':sha(ROOT/'metadata.npz'),'protocol_sha256':sha(CODE/'protocol.json')}
    assert np.median(cosine)>.999 and np.min(cosine)>.99,result
    write(ROOT/'extract.json',result);commit();return result

def feature_matrix(name,h):
    if name=='last':return h[:,2,0].astype(np.float32)
    if name=='layer12':return h[:,0,0].astype(np.float32)
    if name=='layer24':return h[:,1,0].astype(np.float32)
    if name=='layer_concat':return h[:,:,0].reshape(len(h),-1).astype(np.float32)
    if name=='question_mean':return h[:,2,1].astype(np.float32)
    if name=='question_multilayer':return h[:,:,1].reshape(len(h),-1).astype(np.float32)
    raise ValueError(name)

def fit():
    import joblib
    import warnings
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    m=metadata();h=np.load(ROOT/'features.npy',mmap_mode='r');tr=m['role']=='train';dev=m['role']=='development'
    yt=labels('train',m);yd=labels('development',m);gd=m['subject'][dev]
    results={}
    for name in P['methods']:
        dest=ROOT/'fits'/name;dest.mkdir(parents=True,exist_ok=True)
        if (dest/'result.json').exists():results[name]=json.loads((dest/'result.json').read_text());continue
        layer_scalers=None
        if name=='layer_mean':
            layer_scalers=[StandardScaler().fit(h[tr,j,0].astype(np.float32)) for j in range(3)]
            x=sum(sc.transform(h[:,j,0].astype(np.float32)) for j,sc in enumerate(layer_scalers))/3
        else:x=feature_matrix(name,h)
        sc=StandardScaler().fit(x[tr]);x=sc.transform(x)
        best=None;trials=[]
        for c in P['C_grid']:
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning)
                lm=LogisticRegression(C=c,max_iter=2000,tol=1e-5).fit(x[tr],yt)
            pr=lm.predict_proba(x[dev])[:,1];score=metric(yd,pr,gd)['macro_nll']
            trials.append({'C':c,'development_macro_nll':score,'iterations':int(lm.n_iter_[0])})
            if best is None or score<best[0]:best=(score,c,lm)
        pred={role:best[2].predict_proba(x[m['role']==role])[:,1] for role in P['roles'] if role!='train'}
        np.savez(dest/'predictions.npz',**pred)
        joblib.dump({'layer_scalers':layer_scalers,'scaler':sc,'head':best[2],'method':name},dest/'model.joblib')
        result={'name':name,'parameters':int(best[2].coef_.size+1),'C':best[1],'trials':trials,
                'development':metric(yd,pred['development'],gd),
                'id_validation':metric(labels('id_validation',m),pred['id_validation'],m['subject'][m['role']=='id_validation']),
                'predictions_sha256':sha(dest/'predictions.npz'),'model_sha256':sha(dest/'model.joblib')}
        write(dest/'result.json',result);results[name]=result
        print(json.dumps({'name':name,'C':best[1],'development_macro_nll':best[0]}),flush=True)
    write(ROOT/'fit.json',results);return results

def bootstrap(delta,g):
    rng=np.random.default_rng(4671025);values=[delta[g==s] for s in sorted(set(g))];means=np.array([v.mean() for v in values])
    within=[np.mean([rng.choice(v,len(v)).mean() for v in values]) for _ in range(2000)]
    between=[rng.choice(means,len(means)).mean() for _ in range(2000)]
    return {'macro_nll_difference':float(means.mean()),'within_subject_ci95':np.quantile(within,[.025,.975]).tolist(),
            'subject_resampling_ci95':np.quantile(between,[.025,.975]).tolist(),
            'per_subject':dict(zip(sorted(set(g)),means.tolist()))}

def lock():
    results=json.loads((ROOT/'fit.json').read_text())
    best=min(results,key=lambda k:results[k]['development']['macro_nll'])
    obj={'selected':best,'selection':'minimum development macro NLL; includes baseline',
         'methods':list(results),'hashes':{k:sha(ROOT/'fits'/k/'predictions.npz') for k in results},
         'selected_development_nll':results[best]['development']['macro_nll']}
    assert not (ROOT/'evaluate.json').exists()
    write(ROOT/'lock.json',obj);return obj

def evaluate():
    locked=json.loads((ROOT/'lock.json').read_text());m=metadata();pred={}
    for name in locked['methods']:
        file=ROOT/'fits'/name/'predictions.npz';assert sha(file)==locked['hashes'][name]
        with np.load(file) as f:pred[name]={k:f[k].copy() for k in f.files}
    out={'lock':locked,'metrics':{},'comparisons':{}}
    for role in ['ood_test','id_test']:
        y=labels(role,m);g=m['subject'][m['role']==role]
        subsets={role:np.ones(len(y),dtype=bool)}
        if role=='ood_test':subsets['math_test']=np.isin(g,['mmlu:abstract_algebra','mmlu:college_mathematics','mmlu:high_school_statistics'])
        for label,mask in subsets.items():
            out['metrics'][label]={k:metric(y[mask],v[role][mask],g[mask]) for k,v in pred.items()}
            out['comparisons'][label]={k+'_minus_last':bootstrap(nll(y[mask],v[role][mask])-nll(y[mask],pred['last'][role][mask]),g[mask]) for k,v in pred.items() if k!='last'}
        # Existing baseline predictions quantify extraction/batching numerical differences.
        with np.load(SOURCE/'fits/broad_all/predictions.npz') as f:old=f[role].copy()
        out.setdefault('old_baseline_check',{})[role]={'old':metric(y,old,g),'new':metric(y,pred['last'][role],g),
            'prediction_mae':float(np.mean(np.abs(old-pred['last'][role])))}
    write(ROOT/'evaluate.json',out);return out

def run(stage):
    from threadpoolctl import threadpool_limits
    threadpool_limits(6)
    return {'fit':fit,'lock':lock,'evaluate':evaluate}[stage]()
