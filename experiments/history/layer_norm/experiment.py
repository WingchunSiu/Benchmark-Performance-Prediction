import hashlib,json,time,warnings
from pathlib import Path
import numpy as np
CODE=Path('/root/experiment')
P=json.loads((CODE/'protocol.json').read_text())
ROOT=Path('/runs')/P['run_id'];PREVIOUS=Path('/runs')/P['previous_run'];SOURCE=Path('/runs')/P['labels_run']

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.partial');temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(path)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()

def metadata():
    with np.load(ROOT/'metadata.npz') as f:return {k:f[k].copy() for k in f.files}

def labels(role,m):
    with np.load(SOURCE/f'labels_{role}.npz') as f:
        assert np.array_equal(f['ids'],m['ids'][m['role']==role]);return f['y'].astype(float)

def nll(y,p):
    p=np.clip(p,1e-7,1-1e-7);return -y*np.log(p)-(1-y)*np.log1p(-p)

def metrics(y,p,g):
    from sklearn.metrics import roc_auc_score
    loss=nll(y,p)
    return {'n':len(y),'macro_nll':float(np.mean([loss[g==s].mean() for s in sorted(set(g))])),
     'nll':float(loss.mean()),'brier':float(np.mean((p-y)**2)),'auc':float(roc_auc_score(y,p)),
     'predicted':float(p.mean()),'observed':float(y.mean()),
     'subjects':{str(s):{'n':int((g==s).sum()),'nll':float(loss[g==s].mean())} for s in sorted(set(g))}}

def extract_features():
    import torch
    from transformers import AutoModel,AutoTokenizer
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'extract.json').exists():return json.loads((ROOT/'extract.json').read_text())
    for f in ['protocol.json','remote_run.py','experiment.py']:(ROOT/f).write_bytes((CODE/f).read_bytes())
    (ROOT/'metadata.npz').write_bytes((PREVIOUS/'metadata.npz').read_bytes());m=metadata()
    with (Path('/runs')/P['records_run']/'records.jsonl').open() as f:records={r['index']:r for r in map(json.loads,f)}
    spec=P['model'];tok=AutoTokenizer.from_pretrained(spec['id'],revision=spec['revision']);tokens=[]
    for i in m['ids']:
        r=records[int(i)];s=tok.apply_chat_template([{'role':'user','content':r['problem']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        assert s==r['prompt'];tokens.append(tok.encode(s,add_special_tokens=False))
    assert max(map(len,tokens))<=2048
    model=AutoModel.from_pretrained(spec['id'],revision=spec['revision'],torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    assert len(model.layers)==36
    n=len(tokens);d=model.config.hidden_size;h=np.empty((n,3,d),dtype=np.float32);captured={}
    def capture(key):
        def hook(module,args,out):
            hidden=out[0] if isinstance(out,tuple) else out
            captured[key]=hidden[:,-1].float().cpu().numpy()
        return hook
    hooks=[model.layers[23].register_forward_hook(capture(0)),model.layers[35].register_forward_hook(capture(1)),model.norm.register_forward_hook(capture(2))]
    order=sorted(range(n),key=lambda i:len(tokens[i]));started=time.monotonic()
    with torch.inference_mode():
        for start in range(0,n,16):
            ii=order[start:start+16];width=max(len(tokens[i]) for i in ii)
            x=torch.full((len(ii),width),tok.pad_token_id,device='cuda',dtype=torch.long);mask=torch.zeros_like(x)
            for j,i in enumerate(ii):x[j,-len(tokens[i]):]=torch.tensor(tokens[i],device='cuda');mask[j,-len(tokens[i]):]=1
            model(input_ids=x,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False)
            for j in range(3):h[ii,j]=captured[j]
            if start%2048==0:print(json.dumps({'extracted':start+len(ii),'total':n,'seconds':time.monotonic()-started}),flush=True)
    for handle in hooks:handle.remove()
    assert np.isfinite(h).all();np.save(ROOT/'features.npy',h)
    eps=float(model.norm.variance_epsilon);gain=model.norm.weight.float().detach().cpu().numpy();np.save(ROOT/'gain.npy',gain)
    prior=np.load(PREVIOUS/'features.npy',mmap_mode='r')
    old24=prior[:,1,0].astype(np.float32);old36=prior[:,2,0].astype(np.float32)
    # Exact operation order and BF16 rounding used in Qwen3RMSNorm.
    sample=torch.tensor(h[:128,1],device='cuda',dtype=torch.bfloat16)
    with torch.inference_mode():reconstructed=model.norm(sample).float().cpu().numpy()
    assert np.array_equal(reconstructed,h[:128,2])
    result={'n':n,'shape':list(h.shape),'columns':['raw24','raw36','actual_final'],
      'eps':eps,'seconds':time.monotonic()-started,'gpu':torch.cuda.get_device_name(),
      'gain_min_abs':float(np.abs(gain).min()),'gain_max_abs':float(np.abs(gain).max()),
      'old24_mae':float(np.abs(h[:,0]-old24).mean()),'old_final_mae':float(np.abs(h[:,2]-old36).mean()),
      'rmsnorm_reconstruction_exact':True,'features_sha256':sha(ROOT/'features.npy'),'protocol_sha256':sha(ROOT/'protocol.json'),
      'rms_summary':{str(layer):{k:float(v) for k,v in zip(['min','median','max'],np.quantile(np.sqrt((h[:,j]**2).mean(1)+eps),[0,.5,1]))} for j,layer in enumerate([24,36])}}
    write(ROOT/'extract.json',result);return result

def matrix(name,h,eps):
    if name=='actual_final':return h[:,2].copy()
    layer=0 if '24' in name else 1;x=h[:,layer].copy();rms=np.sqrt((x**2).mean(1,keepdims=True)+eps)
    if name.startswith('raw'):return x
    if name.startswith('scale'):return np.log(rms)
    u=x/rms
    return np.concatenate([u,np.log(rms)],axis=1) if name.endswith('_scale') else u

def fit():
    import joblib
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    m=metadata();h=np.load(ROOT/'features.npy',mmap_mode='r');eps=json.loads((ROOT/'extract.json').read_text())['eps']
    tr=m['role']=='train';dv=m['role']=='development';yt=labels('train',m);yd=labels('development',m);g=m['subject'][dv]
    roles=['development','id_validation','ood_test','id_test'];results={}
    for name in P['methods']:
        dest=ROOT/'fits'/name;dest.mkdir(parents=True,exist_ok=True)
        x=matrix(name,h,eps);sc=StandardScaler().fit(x[tr]);x=sc.transform(x);best=None;fixed=None;trials=[]
        grid=[10000.] if name.startswith('scale') else P['C_grid']
        for c in grid:
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning)
                lm=LogisticRegression(C=c,max_iter=2000,tol=1e-5).fit(x[tr],yt)
            score=metrics(yd,lm.predict_proba(x[dv])[:,1],g)['macro_nll'];trials.append({'C':c,'development_nll':score})
            if best is None or score<best[0]:best=(score,c,lm)
            if c==P['fixed_C_control']:fixed=lm
        predictions={role:best[2].predict_proba(x[m['role']==role])[:,1] for role in roles}
        if fixed is not None:
            predictions.update({'fixed_'+role:fixed.predict_proba(x[m['role']==role])[:,1] for role in roles})
        np.savez(dest/'predictions.npz',**predictions);joblib.dump({'scaler':sc,'head':best[2],'fixed_head':fixed},dest/'model.joblib')
        result={'name':name,'parameters':int(best[2].coef_.size+1),'C':best[1],'trials':trials,
          'development':metrics(yd,predictions['development'],g),'predictions_sha256':sha(dest/'predictions.npz')}
        results[name]=result;write(dest/'fit.json',result)
        print(json.dumps({'method':name,'C':best[1],'development_nll':best[0]}),flush=True)
    write(ROOT/'fit.json',results);return results

def lock():
    assert not (ROOT/'evaluate.json').exists()
    result=json.loads((ROOT/'fit.json').read_text())
    obj={'methods':list(result),'best_development':min(result,key=lambda k:result[k]['development']['macro_nll']),
      'prediction_hashes':{k:sha(ROOT/'fits'/k/'predictions.npz') for k in result},'comparisons':P['comparisons']}
    write(ROOT/'lock.json',obj);return obj

def bootstrap(delta,g):
    rng=np.random.default_rng(4671026);values=[delta[g==s] for s in sorted(set(g))];means=np.array([v.mean() for v in values])
    within=[np.mean([rng.choice(v,len(v)).mean() for v in values]) for _ in range(2000)]
    across=[rng.choice(means,len(means)).mean() for _ in range(2000)]
    return {'difference':float(means.mean()),'within_subject_ci95':np.quantile(within,[.025,.975]).tolist(),
     'subject_resampling_ci95':np.quantile(across,[.025,.975]).tolist()}

def evaluate():
    locked=json.loads((ROOT/'lock.json').read_text());m=metadata();pred={}
    for name in locked['methods']:
        path=ROOT/'fits'/name/'predictions.npz';assert sha(path)==locked['prediction_hashes'][name]
        with np.load(path) as f:pred[name]={k:f[k].copy() for k in f.files}
    out={'lock':locked,'metrics':{},'comparisons':{},'fixed_C_metrics':{},'fixed_C_comparisons':{}}
    for role in ['ood_test','id_test']:
        y=labels(role,m);g=m['subject'][m['role']==role];subsets={role:np.ones(len(y),dtype=bool)}
        if role=='ood_test':subsets['math_test']=np.isin(g,['mmlu:abstract_algebra','mmlu:college_mathematics','mmlu:high_school_statistics'])
        for subset,mask in subsets.items():
            for prefix,mkey,ckey in [('', 'metrics','comparisons'),('fixed_','fixed_C_metrics','fixed_C_comparisons')]:
                pp={k:v[prefix+role][mask] for k,v in pred.items() if prefix+role in v}
                out[mkey][subset]={k:metrics(y[mask],v,g[mask]) for k,v in pp.items()}
                out[ckey][subset]={a+'_minus_'+b:bootstrap(nll(y[mask],pp[a])-nll(y[mask],pp[b]),g[mask]) for a,b in P['comparisons'] if a in pp and b in pp}
    write(ROOT/'evaluate.json',out);return out

def run(stage):
    from threadpoolctl import threadpool_limits
    threadpool_limits(6)
    return {'fit':fit,'lock':lock,'evaluate':evaluate}[stage]()
