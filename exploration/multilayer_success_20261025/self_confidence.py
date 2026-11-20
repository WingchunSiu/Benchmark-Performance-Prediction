import json
import re
import time
from pathlib import Path
import numpy as np
from experiment import P,ROOT,SOURCE,CODE,write,sha,metadata,labels,metric,nll,bootstrap

def parse(text):
    match=re.fullmatch(r'\s*(\d{1,3}(?:\.\d+)?)\s*%?\s*',text)
    if not match:return None
    value=float(match.group(1));return value/100 if 0<=value<=100 else None

def collect(commit):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    policy=json.loads((CODE/'self_protocol.json').read_text())
    for name in ['self_protocol.json','self_confidence.py']:(ROOT/name).write_bytes((CODE/name).read_bytes())
    if (ROOT/'self_report.json').exists():return json.loads((ROOT/'self_report.json').read_text())
    m=metadata();spec=P['model']
    with (Path('/runs')/P['records_run']/'records.jsonl').open() as f:
        records={r['index']:r for r in (json.loads(line) for line in f)}
    tok=AutoTokenizer.from_pretrained(spec['id'],revision=spec['revision']);tok.padding_side='left'
    prompts=[]
    for i in m['ids']:
        message=policy['prompt_prefix']+records[int(i)]['problem']+policy['prompt_suffix']
        prompts.append(tok.apply_chat_template([{'role':'user','content':message}],tokenize=False,add_generation_prompt=True,enable_thinking=False))
    tokens=[tok.encode(s,add_special_tokens=False) for s in prompts]
    assert max(map(len,tokens))<=2304
    model=AutoModelForCausalLM.from_pretrained(spec['id'],revision=spec['revision'],torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    done={};raw=ROOT/'self_reports.jsonl'
    if raw.exists():
        with raw.open() as f:done={r['position']:r for r in (json.loads(line) for line in f)}
    pilot=np.flatnonzero(m['role']=='train')[:32].tolist()
    def generate(indices):
        width=max(len(tokens[i]) for i in indices)
        ids=torch.full((len(indices),width),tok.pad_token_id,device='cuda',dtype=torch.long);mask=torch.zeros_like(ids)
        for j,i in enumerate(indices):
            ids[j,-len(tokens[i]):]=torch.tensor(tokens[i],device='cuda');mask[j,-len(tokens[i]):]=1
        with torch.inference_mode():out=model.generate(input_ids=ids,attention_mask=mask,do_sample=False,max_new_tokens=8,use_cache=True,
                                                      pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
        text=tok.batch_decode(out[:,width:],skip_special_tokens=True)
        rows=[{'position':int(i),'id':int(m['ids'][i]),'text':s,'probability':parse(s)} for i,s in zip(indices,text)]
        with raw.open('a') as f:
            for row in rows:f.write(json.dumps(row)+'\n');done[row['position']]=row
        return rows
    started=time.monotonic()
    missing=[i for i in pilot if i not in done]
    if missing:generate(missing)
    pilot_valid=sum(done[i]['probability'] is not None for i in pilot)/len(pilot)
    write(ROOT/'self_pilot.json',{'n':len(pilot),'parse_fraction':pilot_valid})
    commit();assert pilot_valid>=.9,{'pilot_parse_fraction':pilot_valid}
    order=sorted([i for i in range(len(tokens)) if i not in done],key=lambda i:len(tokens[i]))
    for start in range(0,len(order),32):
        generate(order[start:start+32])
        if start%1024==0:
            print(json.dumps({'self_reports':len(done),'total':len(tokens),'seconds':time.monotonic()-started}),flush=True)
            commit()
    reports=np.array([np.nan if done[i]['probability'] is None else done[i]['probability'] for i in range(len(tokens))])
    np.savez(ROOT/'self_reports.npz',ids=m['ids'],p=reports)
    summary={'n':len(reports),'valid':int(np.isfinite(reports).sum()),'missing':int(np.isnan(reports).sum()),
             'pilot_parse_fraction':pilot_valid,'seconds':time.monotonic()-started,'gpu':torch.cuda.get_device_name(),
             'role_summary':{role:{'n':int((m['role']==role).sum()),'valid_fraction':float(np.isfinite(reports[m['role']==role]).mean()),
                                   'mean_valid_report':float(np.nanmean(reports[m['role']==role]))} for role in P['roles']},
             'reports_sha256':sha(ROOT/'self_reports.npz'),'protocol_sha256':sha(ROOT/'self_protocol.json')}
    write(ROOT/'self_report.json',summary);return summary

def compare():
    from scipy.optimize import minimize
    from scipy.special import logit,expit
    m=metadata()
    with np.load(ROOT/'self_reports.npz') as f:
        assert np.array_equal(m['ids'],f['ids']);raw=f['p'].copy()
    valid=raw[np.isfinite(raw)]
    values,counts=np.unique(valid,return_counts=True)
    distribution={'mean':float(valid.mean()),'std':float(valid.std()),
                  'counts':{str(float(v)):int(c) for v,c in zip(values,counts)}}
    yt=labels('train',m);raw=np.where(np.isfinite(raw),raw,float(yt.mean()))
    z=logit(np.clip(raw,.005,.995));tr=m['role']=='train'
    def objective(ab):
        a,b=ab;v=a+b*z[tr]
        loss=np.mean(np.logaddexp(0,v)-yt*v)+.0001*(b-1)**2
        error=expit(v)-yt
        grad=np.array([error.mean(),np.mean(error*z[tr])+.0002*(b-1)])
        return loss,grad
    fit=minimize(objective,[0.,1.],jac=True,method='L-BFGS-B',bounds=[(-10,10),(0,10)],options={'ftol':1e-12,'gtol':1e-8})
    assert fit.success,fit.message
    calibrated=expit(fit.x[0]+fit.x[1]*z)
    np.savez(ROOT/'self_predictions_locked.npz',ids=m['ids'],raw=raw,calibrated=calibrated)
    locked={'prediction_sha256':sha(ROOT/'self_predictions_locked.npz'),'calibration':fit.x.tolist(),
            'calibration_training_n':len(yt),'missing_fallback':float(yt.mean()),'representation_candidate':'layer24'}
    write(ROOT/'self_comparison_lock.json',locked)
    with np.load(ROOT/'fits/layer24/predictions.npz') as f:head={k:f[k].copy() for k in f.files}
    out={'lock':locked,'self_report':json.loads((ROOT/'self_report.json').read_text()),
         'verbal_probability_distribution':distribution,'metrics':{},'comparisons':{}}
    for role in ['development','id_validation','ood_test','id_test']:
        y=labels(role,m);g=m['subject'][m['role']==role]
        methods={'self_raw':raw[m['role']==role],'self_calibrated':calibrated[m['role']==role],'layer24':head[role]}
        subsets={role:np.ones(len(y),dtype=bool)}
        if role=='ood_test':subsets['math_test']=np.isin(g,['mmlu:abstract_algebra','mmlu:college_mathematics','mmlu:high_school_statistics'])
        for name,mask in subsets.items():
            out['metrics'][name]={k:metric(y[mask],v[mask],g[mask]) for k,v in methods.items()}
            if role in ['ood_test','id_test']:
                out['comparisons'][name]={k:bootstrap(nll(y[mask],methods['layer24'][mask])-nll(y[mask],methods[k][mask]),g[mask]) for k in ['self_raw','self_calibrated']}
                out.setdefault('calibration_bins',{})[name]={}
                for k,v in methods.items():
                    pp=v[mask];yy=y[mask];binned=[]
                    for lo,hi in [(0,.5),(.5,.7),(.7,.9),(.9,1.000001)]:
                        select=(pp>=lo)&(pp<hi)
                        if select.any():binned.append({'interval':[lo,min(hi,1)],'n':int(select.sum()),'predicted':float(pp[select].mean()),'observed':float(yy[select].mean())})
                    out['calibration_bins'][name][k]=binned
    write(ROOT/'compare_self.json',out);return out
