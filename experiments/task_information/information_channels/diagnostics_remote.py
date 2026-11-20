"""Read-only post-fit mechanism/error summaries. Never select/refit a method."""
import json
from pathlib import Path
import modal
import sys
if not modal.is_local():sys.path.insert(0,'/root/channels')
import remote

app=modal.App('cs467-channel-diagnostics-20261113')
@app.function(image=remote.image,cpu=8,memory=24576,timeout=1800,retries=0,
              volumes=remote.volumes,scaledown_window=5)
def analyze():
    import sys,time
    sys.path.insert(0,'/root/channels')
    import numpy as np
    import torch
    from scipy.special import expit
    from scipy.stats import spearmanr
    import research as r
    from readers import Reader
    torch.set_num_threads(4);remote.data.reload();R=r.root();r.check()
    lock=r.read(R/'prediction_lock.json');before=r.sha(R/'predictions.npz')
    assert before==lock['predictions_sha256']
    rr=r.rows(R/'records.jsonl');role,cats,_=r.masks(rr);p=dict(np.load(R/'predictions.npz'));y=r.all_labels(rr)
    fit=r.read(R/'fit_readers.json');tokens=np.load(R/'tokens.npy',mmap_mode='r');meta=np.load(R/'token_meta.npy')
    offsets=np.load(R/'token_offsets.npy');stat=np.load(R/'token_transform.npz');attention={}
    for seed in r.cfg()['reader']['seeds']:
        wd=fit['selected']['attention']['weight_decay'];model=Reader().eval()
        model.load_state_dict(torch.load(R/'reader_fits'/f'attention_wd{wd}_seed{seed}'/'state.pt',weights_only=True,map_location='cpu'))
        values=[]
        with torch.inference_mode():
            for i in np.flatnonzero(role=='dev'):
                start,end=offsets[i:i+2];raw=(np.asarray(tokens[start:end],dtype=np.float32)-stat['mean'])/stat['scale']
                raw=np.column_stack([raw,meta[start:end].astype(np.float32)])
                hidden=model.project(torch.from_numpy(raw));w=((hidden*model.query).sum(-1)/(hidden.shape[-1]**.5)).softmax(0).numpy()
                n=len(w);entropy=float(-(w*np.log(np.maximum(w,1e-30))).sum())
                values.append({'entropy_fraction':entropy/np.log(n),'effective_token_fraction':float(np.exp(entropy)/n),
                               'max_to_uniform':float(w.max()*n),'question_mass':float((w*meta[start:end,1]).sum()),
                               'options_mass':float((w*meta[start:end,2]).sum()),'cue_mass':float((w*meta[start:end,3]).sum()),
                               'uniform_cue_mass':float(meta[start:end,3].mean())})
        attention[str(seed)]={'selected_epoch':fit['selected']['attention']['seeds'][r.cfg()['reader']['seeds'].index(seed)]['selected_epoch'],
                              'query_norm':float(model.query.norm()),'n_dev':len(values),
                              'means':{k:float(np.mean([v[k] for v in values])) for k in values[0]},
                              'effective_token_fraction_quantiles':np.quantile([v['effective_token_fraction'] for v in values],[0,.25,.5,.75,1]).tolist()}
    fresh=role=='fresh';methods=['cached_linear','semantic_linear','hybrid_linear','last_reader','mean_reader','attention_reader']
    errors={}
    for method in methods:
        q=expit(p[method][fresh]);yy=y[fresh];cc=cats[fresh]
        errors[method]={'mean_probability_on_success':float(q[yy==1].mean()),'mean_probability_on_failure':float(q[yy==0].mean()),
                        'high_probability_failures':int(((q>=.8)&(yy==0)).sum()),'high_probability_questions':int((q>=.8).sum()),
                        'low_probability_successes':int(((q<=.2)&(yy==1)).sum()),'low_probability_questions':int((q<=.2).sum()),
                        'mean_probability_shift_from_baseline':float((q-expit(p['cached_linear'][fresh])).mean()),
                        'spearman_with_baseline':float(spearmanr(q,expit(p['cached_linear'][fresh])).statistic)}
    out={'scope':'Post-fit descriptive diagnostics; dev attention, fresh prediction errors; no fitting or selection.',
         'attention_dev':attention,'fresh_errors':errors,'predictions_sha256_before':before,'predictions_sha256_after':r.sha(R/'predictions.npz')}
    assert out['predictions_sha256_before']==out['predictions_sha256_after']
    r.write(R/'diagnostics.json',out);remote.data.commit();return out

@app.local_entrypoint()
def main():
    value=analyze.remote();p=Path(__file__).parent/'diagnostics.json'
    p.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');print(json.dumps(value,indent=2))
