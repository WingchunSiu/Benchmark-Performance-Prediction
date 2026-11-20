"""Read-only metric replay and conditional bootstrap for frozen predictions."""
import json
from pathlib import Path
import modal
if not modal.is_local():
    import sys
    sys.path.insert(0,'/root/behavior')
import remote
app=modal.App('cs467-behavior-audit-20261119')

@app.function(image=remote.image,cpu=4,memory=16384,timeout=3600,max_containers=1,
              volumes=remote.volumes,retries=0,scaledown_window=5)
def run():
    import numpy as np
    from sklearn.metrics import roc_auc_score
    import research as r
    remote.data.reload();r.check();R=r.root();F=R/'followup'
    m=r.read(F/'manifest.json');l=r.read(F/'lock.json');a=r.read(F/'evaluation.json');e=r.read(R/'evaluation.json')
    checks={'followup_code_unchanged':r.sha('/root/behavior/followup.py')==m['code_sha256'],
            'followup_protocol_unchanged':r.sha('/root/behavior/followup_protocol.json')==m['protocol_sha256'],
            'original_results_unchanged':r.sha(R/'evaluation.json')==m['parent_evaluation_sha256'],
            'followup_prediction_hash':r.sha(F/'predictions.npz')==l['prediction_sha256'],
            'followup_fit_excludes_query':l['query_labels_read'] is False}
    pred={}
    for p in r.prediction_files()+[F/'predictions.npz']:
        for k,v in np.load(p).items():assert k not in pred;pred[k]=v
    y,_=r.labels(False);ss=r.splits();allmetrics={**e['metrics'],**a['metrics']}
    mismatches=[]
    for name,pp in pred.items():
        b=name.split('__')[0];v=r.metric(y[ss[b]['query']],pp);expected=allmetrics[name]
        for k in ['nll','auroc','brier','score_error_pp']:
            if abs(v[k]-expected[k])>=1e-12:mismatches.append({'name':name,'metric':k,'replayed':v[k],'saved':expected[k]})
    # Some TabICL arrays are FP32. NumPy log kernels can differ at ~1e-9 across CPU hosts.
    # Preserve stored outputs and check against one FP32 epsilon rather than bitwise scalar equality.
    maximum=max([abs(v['replayed']-v['saved']) for v in mismatches]+[0.])
    assert maximum<1e-7,mismatches[:10]
    checks['all_714_prediction_metrics_reproduced']=len(pred)==714
    confidence={}
    for b in r.cfg()['benchmarks']:
        yy=y[ss[b]['query']];rng=np.random.default_rng(467111903)
        draws=rng.integers(0,len(yy),size=(2000,len(yy)))
        targets=[(128,'target',m) for m in ['word_tfidf','char_tfidf','constraint_binary_and','constraint_diagnostic','text_linear','solver_linear','text_lora','tabicl']]
        targets+=[(0,'cross','char_tfidf')]
        for n,sc,method in targets:
            name=r.key(b,467,n,sc,method);p=pred[name];base=pred[r.key(b,467,n,sc,'rate')]
            pp=np.clip(p,1e-6,1-1e-6);bb=np.clip(base,1e-6,1-1e-6)
            d=(-yy*np.log(pp)-(1-yy)*np.log1p(-pp))-(-yy*np.log(bb)-(1-yy)*np.log1p(-bb))
            auc=[roc_auc_score(yy[ii],p[ii]) for ii in draws if len(set(yy[ii]))==2]
            confidence[name]={'nll_delta_vs_rate':float(d.mean()),'nll_delta_ci95':np.quantile(d[draws].mean(1),[.025,.975]).tolist(),
                              'auroc':float(roc_auc_score(yy,p)),'auroc_ci95':np.quantile(auc,[.025,.975]).tolist()}
    assert all(checks.values()),checks
    out={'checks':checks,'confidence':confidence,'metric_replay_tolerance':1e-7,
         'maximum_absolute_metric_replay_difference':maximum,
         'scope':'Post-fit descriptive question bootstrap, fixed support/model, seed 467; all methods retained. '
                 'At n128 every support order contains the same identities. Statistical fits are order-invariant; '
                 'the three order averages do not provide three independent 128-label samples.',
         'summary':{'all_passed':True,'prediction_vectors_replayed':len(pred),'conditional_intervals':len(confidence)}}
    r.write(R/'audit.json',out);remote.data.commit();return out

@app.local_entrypoint()
def main():
    v=run.remote();(remote.LOCAL/'audit.json').write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    print(json.dumps(v['summary']),flush=True)
