"""Post-hoc targeted diagnostic: 100 destination labels, one intercept only."""
import json
from pathlib import Path
import modal
LOCAL=Path(__file__).resolve().parent
app=modal.App('cs467-single-model-offset-20261024')
volume=modal.Volume.from_name('cs467-public-outcomes-20261023')
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('numpy==2.2.6','scipy==1.15.2','scikit-learn==1.6.1','joblib==1.4.2')
       .env({'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4'})
       .add_local_dir(LOCAL,'/root/experiment',ignore=['*.log','__pycache__']))

@app.function(image=image,cpu=4,memory=8192,timeout=600,retries=0,volumes={'/runs':volume})
def offset_diagnostic():
    import sys
    sys.path.insert(0,'/root/experiment')
    import joblib
    import numpy as np
    from scipy.special import expit,logit
    from scipy.optimize import brentq
    from experiment import metric,paired,loss,sha
    volume.reload()
    root=Path('/runs/cs467-single-model-transfer-20261024-v1')
    base=Path('/runs/cs467-public-outcomes-qwen3-20261023-v1')
    if (root/'offset_results.json').exists():return json.loads((root/'offset_results.json').read_text())
    protocol={'status':'Post-hoc diagnostic motivated by transfer overprediction; original zero-destination-label experiment unchanged',
              'fit':'Sample 100 destination validation rows without replacement; fit ONLY additive logit intercept to existing source-trained feature head',
              'repeats':'20 prespecified seeds 4671124 through 4671143; report all and median/range, never select best',
              'evaluation':'Same untouched test predictions; destination training/test labels not used to fit intercept',
              'interpretation':'Uses 100 labeled destination questions; this is adaptation, not zero-label generalization'}
    (root/'offset_protocol.json').write_text(json.dumps(protocol,indent=2))
    volume.commit()
    with np.load(root/'split.npz') as a: ids=a['ids'];split=a['split'];domain=a['domain']
    with np.load(base/'features_fit.npz') as a:
        assert np.array_equal(ids,a['ids']);h=a['h']
    ys={r['index']:r['rate'] for s in ['train','validation'] for r in json.loads((base/f'labels_{s}.json').read_text())['rows']}
    y=np.array([ys[int(i)] for i in ids])
    models=joblib.load(root/'transfer_heads.joblib')
    with np.load(root/'transfer_predictions.npz') as a: pred={k:a[k].copy() for k in a.files}
    results={'protocol':protocol,'directions':{}}
    for source,dest in [('mmlu','triviaqa'),('triviaqa','mmlu')]:
        model=models[source+'_features'];va=(domain==dest)&(split=='validation')
        zv=model['head'].decision_function(model['transform'].transform(h[va]));yv=y[va]
        te=pred['domain']==dest;yt=pred['y'][te];original=pred[source+'_features'][te]
        zt=logit(np.clip(original,1e-7,1-1e-7)); trials=[];saved={}
        for seed in range(4671124,4671144):
            idx=np.random.default_rng(seed).choice(len(yv),100,replace=False)
            b=brentq(lambda v: expit(zv[idx]+v).mean()-yv[idx].mean(),-30,30)
            q=expit(zt+b);m=metric(yt,q)
            assert abs(m['auroc']-metric(yt,original)['auroc'])<1e-12
            trials.append({'seed':seed,'offset':float(b),'metrics':m,'minus_original_nll':float((loss(yt,q)-loss(yt,original)).mean())})
            saved[str(seed)]=q
        results['directions'][source+'_to_'+dest]={
            'before':metric(yt,original),'trials':trials,
            'after_nll_median':float(np.median([t['metrics']['nll'] for t in trials])),
            'after_nll_min_max':[float(f([t['metrics']['nll'] for t in trials])) for f in [min,max]],
            'after_probability_bias_median':float(np.median([t['metrics']['probability_bias'] for t in trials])),
            'trials_improved':sum(t['minus_original_nll']<0 for t in trials)}
        np.savez_compressed(root/f'offset_{source}_to_{dest}.npz',**saved)
    (root/'offset_results.json').write_text(json.dumps(results,indent=2)+'\n')
    (root/'code/offset_followup.py').write_bytes(Path('/root/experiment/offset_followup.py').read_bytes())
    (root/'offset_code_sha256.json').write_text(json.dumps({'offset_followup.py':sha(root/'code/offset_followup.py')},indent=2))
    volume.commit()
    return results

@app.local_entrypoint()
def main():
    r=offset_diagnostic.remote()
    (LOCAL/'offset_results.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:{n:v for n,v in d.items() if n not in ['trials','before']} for k,d in r['directions'].items()},indent=2))
