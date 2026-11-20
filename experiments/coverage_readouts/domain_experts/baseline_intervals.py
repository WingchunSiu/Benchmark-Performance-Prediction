"""Paired baseline contrasts on already frozen predictions; no model changes."""
import json
from pathlib import Path
import sys
import modal
if not modal.is_local():sys.path.insert(0,'/root/domain_experts')
from remote import image,data

LOCAL=Path(__file__).resolve().parent
app=modal.App('cs467-domain-experts-baseline-intervals-20261107')

@app.function(image=image,cpu=4,memory=8192,timeout=600,retries=0,scaledown_window=5,volumes={'/runs':data})
def analyze():
    import sys,time
    import numpy as np
    sys.path.insert(0,'/root/domain_experts')
    import research as r
    data.reload();r.initialize_io();c=r.config();root,_=r.roots()
    assert r.read(root/'verification.json')['all_passed']
    assert r.read(root/'manifest.json')['code_sha256']==r.code_hashes()
    rr=r.io.rows();cats=np.array([row['official']['category'] for row in rr])
    rng=np.random.default_rng(c['bootstrap_seed'])
    draws=np.concatenate([rng.choice(np.where(cats==cat)[0],size=(c['bootstrap_draws'],int((cats==cat).sum())),replace=True) for cat in c['categories']],axis=1)
    names=['global_constant','domain_constant','length','tfidf']
    points={k:[] for k in names};boots={k:[] for k in names}
    value={'scope':'Additional paired baseline uncertainty analysis after the primary experiment. Same frozen predictions, official labels and bootstrap convention; no new fit, selection or outcome.',
           'analyzed_unix':time.time(),'solvers':{},'macro':{}}
    ev=r.read(root/'evaluation.json')
    for solver in c['solvers']:
        dest=root/solver;lock=r.read(dest/'prediction_lock.json')
        assert r.sha(dest/'logits.npz')==lock['logits_sha256']
        y=r.new_labels(solver);zz=dict(np.load(dest/'logits.npz'))
        bb={name:r.bootstrap(y,zz[name],cats,draws,c['categories']) for name in ['pooled_linear']+names}
        mm=ev['solvers'][solver]['methods'];value['solvers'][solver]={}
        for name in names:
            dn=mm['pooled_linear']['nll']-mm[name]['nll'];dm=mm['pooled_linear']['score_mae_pp']-mm[name]['score_mae_pp']
            bn=bb['pooled_linear'][0]-bb[name][0];bm=bb['pooled_linear'][1]-bb[name][1]
            value['solvers'][solver][name]={'nll_change':dn,'nll_change_ci95':r.ci(bn),'score_mae_change_pp':dm,'score_mae_change_ci95_pp':r.ci(bm)}
            points[name].append((dn,dm));boots[name].append((bn,bm))
    for name in names:
        p=np.mean(points[name],axis=0)
        value['macro'][name]={'nll_change':float(p[0]),'nll_change_ci95':r.ci(np.mean([v[0] for v in boots[name]],axis=0)),
                              'score_mae_change_pp':float(p[1]),'score_mae_change_ci95_pp':r.ci(np.mean([v[1] for v in boots[name]],axis=0))}
    r.write(root/'baseline_intervals.json',value);data.commit();return value

@app.local_entrypoint()
def main():
    result=analyze.remote();(LOCAL/'baseline_intervals.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['macro'],indent=2))
