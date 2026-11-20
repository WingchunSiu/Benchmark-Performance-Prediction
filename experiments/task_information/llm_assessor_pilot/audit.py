"""Post-fit identity/score anchors and descriptive ranking uncertainty; no refit."""
import json
from pathlib import Path
import modal
app=modal.App('cs467-assessor-audit-20261114')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
image=modal.Image.debian_slim(python_version='3.11').pip_install('numpy==1.26.4','scipy==1.15.2','scikit-learn==1.6.1')
@app.function(image=image,cpu=4,memory=4096,volumes={'/runs':data},timeout=600,scaledown_window=5)
def audit():
    import hashlib
    import numpy as np
    from scipy.special import expit
    from sklearn.metrics import roc_auc_score
    data.reload();R=Path('/runs/cs467-strong-assessor-20261114-v1');S=Path('/runs/cs467-information-channels-20261113-v1')
    def read(p):return json.loads(p.read_text())
    def rows(p):return [json.loads(x) for x in p.open()]
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    lock_before=sha(R/'prediction_lock.json');rr=rows(S/'records.jsonl');ff=rows(S/'confirmation/records.jsonl');sel=read(R/'selection.json')
    checks={'selected_question_identity_alignment':all(rr[s['source_index']]['official']==ff[s['confirmation_index']]['official'] for s in sel),
            'selected_categories_align':all(ff[s['confirmation_index']]['official']['category']==s['subject'] for s in sel)}
    tables={}
    for cat in {r['official']['category'] for r in ff}:
        v=read(S/'confirmation/qwen17/labels'/f'{cat}.json');tables.update(zip(v['indices'],v['labels']))
    fresh=[i for i,r in enumerate(rr) if r['role']=='fresh'];yfull=np.array([tables[rr[i]['source_index']] for i in fresh]);catsfull=np.array([rr[i]['official']['category'] for i in fresh])
    z=np.load(S/'predictions.npz')['cached_linear'][fresh];p=expit(z);old=read(S/'evaluate.json')['suites']['fresh_all']['methods']['cached_linear']
    nll=float(np.mean([np.mean(np.logaddexp(0,z[catsfull==k])-yfull[catsfull==k]*z[catsfull==k]) for k in sorted(set(catsfull))]))
    mae=float(np.mean([100*abs((p[catsfull==k]-yfull[catsfull==k]).mean()) for k in sorted(set(catsfull))]))
    checks['full_660_old_nll_anchor']=abs(nll-old['nll'])<1e-10;checks['full_660_old_mae_anchor']=abs(mae-old['score_mae_pp'])<1e-10
    a=np.load(R/'evaluation_arrays.npz');y=a['labels'];cats=a['categories'];methods=['cached_linear','direct','history'];keys=sorted(set(cats))
    # Class-stratified resampling retains each subject's observed class counts.
    # It conditions on those counts; subjects with one success have weak coverage.
    rng=np.random.default_rng(467111402);draws=[];counts={}
    for k in keys:
        by=[np.flatnonzero((cats==k)&(y==c)) for c in [0,1]];assert all(len(ix)>0 for ix in by)
        counts[k]={'failures':len(by[0]),'successes':len(by[1])}
        draws.append(np.concatenate([rng.choice(ix,size=(2000,len(ix)),replace=True) for ix in by],axis=1))
    boot={name:np.zeros(2000) for name in methods}
    for name in methods:
        for d in draws:
            for b,ix in enumerate(d):boot[name][b]+=roc_auc_score(y[ix],a[name][ix])/len(keys)
    ranking={}
    e=read(R/'evaluate.json')
    for first,second in [('direct','cached_linear'),('history','cached_linear'),('history','direct')]:
        ranking[first+'_vs_'+second]={'change':e['methods'][first]['macro_auroc']-e['methods'][second]['macro_auroc'],
                                    'ci95':np.quantile(boot[first]-boot[second],[.025,.975]).tolist()}
    checks['prediction_lock_unchanged']=sha(R/'prediction_lock.json')==lock_before;assert all(checks.values())
    out={'checks':checks,'ranking_comparisons':ranking,'subject_class_counts':counts,
         'ranking_scope':'Post-fit descriptive paired bootstrap within subject and outcome class; fixed observed class counts, fixed API outputs. Some subjects have only one or two successes, so positive-class variation is poorly measured.',
         'overall_observed':float(y.mean()),'overall_predicted':{name:float(a[name].mean()) for name in methods}}
    (R/'audit.json').write_text(json.dumps(out,indent=2)+'\n');data.commit();return out
@app.local_entrypoint()
def main():
    out=audit.remote();(Path(__file__).parent/'audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
