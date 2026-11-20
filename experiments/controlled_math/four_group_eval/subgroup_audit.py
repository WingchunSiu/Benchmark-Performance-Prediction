"""Predefined topic/subject summaries of the fixed predictions. No model fitting."""
def run(commit):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from experiment import ROOT,rows,read,write,sha
    rr=rows(); lock=read(ROOT/'prediction_lock.json')
    assert sha(ROOT/'predictions.npz')==lock['predictions_sha256']
    assert sha(ROOT/'records.jsonl')==lock['records_sha256']
    grades={g['index']:g for g in read(ROOT/'fresh_grades.json')}
    forecasts=dict(np.load(ROOT/'predictions.npz'))
    groups=sorted({(r['group'],r['topic']) for r in rr}); result={}
    rng=np.random.default_rng(46711065)
    for group,topic in groups:
        indices=[r['index'] for r in rr if (r['group'],r['topic'])==(group,topic)]
        y=np.array([grades[i]['successes']/grades[i]['n'] for i in indices])
        draws=rng.integers(0,len(indices),size=(2000,len(indices))); methods={}
        for name,raw in forecasts.items():
            p=raw[indices]; bounded=np.clip(p,.005,.995); error=p-y
            auc=float(roc_auc_score(np.r_[np.ones(len(y)),np.zeros(len(y))],np.r_[p,p],sample_weight=np.r_[y,1-y])) if 0<y.mean()<1 else None
            methods[name]={'predicted':float(p.mean()),'forecast_error':float(error.mean()),
              'forecast_error_ci95':np.quantile(error[draws].mean(axis=1),[.025,.975]).tolist(),
              'nll':float(np.mean(-y*np.log(bounded)-(1-y)*np.log1p(-bounded))),
              'brier':float(np.mean(bounded*bounded-2*bounded*y+y)),'auroc':auc}
        result[group+'|'+topic]={'group':group,'topic':topic,'questions':len(indices),
          'answers':sum(grades[i]['n'] for i in indices),'failures':sum(grades[i]['n']-grades[i]['successes'] for i in indices),
          'observed':float(y.mean()),'methods':methods}
    out={'subgroups':result,'scope':'Predefined metadata groups. Descriptive, pointwise intervals; not independent confirmations or causal effects.',
      'records_sha256':lock['records_sha256'],'predictions_sha256':lock['predictions_sha256'],'analysis_code_sha256':sha(__file__)}
    write(ROOT/'subgroup_audit.json',out); commit(); return out
