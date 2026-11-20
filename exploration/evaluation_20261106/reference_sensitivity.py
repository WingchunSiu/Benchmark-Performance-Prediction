"""Post-hoc source-context sensitivity. Preserve the primary official-label result."""
def run(commit):
    from pathlib import Path
    import numpy as np
    from experiment import ROOT,CODE,rows,read,write,sha
    flags=read(CODE/'reference_flags.json'); lock=read(ROOT/'prediction_lock.json')
    assert flags['records_sha256']==lock['records_sha256']==sha(ROOT/'records.jsonl')
    assert sha(ROOT/'predictions.npz')==lock['predictions_sha256']
    rr=rows(); flagged={r['index'] for r in flags['flags']}
    for f in flags['flags']: assert (rr[f['index']]['group'],rr[f['index']]['topic'])==(f['group'],f['topic'])
    grades={g['index']:g for g in read(ROOT/'fresh_grades.json')}; pred=dict(np.load(ROOT/'predictions.npz'))
    result={}
    for group in sorted({r['group'] for r in rr}):
        result[group]={}
        for setting in ['primary_all','sensitivity_excluding_flags']:
            ii=[r['index'] for r in rr if r['group']==group and (setting=='primary_all' or r['index'] not in flagged)]
            y=np.array([grades[i]['successes']/grades[i]['n'] for i in ii]); methods={}
            for name,raw in pred.items():
                p=raw[ii]; bounded=np.clip(p,.005,.995)
                methods[name]={'predicted':float(p.mean()),'forecast_error':float(np.mean(p-y)),
                  'nll':float(np.mean(-y*np.log(bounded)-(1-y)*np.log1p(-bounded)))}
            result[group][setting]={'questions':len(ii),'observed':float(y.mean()),'methods':methods}
    out={'flags':flags,'results':result,'primary_evaluation_sha256':sha(ROOT/'evaluate.json'),
      'scope':'Post-hoc sensitivity only. Every remaining question receives equal weight within its group; MMLU subject counts therefore become 49/50 for the affected subject. Official labels are not changed.',
      'analysis_code_sha256':sha(__file__)}
    (ROOT/'code'/'reference_sensitivity.py').write_bytes(Path(__file__).read_bytes())
    write(ROOT/'reference_flags.json',flags); write(ROOT/'reference_sensitivity.json',out); commit(); return out
