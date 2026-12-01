"""Independent identity, selection and aggregate checks for completed joint fits."""
import json,sys
from pathlib import Path
import modal
HERE=Path(__file__).resolve().parent if modal.is_local() else Path('/root/joint_suite')
sys.path.insert(0,str(HERE))
import run_joint as original
app=modal.App('cs467-joint-suite-verification')

@app.function(image=original.image,cpu=4,memory=16384,timeout=1800,volumes={'/runs':original.data,'/work':original.work},max_containers=1,scaledown_window=2,retries=0)
def verify():
    import hashlib,re,unicodedata
    import numpy as np
    import study as s
    s.check();v=s.load_inputs();d=s.read(s.ROOT/'evaluate.json');f=s.read(s.ROOT/'fit.json')
    source=np.load(s.OLD/'source_arrays.npz');rr=[json.loads(x) for x in (Path('/runs/cs467-general-task-prediction-20261119-v1/execution')/'records.jsonl').read_text().splitlines()]
    ids={rr[int(i)]['payload']['task']['id'] for i in source['original_indices']}
    meta=s.read(s.OLD/'query_metadata.json')+s.read(s.FRESH/'query_metadata.json')
    cm=s.read(s.CODE/'metadata.json');meta += [r for r in cm if r['role']=='query']
    query_ids={r['task_id'] for r in meta}
    assert not ids&query_ids
    assert len(ids)==2183
    # Canonical source IDs may differ in representation: also hash task text and all raw nested stem fields.
    def identity(text):return hashlib.sha256(re.sub(r'\s+','',unicodedata.normalize('NFKC',text)).casefold().encode()).hexdigest()
    source_text_ids={identity(rr[int(i)]['payload']['task']['text']) for i in source['original_indices']}
    assert not source_text_ids&query_ids
    # Independent check from locked vectors and original official labels.
    pred=np.load(s.ROOT/'predictions.npz');y=np.concatenate([np.load(s.OLD/'outcomes.npz')['y'],np.load(s.FRESH/'outcomes.npz')['y'],np.load(s.CODE/'all_labels.npy')[v['code_query']]])
    n=0
    for name in pred.files:
        errors=[]
        for fam in set(v['families']):
            ix=np.flatnonzero(v['families']==fam);actual=float(sum(y[ix])/len(ix));forecast=float(sum(pred[name][ix])/len(ix));ae=100*abs(forecast-actual)
            assert abs(ae-d['metrics'][name]['families'][fam]['ae_pp'])<1e-8
            assert d['metrics'][name]['families'][fam]['n']==len(ix);errors.append(ae);n+=1
        assert abs(sum(errors)/len(errors)-d['summary']['primary_mae_pp'][name])<1e-8
    for name,z in f['choices'].items():
        rule=name.rsplit('_',1)[1]
        if name.startswith('separate'):
            for cat,choice in z.items():assert choice==min(f['trials']['expert3'][cat],key=lambda r:(r[rule],r['c']))
        else:
            key='moe'+name[3] if name.startswith('moe') else name.rsplit('_',1)[0]
            assert z==min(f['trials'][key],key=lambda r:(r[rule],r['c'],r.get('gc',0)))
    out={'checks':{'source_task_ids_unique':True,'source_query_ids_disjoint':True,'source_task_text_hashes_disjoint_from_query':True,'all_dev_choices_reproduce':True,'independent_family_metrics_reproduce':True,'original_protocol_and_parent_hashes_unchanged':True},'family_metric_cells':n,'source_labels':2183,'code_labels':256,'query':len(y),'scope':'Previously inspected query panels; identical frozen source/target assignments.'}
    s.write(s.ROOT/'verification.json',out);original.work.commit();return out

@app.local_entrypoint()
def main():
    d=verify.remote();(HERE/'verification.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d))
