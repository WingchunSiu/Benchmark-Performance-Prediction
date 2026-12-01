"""Finalize retained official0.3.1 results, then resume the frozen comparison."""
import json
from pathlib import Path
import sys
import time
import modal

HERE=Path(__file__).resolve().parent if modal.is_local() else Path('/root/score_confirmation/code_transfer')
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE))
import run_code as original
app=modal.App('cs467-code-transfer-aggregation-resume')


@app.function(image=original.image,cpu=4,memory=16384,timeout=1800,volumes={'/work':original.work},
              max_containers=1,scaledown_window=2,retries=0)
def finalize_grade():
    original.work.reload();sys.path.insert(0,'/root/score_confirmation/code_transfer')
    import code_study as s
    from core import read,write,sha
    import numpy as np
    root=s.R;s.check(parents=False);start=time.monotonic()
    amendment=read(HERE/'implementation_amendment.json')
    assert sha(HERE/'code_study.py')==amendment['original_code_study_sha256']
    files={str(HERE/n):sha(HERE/n) for n in ['resume_code.py','implementation_amendment.json']}
    retained={n:sha(root/n) for n in ['answers.jsonl','crux_official_results.json','mbpp_official_results.json','mbpp_samples_eval_results.json']}
    registration=root/'aggregation_amendment.json'
    if registration.exists():
        old=read(registration);assert old['code_sha256']==files and old['retained_sha256']==retained
    else:
        write(registration,dict(registered_unix=time.time(),code_sha256=files,retained_sha256=retained,amendment=amendment))
        dest=root/'aggregation_amendment';dest.mkdir(exist_ok=True)
        for n in ['resume_code.py','implementation_amendment.json']:(dest/n).write_bytes((HERE/n).read_bytes())
        original.work.commit()
    if (root/'grade.json').exists():return read(root/'grade.json')
    cr=read(root/'crux_official_results.json');mr=read(root/'mbpp_official_results.json');meta=read(root/'metadata.json')
    assert sha(root/'answers.jsonl')==read(root/'generate.json')['answers_sha256']
    assert 'pass_at_k' not in mr and len(cr['raw_scored_generations'])==800 and len(mr['eval'])==378
    crlabels={k:int(v[0]) for k,v in cr['raw_scored_generations'].items()}
    assert all(len(v)==1 for v in mr['eval'].values())
    mlabels={k:int(v[0]['base_status']==v[0]['plus_status']=='pass') for k,v in mr['eval'].items()}
    y=np.array([crlabels[m['native_id']] if m['suite']=='cruxeval_output' else mlabels[m['native_id']] for m in meta])
    assert len(y)==1178 and np.isin(y,[0,1]).all() and abs(cr['pass_at_1']/100-y[:800].mean())<1e-12
    np.save(root/'all_labels.npy',y)
    support={str(i):int(y[i]) for i,m in enumerate(meta) if m['role'] in ['train','dev']};assert len(support)==256
    write(root/'support_labels.json',support)
    assert all(sha(root/n)==h for n,h in retained.items())
    result=dict(completed_unix=time.time(),seconds=None,aggregation_seconds=time.monotonic()-start,
        timing_note='Original grading timer did not return after post-grading schema exception; execution duration not reconstructed.',
        graded_count=len(y),support_count=len(support),labels_sha256=sha(root/'all_labels.npy'),support_sha256=sha(root/'support_labels.json'),
        official_result_sha256={n:sha(root/n) for n in ['crux_official_results.json','mbpp_official_results.json']},
        original_graders_full_populations=True,isolated_work_volume_only=True,original_scores_retained=True,
        aggregation_amendment_sha256=sha(registration),new_grader_executions=0)
    write(root/'grade.json',result);original.work.commit();return result


@app.function(image=original.image,cpu=4,memory=16384,timeout=3600,volumes=original.volumes,
              max_containers=1,scaledown_window=2,retries=0)
def finish(stage):
    original.runner.data.reload();original.work.reload();return original.invoke(stage)


@app.local_entrypoint()
def main():
    for name in ['grade','fit_code','evaluate']:
        r=finalize_grade.remote() if name=='grade' else finish.remote(name)
        (HERE/f'{name}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(stage=name,complete=True,summary={k:r[k] for k in ['seconds','checks','conclusion'] if k in r})),flush=True)
