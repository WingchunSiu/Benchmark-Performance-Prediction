"""Orchestrate the fixed predictor-protocol experiment on a single GPU."""
import json
from pathlib import Path
import sys
import time
import modal
if not modal.is_local(): sys.path.insert(0,'/root/score_confirmation')
import runner

HERE=runner.HERE
app=modal.App('cs467-predictor-protocol')


def context():
    import study
    from core import read,sha,write
    runner.data.reload();study.check_lock()
    p=read(HERE/'reader_protocol.json');root=study.R;dest=root/p['subdirectory'];dest.mkdir(exist_ok=True)
    names=['reader_protocol.json','reader_core.py','reader_experiment.py','reader_training.py','reader_heads.py','core.py','fitting.py','alignment_core.py']
    hashes={n:sha(HERE/n) for n in names}
    if (dest/'registration.json').exists():
        assert read(dest/'registration.json')['code_sha256']==hashes
    else:
        write(dest/'registration.json',dict(registered_unix=time.time(),code_sha256=hashes,protocol=p,
              source_arrays_sha256=sha(root/'source_arrays.npz'),aligned_features_sha256=sha(root/'aligned_readout/query_features.npy'),
              original_outcomes_sha256=sha(root/'outcomes.npz'),original_results_sha256=sha(root/'results.json')))
        runner.data.commit()
    return root,dest,p


@app.function(image=runner.image,cpu=4,memory=16384,timeout=1800,volumes=runner.volumes,max_containers=1,scaledown_window=2,retries=0)
def prepare():
    import numpy as np
    from transformers import AutoTokenizer
    from reader_core import reader_text,POLICY
    from core import read,rows,sha,write
    import study
    root,dest,p=context()
    if (dest/'prepare.json').exists(): return read(dest/'prepare.json')
    source=np.load(root/'source_arrays.npz');records=rows(study.S/'records.jsonl')
    bodies=[records[i]['payload']['task']['text'] for i in source['original_indices']]
    prompts=rows(root/'prompts.jsonl');meta=read(root/'query_metadata.json');gpqa=iter(read(root/'gpqa_questions.json'))
    bodies += [next(gpqa)['messages'][0]['content'] if m['suite']=='gpqa_diamond' else prompt['text']
               for m,prompt in zip(meta,prompts)]
    chat_policy='model=Qwen3-1.7B; temperature=0; max_new_tokens=2048; thinking=false; input=single_user_chat; max_context=8192; stop=none'
    policies=[POLICY]*2183+[chat_policy if m['suite']=='gpqa_diamond' else POLICY for m in meta]
    texts=[reader_text(t,policy) for t,policy in zip(bodies,policies)]
    assert all('<solver_input>\n'+body+'\n</solver_input>' in text for body,text in zip(bodies,texts))
    tok=AutoTokenizer.from_pretrained(study.P['solver']['model'],revision=study.P['solver']['revision'])
    tokens=[tok(t,add_special_tokens=False)['input_ids'] for t in texts]
    assert len(tokens)==2820 and max(map(len,tokens))+4<=8192
    init_ids=tok(' success probability estimate result',add_special_tokens=False)['input_ids']
    assert len(init_ids)==4,init_ids
    (dest/'inputs.jsonl').write_text(''.join(json.dumps(dict(index=i,text=t,tokens=ids))+'\n' for i,(t,ids) in enumerate(zip(texts,tokens))))
    out=dict(source_n=2183,query_n=637,initial_token_ids=init_ids,token_range=[min(map(len,tokens)),max(map(len,tokens))],
             inputs_sha256=sha(dest/'inputs.jsonl'),full_content_preserved=True,query_outcomes_read=False)
    write(dest/'prepare.json',out);runner.data.commit();return out


@app.function(image=runner.image,cpu=8,memory=49152,gpu='A100-80GB',timeout=14400,volumes=runner.volumes,
              max_containers=1,single_use_containers=True,scaledown_window=2,retries=0)
def gpu(stage):
    root,dest,p=context()
    if stage=='readers':
        from reader_training import run
    else:
        from reader_heads import fit_predict as run
    return run(root,dest,p,runner.data.commit)


@app.function(image=runner.image,cpu=4,memory=16384,timeout=1800,volumes=runner.volumes,max_containers=1,scaledown_window=2,retries=0)
def evaluate():
    root,dest,p=context()
    from reader_heads import evaluate as run
    return run(root,dest,p,runner.data.commit)


@app.local_entrypoint()
def main(stage:str='pipeline'):
    for name in (['prepare','readers','heads','evaluate'] if stage=='pipeline' else [stage]):
        result=prepare.remote() if name=='prepare' else evaluate.remote() if name=='evaluate' else gpu.remote(name)
        (HERE/f'reader_{name}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(stage=name,complete=True,summary={k:result[k] for k in ['seconds','selection','checks'] if k in result})),flush=True)
