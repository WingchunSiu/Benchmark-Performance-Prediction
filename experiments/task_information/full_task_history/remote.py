"""Read-only design preflight. This entry point cannot launch model training."""
import json
from pathlib import Path
import modal

LOCAL=Path(__file__).resolve().parent if modal.is_local() else Path('/root/task_prediction')
app=modal.App('cs467-general-task-preflight-20261119')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
image=modal.Image.debian_slim(python_version='3.11')
if modal.is_local():image=image.add_local_dir(LOCAL,'/root/task_prediction',ignore=['*.log','__pycache__'])

@app.function(image=image,cpu=2,memory=8192,timeout=900,max_containers=1,
              volumes={'/runs':data},retries=0,scaledown_window=5)
def schema():
    roots=['cs467-smaller-solver-20261106-v1','cs467-evaluation-20261106-v1',
           'cs467-sample-scale-20261107-v1','cs467-information-channels-20261113-v1',
           'cs467-instruction-transfer-20261118-v1','cs467-behavior-methods-20261119-v1']
    out={}
    for name in roots:
        p=Path('/runs')/name;v={'exists':p.exists(),'files':sorted(str(x.relative_to(p)) for x in p.glob('*') if x.is_file())}
        for fn in ['records.jsonl','prompts.jsonl','qwen17/prompts.jsonl']:
            if (p/fn).exists():
                with (p/fn).open() as f:r=json.loads(next(f))
                v[fn]={'keys':list(r),'nested_keys':{k:list(x) for k,x in r.items() if isinstance(x,dict)}}
        out[name]=v
    return out

@app.function(image=image,cpu=2,memory=8192,timeout=900,max_containers=1,
              volumes={'/runs':data},retries=0,scaledown_window=5)
def preflight():
    import sys
    sys.path.insert(0,'/root/task_prediction')
    import inventory
    return inventory.run()

@app.local_entrypoint()
def main(stage: str='preflight'):
    result=schema.remote() if stage=='schema' else preflight.remote()
    (LOCAL/(stage+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)
