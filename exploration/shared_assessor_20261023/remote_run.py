"""Durable deployed batch job: shared assessor, one H100 maximum, no endpoints."""
import json
from pathlib import Path
import modal

LOCAL=Path(__file__).resolve().parent
app=modal.App('cs467-shared-assessor-20261023-v2')
cache=modal.Volume.from_name('cs467-self-success-cache')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
base=(modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.6.0','transformers==4.51.3','numpy==2.2.6','safetensors==0.5.3','accelerate==1.6.0','huggingface-hub==0.30.2')
    .env({'HF_HOME':'/cache/hf','HF_HUB_DISABLE_XET':'1','TOKENIZERS_PARALLELISM':'false','PYTHONPATH':'/root/experiment',
          'OMP_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'6','MKL_NUM_THREADS':'6'}))
image=(base.pip_install('pandas==2.2.3','pyarrow==19.0.1','scikit-learn==1.6.1','scipy==1.15.2','joblib==1.4.2')
    .env({'EXPERIMENT_CODE_REVISION':'3'})
    .add_local_dir(LOCAL,'/root/experiment',ignore=['*.log','*.pyc','__pycache__','*.partial']))
mounts={'/cache':cache,'/runs':data}
def config():return json.loads(Path('/root/experiment/protocol.json').read_text())

@app.function(image=image,cpu=6,memory=16384,timeout=3600,retries=0,volumes=mounts)
def cpu_stage(stage):
    from assessor_core import prepare,fit,evaluate
    from scale_core import write_json,sha
    p=config();root=Path('/runs')/p['run_id'];data.reload()
    if stage=='prepare':
        try:result=prepare(root,p)
        except BaseException:data.commit();raise
        code=root/'code';code.mkdir(exist_ok=True)
        for name in ['remote_run.py','assessor_core.py','scale_core.py','DESIGN.md']:
            (code/name).write_bytes((Path('/root/experiment')/name).read_bytes())
        write_json(root/'code_manifest.json',{f.name:sha(f) for f in code.iterdir() if f.is_file()})
    elif stage=='fit':result=fit(root,p)
    elif stage=='evaluate':result=evaluate(root,p)
    else:raise ValueError(stage)
    data.commit();cache.commit();return result

@app.function(image=image,gpu='H100',cpu=8,memory=49152,timeout=1800,retries=0,
              max_containers=1,scaledown_window=5,volumes=mounts)
def gpu_stage(encoder):
    from assessor_core import extract
    p=config();data.reload();result=extract(Path('/runs')/p['run_id'],p,encoder);data.commit();cache.commit();return result

@app.function(image=image,cpu=1,memory=2048,timeout=7200,retries=0,volumes=mounts)
def orchestrate():
    import traceback
    from scale_core import write_json,utc
    p=config();root=Path('/runs')/p['run_id']
    def mark(phase,state='running',**kw):
        data.reload();root.mkdir(parents=True,exist_ok=True)
        obj={'utc':utc(),'phase':phase,'state':state,**kw};write_json(root/'status.json',obj);data.commit();print(json.dumps(obj),flush=True)
    try:
        mark('prepare');manifest=cpu_stage.remote('prepare');data.reload()
        if (root/'metrics.json').exists():mark('complete','completed');return json.loads((root/'metrics.json').read_text())
        mark('4b_features');gpu_stage.remote('4b')
        mark('8b_features');gpu_stage.remote('8b')
        mark('heads_fitting');cpu_stage.remote('fit')
        mark('evaluate');result=cpu_stage.remote('evaluate')
        mark('complete','completed',new_solver_generations=0);return result
    except BaseException as e:
        mark('failed','failed',error=str(e),traceback=traceback.format_exc());raise

@app.local_entrypoint()
def main(stage:str='status'):
    if stage=='status':
        p=json.loads((LOCAL/'protocol.json').read_text());b=p['run_id']+'/'
        result={}
        for n in ['status.json','manifest.json','features_4b.json','features_8b.json','fit.json','metrics.json']:
            try:result[n]=json.loads(b''.join(data.read_file(b+n)))
            except FileNotFoundError:pass
        (LOCAL/'status_metadata.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    else:raise ValueError(stage)
