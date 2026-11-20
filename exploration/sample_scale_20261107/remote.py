import json
from pathlib import Path
import modal

LOCAL=Path(__file__).resolve().parent if modal.is_local() else Path('/root/sample_scale')
app=modal.App('cs467-sample-scale-20261107')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
cache=modal.Volume.from_name('cs467-self-success-cache')
image=(modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.6.0','transformers==4.51.3','numpy==1.26.4','safetensors==0.5.3',
                 'accelerate==1.6.0','huggingface-hub==0.30.2','vllm==0.8.5',
                 'fastapi==0.115.12','starlette==0.46.2','datasets==3.5.0',
                 'pandas==2.2.3','pyarrow==19.0.1','scikit-learn==1.6.1','scipy==1.15.2','joblib==1.4.2')
    .env({'HF_HOME':'/cache/hf','HF_HUB_DISABLE_XET':'1','TOKENIZERS_PARALLELISM':'false',
          'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
          'VLLM_USE_V1':'0','VLLM_WORKER_MULTIPROC_METHOD':'spawn','DO_NOT_TRACK':'1'}))
if modal.is_local():image=image.add_local_dir(LOCAL,'/root/sample_scale',ignore=['*.log','__pycache__','figures'])

@app.function(image=image,cpu=4,memory=16384,timeout=3600,retries=0,max_containers=2,scaledown_window=5,volumes={'/runs':data,'/cache':cache})
def cpu(stage,solver=''):
    import sys
    sys.path.insert(0,'/root/sample_scale')
    from threadpoolctl import threadpool_limits
    import research
    data.reload()
    with threadpool_limits(limits=4):
        return research.fit(solver,data.commit) if stage=='fit' else getattr(research,stage)(data.commit)

@app.function(image=image,gpu='A100-80GB',cpu=8,memory=32768,timeout=10800,retries=0,max_containers=2,
              scaledown_window=5,volumes={'/runs':data,'/cache':cache})
def collect(solver):
    import sys
    sys.path.insert(0,'/root/sample_scale')
    import research
    data.reload();return research.collect(solver,data.commit)

@app.local_entrypoint()
def main(stage: str='pipeline'):
    if stage=='pipeline':
        result={'prepare':cpu.remote('prepare')}
        calls={s:collect.spawn(s) for s in ['qwen17','qwen8']}
        result['collection']={s:call.get() for s,call in calls.items()}
        calls={s:cpu.spawn('fit',s) for s in ['qwen17','qwen8']}
        result['fits']={s:call.get() for s,call in calls.items()}
        result['evaluation']=cpu.remote('evaluate');result['verification']=cpu.remote('verify')
        for name,value in result.items():(LOCAL/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'macro':result['evaluation']['macro'],'verification':result['verification']},indent=2))
    else:
        result=collect.remote(stage) if stage in ['qwen17','qwen8'] else cpu.remote(stage)
        (LOCAL/(stage+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps(result,indent=2,allow_nan=False))
