import json
from pathlib import Path
import modal

LOCAL=Path(__file__).resolve().parent if modal.is_local() else Path('/root/behavior')
app=modal.App('cs467-behavior-methods-20261119')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
cache=modal.Volume.from_name('cs467-self-success-cache')
image=(modal.Image.debian_slim(python_version='3.11')
 .pip_install('torch==2.6.0','transformers==4.51.3','numpy==1.26.4','safetensors==0.5.3',
              'accelerate==1.6.0','huggingface-hub==0.30.2','scikit-learn==1.6.1',
              'scipy==1.15.2','joblib==1.4.2','peft==0.15.2','tabicl==2.2.0')
 .env({'HF_HOME':'/cache/hf','HF_HUB_DISABLE_XET':'1','TOKENIZERS_PARALLELISM':'false',
       'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4',
       'DO_NOT_TRACK':'1'}))
if modal.is_local():image=image.add_local_dir(LOCAL,'/root/behavior',ignore=['*.log','__pycache__','figures'])
volumes={'/runs':data,'/cache':cache}

@app.function(image=image,cpu=4,memory=24576,timeout=7200,max_containers=1,
              volumes=volumes,retries=0,scaledown_window=5)
def cpu(stage):
    import sys
    sys.path.insert(0,'/root/behavior')
    import research
    data.reload();return getattr(research,stage)(data.commit)

@app.function(image=image,gpu='A100-80GB',cpu=8,memory=49152,timeout=10800,
              max_containers=2,volumes=volumes,retries=0,scaledown_window=5)
def gpu(stage,benchmark=''):
    import sys
    sys.path.insert(0,'/root/behavior')
    import research
    data.reload()
    return research.train_text(benchmark,data.commit) if stage=='train_text' else getattr(research,stage)(data.commit)

def export(name,value):
    (LOCAL/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'stage':name,'summary':value.get('summary',{})},allow_nan=False),flush=True)

@app.local_entrypoint()
def main(stage: str='pipeline'):
    if stage=='pipeline':
        export('prepare',cpu.remote('prepare'));export('extract',gpu.remote('extract'))
        calls={b:gpu.spawn('train_text',b) for b in ['ifeval','ifbench']}
        export('fit_cpu',cpu.remote('fit_cpu'))
        for b,call in calls.items():export('train_'+b,call.get())
        export('fit_tabicl',gpu.remote('fit_tabicl'))
        export('evaluate',cpu.remote('evaluate'));export('verify',cpu.remote('verify'))
    elif stage.startswith('train_'):export(stage,gpu.remote('train_text',stage[6:]))
    elif stage in ['smoke','extract','fit_tabicl']:export(stage,gpu.remote(stage))
    else:export(stage,cpu.remote(stage))
