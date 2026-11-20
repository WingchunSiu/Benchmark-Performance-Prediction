import json
from pathlib import Path
import modal

LOCAL = Path(__file__).resolve().parent if modal.is_local() else Path('/root/instruction_transfer')
app = modal.App('cs467-instruction-transfer-20261118')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
cache = modal.Volume.from_name('cs467-self-success-cache')
image = (modal.Image.debian_slim(python_version='3.11')
 .pip_install('torch==2.6.0','transformers==4.51.3','numpy==1.26.4','safetensors==0.5.3',
              'accelerate==1.6.0','huggingface-hub==0.30.2','vllm==0.8.5',
              'fastapi==0.115.12','starlette==0.46.2','datasets==3.5.0',
              'pandas==2.2.3','pyarrow==19.0.1','scikit-learn==1.6.1','scipy==1.15.2','joblib==1.4.2')
 .pip_install('absl-py==2.2.2','langdetect==1.0.9','nltk==3.9.1',
              'immutabledict==4.2.1','emoji==2.14.1','syllapy==0.8.0')
 .env({'HF_HOME':'/cache/hf','HF_HUB_DISABLE_XET':'1','TOKENIZERS_PARALLELISM':'false',
       'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4',
       'VLLM_USE_V1':'0','VLLM_WORKER_MULTIPROC_METHOD':'spawn','DO_NOT_TRACK':'1'}))
if modal.is_local():
    image = image.add_local_dir(LOCAL, '/root/instruction_transfer', ignore=['*.log','__pycache__','figures'])
volumes = {'/runs':data, '/cache':cache}

@app.function(image=image,cpu=4,memory=16384,timeout=3600,retries=0,
              max_containers=1,scaledown_window=5,volumes=volumes)
def cpu(stage):
    import sys
    sys.path.insert(0,'/root/instruction_transfer')
    import research
    data.reload()
    return getattr(research,stage)(data.commit)

@app.function(image=image,gpu='A100-80GB',cpu=8,memory=49152,timeout=10800,
              retries=0,max_containers=1,scaledown_window=5,volumes=volumes)
def gpu(stage):
    import sys
    sys.path.insert(0,'/root/instruction_transfer')
    import research
    data.reload()
    return getattr(research,stage)(data.commit)

@app.local_entrypoint()
def main(stage: str='pipeline'):
    stages=['prepare','predict','generate','evaluate','verify'] if stage=='pipeline' else [stage]
    for name in stages:
        value=gpu.remote(name) if name in ['predict','generate'] else cpu.remote(name)
        (LOCAL/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'stage':name,'complete':True,'summary':value.get('summary',{})},allow_nan=False),flush=True)
