import json
from pathlib import Path
import modal
LOCAL=Path(__file__).resolve().parent
app=modal.App('cs467-layer-norm-20261026')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
cache=modal.Volume.from_name('cs467-self-success-cache')
base=(modal.Image.debian_slim(python_version='3.11')
 .pip_install('torch==2.6.0','transformers==4.51.3','numpy==2.2.6','safetensors==0.5.3','accelerate==1.6.0','huggingface-hub==0.30.2')
 .env({'HF_HOME':'/cache/hf','HF_HUB_DISABLE_XET':'1','TOKENIZERS_PARALLELISM':'false','PYTHONPATH':'/root/experiment',
       'OMP_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'6','MKL_NUM_THREADS':'6'}))
image=(base.pip_install('scikit-learn==1.6.1','scipy==1.15.2','joblib==1.4.2')
 .add_local_dir(LOCAL,'/root/experiment',ignore=['*.log','__pycache__']))

@app.function(image=image,gpu='H100',cpu=8,memory=49152,timeout=1800,retries=0,max_containers=1,scaledown_window=5,
 volumes={'/runs':data,'/cache':cache})
def extract():
    from experiment import extract_features
    data.reload();r=extract_features();data.commit();cache.commit();return r

@app.function(image=image,cpu=6,memory=16384,timeout=1800,retries=0,volumes={'/runs':data})
def cpu(stage):
    from experiment import run
    data.reload();r=run(stage);data.commit();return r

@app.local_entrypoint()
def main(stage:str='extract'):
    r=extract.remote() if stage=='extract' else cpu.remote(stage)
    (LOCAL/f'{stage}.json').write_text(json.dumps(r,indent=2)+'\n')
    if stage=='fit':print(json.dumps({k:{'C':v['C'],'dev_nll':v['development']['macro_nll']} for k,v in r.items()},indent=2))
    else:print(json.dumps(r,indent=2))
