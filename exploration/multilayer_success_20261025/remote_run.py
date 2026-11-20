import json
from pathlib import Path
import modal

LOCAL=Path(__file__).resolve().parent
app=modal.App('cs467-multilayer-success-20261025')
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
    data.reload()
    result=extract_features(data.commit)
    data.commit();cache.commit()
    return result

@app.function(image=image,cpu=6,memory=24576,timeout=3600,retries=0,volumes={'/runs':data})
def cpu(stage):
    from experiment import run
    data.reload();result=run(stage);data.commit();return result

@app.function(image=image,gpu='H100',cpu=8,memory=49152,timeout=1800,retries=0,max_containers=1,scaledown_window=5,
              volumes={'/runs':data,'/cache':cache})
def self_report():
    from self_confidence import collect
    data.reload();result=collect(data.commit);data.commit();cache.commit();return result

@app.function(image=image,cpu=4,memory=4096,timeout=600,retries=0,volumes={'/runs':data})
def compare_self():
    from self_confidence import compare
    data.reload();result=compare();data.commit();return result

@app.local_entrypoint()
def main(stage:str='extract'):
    if stage=='extract':result=extract.remote()
    elif stage=='self_report':result=self_report.remote()
    elif stage=='compare_self':result=compare_self.remote()
    else:result=cpu.remote(stage)
    (LOCAL/f'{stage}.json').write_text(json.dumps(result,indent=2)+'\n')
    if stage=='fit':
        print(json.dumps({k:{'C':v['C'],'development_nll':v['development']['macro_nll']} for k,v in result.items()},indent=2))
    else:print(json.dumps(result,indent=2))
