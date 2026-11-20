import json
from pathlib import Path
import modal

LOCAL = Path(__file__).resolve().parent
app = modal.App('cs467-swe-prediction-20261030')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
cache = modal.Volume.from_name('cs467-self-success-cache')
base = (modal.Image.debian_slim(python_version='3.11')
    .pip_install('requests==2.32.3', 'numpy==2.2.6', 'scipy==1.15.2', 'scikit-learn==1.6.1', 'joblib==1.4.2')
    .env({'HF_HOME':'/cache/hf','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'6','PYTHONPATH':'/root/experiment'}))
cpu = base.add_local_dir(LOCAL, '/root/experiment', ignore=['*.log','__pycache__'])
gpu_image = (base.pip_install('torch==2.8.0','transformers==5.22.1','accelerate==1.12.0','sentencepiece==0.2.1')
    .add_local_dir(LOCAL, '/root/experiment', ignore=['*.log','__pycache__']))

@app.function(image=gpu_image,gpu='H100',cpu=8,memory=49152,timeout=3600,retries=0,max_containers=1,scaledown_window=5,volumes={'/runs':data,'/cache':cache})
def extract(pooling:bool=False):
    import experiment
    data.reload()
    return experiment.extract(data.commit,pooling=pooling)

@app.function(image=gpu_image,cpu=4,memory=8192,timeout=3600,volumes={'/cache':cache})
def warm_cache():
    import experiment
    from huggingface_hub import snapshot_download
    path=snapshot_download(experiment.MODEL,revision=experiment.MODEL_REV,allow_patterns=['*.json','*.safetensors','*.jinja','*.txt'])
    cache.commit()
    return {'model':experiment.MODEL,'revision':experiment.MODEL_REV,'cached_path':path}

@app.function(image=cpu,cpu=6,memory=16384,timeout=3600,volumes={'/runs':data,'/cache':cache})
def cpu_run(stage):
    import experiment
    data.reload()
    result = getattr(experiment,stage)(data.commit)
    data.commit()
    return result

@app.local_entrypoint()
def main(stage:str='scout'):
    result=extract.remote(pooling=stage=='extract_issue') if stage in ['extract','extract_issue'] else warm_cache.remote() if stage=='warm_cache' else cpu_run.remote(stage)
    if not stage.startswith('audit'):
        filename='extract' if stage=='extraction_summary' else stage
        (LOCAL/f'{filename}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['metrics','comparisons','by_repository','fit_seconds']} if stage in ['fit_evaluate','fit_issue'] else result,indent=2))
