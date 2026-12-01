"""Run the registered fresh score-transfer confirmation on one GPU at a time."""
import json
from pathlib import Path
import modal

HERE=Path(__file__).resolve().parent if modal.is_local() else Path('/root/score_confirmation')
app=modal.App('cs467-score-confirmation-20261128-v1')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
cache=modal.Volume.from_name('cs467-self-success-cache')
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('torch==2.6.0','transformers==4.51.3','numpy==1.26.4','safetensors==0.5.3',
                    'accelerate==1.6.0','huggingface-hub==0.30.2','vllm==0.8.5',
                    'fastapi==0.115.12','starlette==0.46.2','datasets==3.5.0',
                    'pandas==2.2.3','pyarrow==19.0.1','scikit-learn==1.6.1','scipy==1.15.2','joblib==1.4.2')
       .env({'HF_HOME':'/cache/hf','HF_HUB_DISABLE_XET':'1','TOKENIZERS_PARALLELISM':'false',
             'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4',
             'VLLM_USE_V1':'0','VLLM_WORKER_MULTIPROC_METHOD':'spawn','DO_NOT_TRACK':'1'}))
if modal.is_local():
    image=image.add_local_dir(HERE,'/root/score_confirmation',ignore=['__pycache__','*.log','preflight.json','manifest.json','fit.json','extract.json','prediction_lock.json','generate_*.json','results.json'])
volumes={'/runs':data,'/cache':cache}


@app.function(image=image,cpu=4,memory=16384,timeout=3600,max_containers=1,
              scaledown_window=2,retries=0,volumes=volumes)
def cpu(stage):
    import sys
    sys.path.insert(0,'/root/score_confirmation')
    import study
    data.reload()
    return getattr(study,stage)(data.commit)


@app.function(image=image,cpu=8,memory=49152,gpu='A100-80GB',timeout=10800,
              max_containers=1,max_inputs=1,scaledown_window=2,retries=0,volumes=volumes)
def gpu(stage):
    import sys
    sys.path.insert(0,'/root/score_confirmation')
    import study
    data.reload()
    return getattr(study,stage)(data.commit)


@app.local_entrypoint()
def main(stage:str='pipeline'):
    stages=['prepare','fit','extract','predict','generate_mmlu','generate_gpqa','evaluate'] if stage=='pipeline' else [stage]
    for name in stages:
        value=gpu.remote(name) if name in ['fit','extract','generate_mmlu','generate_gpqa'] else cpu.remote(name)
        filename={'prepare':'manifest','predict':'prediction_lock','evaluate':'results'}.get(name,name)
        (HERE/f'{filename}.json').write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        summary={k:value[k] for k in ['query_counts','budgets','selections','seconds','official_score','checks'] if k in value}
        if name=='evaluate':
            summary.update(official_scores=value['official_scores'],comparisons=value['comparisons'])
        print(json.dumps(dict(stage=name,complete=True,summary=summary)),flush=True)
