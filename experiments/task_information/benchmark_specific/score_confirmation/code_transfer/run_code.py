"""Prospective code transfer and matched head sharing, one GPU at a time."""
import json
from pathlib import Path
import sys
import modal
HERE=Path(__file__).resolve().parent if modal.is_local() else Path('/root/score_confirmation/code_transfer')
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE))
import runner
work=modal.Volume.from_name('cs467-nonagentic-code-20261130',create_if_missing=True)
app=modal.App('cs467-nonagentic-code-transfer')
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('torch==2.6.0','transformers==4.51.3','numpy==1.26.4','safetensors==0.5.3',
                    'accelerate==1.6.0','huggingface-hub==0.30.2','vllm==0.8.5',
                    'fastapi==0.115.12','starlette==0.46.2','datasets==3.5.0',
                    'pandas==2.2.3','pyarrow==19.0.1','scikit-learn==1.6.1','scipy==1.15.2','joblib==1.4.2')
       .env({'HF_HOME':'/cache/hf','HF_HUB_DISABLE_XET':'1','TOKENIZERS_PARALLELISM':'false',
             'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4',
             'VLLM_USE_V1':'0','VLLM_WORKER_MULTIPROC_METHOD':'spawn','DO_NOT_TRACK':'1'})
       .run_commands('python -m pip install --no-deps evalplus==0.3.1')
       .pip_install('wget==3.2','appdirs==1.4.4','tempdir==0.7.1','multipledispatch==1.0.0',
                    'tree-sitter==0.23.2','tree-sitter-python==0.23.6','fire==0.7.0','termcolor==2.5.0')
       .env({'MBPP_OVERRIDE_PATH':'/work/nonagentic_code/mbpp_plus.jsonl'}))
if modal.is_local():image=image.add_local_dir(HERE.parent,'/root/score_confirmation',ignore=['__pycache__','*.log'])
volumes={**runner.volumes,'/work':work}


def invoke(stage):
    import sys
    sys.path.insert(0,'/root/score_confirmation/moe_confirmation')
    sys.path.insert(0,'/root/score_confirmation/code_transfer')
    import code_study
    return getattr(code_study,stage)(work.commit)


@app.function(image=image,cpu=4,memory=16384,timeout=3600,volumes=volumes,max_containers=1,scaledown_window=2,retries=0)
def cpu(stage):
    runner.data.reload();work.reload();return invoke(stage)


@app.function(image=image,cpu=8,memory=49152,gpu='A100-80GB',timeout=10800,volumes=volumes,
              max_containers=1,single_use_containers=True,scaledown_window=2,retries=0)
def gpu(stage):
    runner.data.reload();work.reload();return invoke(stage)


@app.function(image=image,cpu=8,memory=16384,timeout=7200,volumes={'/work':work},
              max_containers=1,scaledown_window=2,retries=0)
def isolated_grade():
    work.reload();return invoke('grade')


@app.local_entrypoint()
def main(stage:str='pipeline'):
    stages=['prepare','extract','predict_source','generate','grade','fit_code','evaluate'] if stage=='pipeline' else [stage]
    for name in stages:
        r=isolated_grade.remote() if name=='grade' else (gpu if name in ['extract','generate'] else cpu).remote(name)
        (HERE/f'{name}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(stage=name,complete=True,summary={k:r[k] for k in ['seconds','counts','checks','conclusion'] if k in r})),flush=True)
