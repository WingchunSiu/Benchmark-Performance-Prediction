"""Run the registered replay on at most one GPU, then score separately on CPU."""

import json
import sys
from pathlib import Path

import modal

CODE = Path('/root/trajectory_supervision')
LOCAL = Path(__file__).resolve().parent if modal.is_local() else CODE
app = modal.App('cs467-trajectory-supervision')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
cache = modal.Volume.from_name('cs467-self-success-cache')
base = modal.Image.debian_slim(python_version='3.11').env({
    'HF_HOME': '/cache/hf', 'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
    'OPENBLAS_NUM_THREADS': '4', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
})
cpu_image = base.pip_install('numpy==1.26.4', 'scipy==1.15.2', 'scikit-learn==1.6.1')
gpu_image = base.pip_install(
    'torch==2.6.0', 'transformers==4.51.3', 'numpy==1.26.4', 'safetensors==0.5.3',
    'accelerate==1.6.0', 'huggingface-hub==0.30.2', 'scikit-learn==1.6.1',
    'scipy==1.15.2', 'joblib==1.4.2', 'peft==0.15.2',
)
if modal.is_local():
    ignore = ['__pycache__', 'audit.json', 'lineage.json', 'fit.json', 'score.json', '*.log']
    cpu_image = cpu_image.add_local_dir(LOCAL, str(CODE), ignore=ignore)
    gpu_image = gpu_image.add_local_dir(LOCAL, str(CODE), ignore=ignore)


@app.function(image=cpu_image, cpu=4, memory=8192, timeout=900, max_containers=1,
              volumes={'/runs': data}, retries=0, scaledown_window=5)
def cpu(stage: str):
    sys.path.insert(0, str(CODE))
    data.reload()
    if stage == 'audit':
        from audit import run

        return run()
    if stage == 'lineage':
        from data import load

        return load()[-1]
    if stage == 'score':
        from scoring import run

        return run(data.commit)
    raise ValueError(stage)


@app.function(image=gpu_image, gpu='A100-80GB', cpu=8, memory=32768, timeout=7200,
              max_containers=1, volumes={'/runs': data, '/cache': cache}, retries=0, scaledown_window=5)
def gpu():
    sys.path.insert(0, str(CODE))
    data.reload()
    from fit import run

    return run(data.commit)


def export(stage, result):
    (LOCAL / f'{stage}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'{stage} completed; aggregate results saved to {stage}.json', flush=True)


@app.local_entrypoint()
def main(stage: str = 'replay'):
    if stage in ('fit', 'replay'):
        export('fit', gpu.remote())
    if stage in ('score', 'replay'):
        export('score', cpu.remote('score'))
    elif stage not in ('fit', 'replay'):
        export(stage, cpu.remote(stage))
