"""Run prefix replay stages on Modal; aggregate JSON is exported locally."""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/prefix_replay')
app = modal.App('cs467-prefix-replay-20261120')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
cache = modal.Volume.from_name('cs467-self-success-cache')
base = (modal.Image.debian_slim(python_version='3.11')
        .pip_install('numpy==1.26.4', 'scipy==1.15.2', 'scikit-learn==1.6.1', 'joblib==1.4.2')
        .env({'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}))
gpu_image = (base.pip_install('torch==2.6.0', 'transformers==4.51.3', 'accelerate==1.6.0',
                             'safetensors==0.5.3', 'huggingface-hub==0.30.2')
             .env({'HF_HOME': '/cache/hf', 'HF_HUB_DISABLE_XET': '1', 'TOKENIZERS_PARALLELISM': 'false'}))
if modal.is_local():
    ignore = ['__pycache__', '*.log', 'register.json', 'extract.json', 'fit.json', 'results.json', 'verification.json']
    base = base.add_local_dir(HERE, '/root/prefix_replay', ignore=ignore)
    gpu_image = gpu_image.add_local_dir(HERE, '/root/prefix_replay', ignore=ignore)


@app.function(image=base, cpu=8, memory=16384, timeout=1800, max_containers=1,
              volumes={'/runs': data}, scaledown_window=5, retries=0)
def cpu(stage):
    import sys
    sys.path.insert(0, str(HERE))
    import study
    data.reload()
    return {'register': study.register, 'fit': study.fit,
            'evaluate': study.evaluate, 'verify': study.verify}[stage](data.commit)


@app.function(image=gpu_image, cpu=8, memory=32768, gpu='A100-80GB', timeout=3600,
              max_containers=1, volumes={'/runs': data, '/cache': cache}, scaledown_window=5, retries=0)
def extract():
    import sys
    sys.path.insert(0, str(HERE))
    import study
    data.reload()
    return study.extract(data.commit)


def export(stage, value):
    (HERE / f'{stage}.json').write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'stage': stage, 'summary': value.get('summary', value)}, allow_nan=False), flush=True)


@app.local_entrypoint()
def main(stage: str = 'pipeline'):
    if stage == 'pipeline':
        export('register', cpu.remote('register'))
        export('extract', extract.remote())
        export('fit', cpu.remote('fit'))
        export('results', cpu.remote('evaluate'))
        export('verification', cpu.remote('verify'))
    elif stage == 'extract':
        export(stage, extract.remote())
    else:
        export('results' if stage == 'evaluate' else stage, cpu.remote(stage))
