"""Registered zero-decode prefill measurement. Run with Modal; raw data stay remote."""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/prefill')
app = modal.App('cs467-prefill-intervention')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
cache = modal.Volume.from_name('cs467-self-success-cache')
base = (modal.Image.debian_slim(python_version='3.11')
        .pip_install('numpy==2.2.6', 'scipy==1.15.2', 'scikit-learn==1.6.1', 'joblib==1.4.2')
        .env({'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'}))
gpu_image = (base.pip_install('torch==2.8.0', 'transformers==5.22.1', 'accelerate==1.12.0')
             .env({'HF_HOME': '/cache/hf', 'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'}))
if modal.is_local():
    ignore = ['__pycache__', '*.log', 'results.json', 'fit.json', 'register.json', 'extraction_*.json']
    base = base.add_local_dir(HERE, '/root/prefill', ignore=ignore)
    gpu_image = gpu_image.add_local_dir(HERE, '/root/prefill', ignore=ignore)


@app.function(image=base, cpu=8, memory=16384, timeout=1200, max_containers=1,
              volumes={'/runs': data}, scaledown_window=5, retries=0)
def cpu(stage):
    import sys
    sys.path.insert(0, str(HERE))
    import study
    data.reload()
    return {'register': study.register, 'fit': study.fit, 'evaluate': study.evaluate}[stage](data.commit)


@app.function(image=gpu_image, cpu=8, memory=32768, gpu='A100-80GB', timeout=1200,
              max_containers=1, volumes={'/runs': data, '/cache': cache}, scaledown_window=5, retries=0)
def gpu(reader):
    import sys
    sys.path.insert(0, str(HERE))
    import study
    data.reload()
    return study.extract(reader, data.commit)


def export(stage, obj):
    (HERE / (stage + '.json')).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'stage': stage, 'summary': obj.get('summary', obj)}, allow_nan=False), flush=True)


@app.local_entrypoint()
def main(stage: str = 'pipeline'):
    if stage == 'pipeline':
        export('register', cpu.remote('register'))
        for reader in ['scout', 'target']:
            export('extraction_' + reader, gpu.remote(reader))
        export('fit', cpu.remote('fit'))
        export('results', cpu.remote('evaluate'))
    elif stage in ('scout', 'target'):
        export('extraction_' + stage, gpu.remote(stage))
    else:
        export('results' if stage == 'evaluate' else stage, cpu.remote(stage))
