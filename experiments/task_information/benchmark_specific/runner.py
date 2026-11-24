"""Run benchmark-specific fitting and scoring on Modal."""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/benchmark_specific')
app = modal.App('cs467-benchmark-specific-20261120-v3')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
base = (modal.Image.debian_slim(python_version='3.11')
        .pip_install('numpy==1.26.4', 'scikit-learn==1.6.1', 'joblib==1.4.2')
        .env({'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}))
gpu_image = (base.pip_install('torch==2.6.0', 'lightgbm==4.5.0')
             .env({'HF_HUB_DISABLE_XET': '1', 'TOKENIZERS_PARALLELISM': 'false'}))
if modal.is_local():
    ignore = ['__pycache__', '*.log', 'fit.json', 'results.json', 'verification.json']
    base = base.add_local_dir(HERE, '/root/benchmark_specific', ignore=ignore)
    gpu_image = gpu_image.add_local_dir(HERE, '/root/benchmark_specific', ignore=ignore)


@app.function(image=base, cpu=4, memory=8192, timeout=1800, max_containers=1,
              volumes={'/runs': data}, scaledown_window=5, retries=0)
def cpu(stage):
    import sys
    sys.path.insert(0, str(HERE))
    import study
    data.reload()
    return {'register': study.register, 'evaluate': study.evaluate, 'verify': study.verify}[stage](data.commit)


@app.function(image=gpu_image, cpu=8, memory=32768, gpu='A100-80GB', timeout=7200,
              max_containers=1, volumes={'/runs': data}, scaledown_window=5, retries=0)
def fit():
    import sys
    sys.path.insert(0, str(HERE))
    import fit as fitting
    data.reload()
    return fitting.run(data.commit)


def export(stage, value):
    (HERE / f'{stage}.json').write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'stage': stage, 'summary': value.get('summary', value)}, allow_nan=False), flush=True)


@app.local_entrypoint()
def main(stage: str = 'pipeline'):
    if stage == 'pipeline':
        export('register', cpu.remote('register'))
        export('fit', fit.remote())
        export('results', cpu.remote('evaluate'))
        export('verification', cpu.remote('verify'))
    elif stage == 'fit':
        export('fit', fit.remote())
    else:
        export('results' if stage == 'evaluate' else stage, cpu.remote(stage))
