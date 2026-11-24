"""Run active-evaluation replay on Modal CPU and export aggregate JSON."""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/active_evaluation')
app = modal.App('cs467-active-evaluation-20261120')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('numpy==1.26.4')
         .env({'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}))
if modal.is_local():
    image = image.add_local_dir(HERE, '/root/active_evaluation', ignore=['__pycache__', '*.log'])


@app.function(image=image, cpu=4, memory=8192, timeout=3600, max_containers=1,
              volumes={'/runs': data}, scaledown_window=5, retries=0)
def cpu(stage):
    import sys
    sys.path.insert(0, str(HERE))
    import study
    data.reload()
    return {'register': study.register, 'evaluate': study.evaluate, 'verify': study.verify}[stage](data.commit)


def export(stage, value):
    (HERE / f'{stage}.json').write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'stage': stage, 'summary': value.get('summary', value)}, allow_nan=False), flush=True)


@app.local_entrypoint()
def main(stage: str = 'pipeline'):
    if stage == 'pipeline':
        export('register', cpu.remote('register'))
        export('results', cpu.remote('evaluate'))
        export('verification', cpu.remote('verify'))
    else:
        export('results' if stage == 'evaluate' else stage, cpu.remote(stage))
