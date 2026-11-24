"""Single-CPU Modal runner for the compact trajectory modes replay."""

import json
import sys
from pathlib import Path

import modal

CODE = Path('/root/trajectory_supervision')
LOCAL = Path(__file__).resolve().parent if modal.is_local() else CODE
app = modal.App('cs467-trajectory-modes')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = modal.Image.debian_slim(python_version='3.11').env({
    'HF_HOME': '/cache/hf', 'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
    'OPENBLAS_NUM_THREADS': '4', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
}).pip_install('numpy==1.26.4', 'scipy==1.15.2', 'scikit-learn==1.6.1')
if modal.is_local():
    image = image.add_local_dir(LOCAL, str(CODE), ignore=['__pycache__', '*.log', '*.md', 'audit.json',
                                                         'lineage.json', 'fit.json', 'score.json', 'modes_*.json'])
    image = image.add_local_file(LOCAL / 'modes_protocol.json', str(CODE / 'modes_protocol.json'))


@app.function(image=image, cpu=4, memory=8192, timeout=900, max_containers=1,
              volumes={'/runs': data}, retries=0, scaledown_window=5)
def execute(stage: str):
    sys.path.insert(0, str(CODE))
    data.reload()
    from behavior_modes import fit, score

    return {'fit': fit, 'score': score}[stage](data.commit)


@app.local_entrypoint()
def main(stage: str = 'replay'):
    for task in (('fit', 'score') if stage == 'replay' else (stage,)):
        value = execute.remote(task)
        (LOCAL / f'modes_{task}.json').write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        print(f'{task} complete; aggregate results saved to modes_{task}.json', flush=True)
