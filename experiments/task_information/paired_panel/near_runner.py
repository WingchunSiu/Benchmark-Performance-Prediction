"""Run the stem-only overlap screen on Modal, exporting counts only."""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/paired_panel')
PROTECTED = Path('/runs/cs467-general-task-prediction-20261119-v1/design/data_manifest.json')
OUTPUT = Path('/runs/cs467-marin-paired-audit-20261119-v1')
app = modal.App('cs467-marin-near-duplicate-audit')
volume = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('scikit-learn==1.6.1', 'numpy==2.2.6', 'scipy==1.15.2')
         .env({'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'}))
if modal.is_local():
    image = (image.add_local_dir(HERE, '/root/paired_panel', ignore=['__pycache__', '*.log', '*.json'])
             .add_local_file(HERE.parent / 'full_task_history' / 'protocol.json', '/root/protected_protocol.json'))


@app.function(image=image, volumes={'/runs': volume}, cpu=2, memory=4096, timeout=420,
              scaledown_window=5, retries=0)
def screen():
    import sys
    sys.path.insert(0, str(HERE))
    from near_audit import run

    volume.reload()
    result, review = run(OUTPUT / 'identity_audit.json', PROTECTED, Path('/root/protected_protocol.json'))
    for name, obj in [('near_audit.json', result), ('near_review_ids.json', review)]:
        target = OUTPUT / name
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
        tmp.replace(target)
    volume.commit()
    return result


@app.local_entrypoint()
def main():
    result = screen.remote()
    (HERE / 'near_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result['coverage'], indent=2, allow_nan=False))
