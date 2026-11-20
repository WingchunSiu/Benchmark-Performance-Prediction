import json
from pathlib import Path

import modal

LOCAL = Path(__file__).resolve().parent
app = modal.App('cs467-calibration-20261107')
volume = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('numpy==2.2.6', 'scipy==1.15.2', 'scikit-learn==1.6.1')
         .env({'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
         .add_local_dir(LOCAL, '/root/calibration', ignore=['*.log', '__pycache__', 'figures']))


@app.function(image=image, cpu=2, memory=4096, timeout=1800, volumes={'/runs': volume})
def cpu_run(stage):
    import sys
    sys.path.insert(0, '/root/calibration')
    import calibration
    volume.reload()
    return getattr(calibration, stage)(volume.commit)


@app.local_entrypoint()
def main(stage: str = 'pipeline'):
    stages = ['prepare', 'fit', 'evaluate', 'verify'] if stage == 'pipeline' else [stage]
    for name in stages:
        result = cpu_run.remote(name)
        filename = 'verification.json' if name == 'verify' else name + '.json'
        (LOCAL / filename).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        if name == 'evaluate':
            print(json.dumps({solver: {method: {key: value[key] for key in ['equal_group_nll', 'score_mae']}
                                      for method, value in row['methods'].items()}
                              for solver, row in result['solvers'].items()}, indent=2), flush=True)
        else:
            print(json.dumps({'stage': name, 'completed': True}), flush=True)
