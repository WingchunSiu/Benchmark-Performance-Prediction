"""Execute the registered question-difficulty comparison on cached solver data."""
import json
from pathlib import Path

import modal

LOCAL = Path(__file__).resolve().parent if modal.is_local() else Path('/root/task_prediction')
app = modal.App('cs467-task-difficulty-20261119')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
cache = modal.Volume.from_name('cs467-self-success-cache')
image = (modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.6.0', 'transformers==4.51.3', 'numpy==1.26.4',
                 'safetensors==0.5.3', 'accelerate==1.6.0', 'huggingface-hub==0.30.2',
                 'scikit-learn==1.6.1', 'scipy==1.15.2', 'joblib==1.4.2', 'peft==0.15.2')
    .env({'HF_HOME': '/cache/hf', 'HF_HUB_DISABLE_XET': '1',
          'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4',
          'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'DO_NOT_TRACK': '1'}))
if modal.is_local():
    image = image.add_local_dir(LOCAL, '/root/task_prediction', ignore=['*.log', '__pycache__', 'figures'])
volumes = {'/runs': data, '/cache': cache}


@app.function(image=image, cpu=4, memory=32768, timeout=7200,
              max_containers=1, volumes=volumes, retries=0, scaledown_window=5)
def cpu(stage):
    import sys
    sys.path.insert(0, '/root/task_prediction')
    data.reload()
    if stage == 'inspect':
        result = {}
        for run in ['cs467-sample-scale-20261107-v1', 'cs467-information-channels-20261113-v1',
                    'cs467-smaller-solver-20261106-v1', 'cs467-instruction-transfer-20261118-v1']:
            root = Path('/runs') / run
            item = {'files': sorted(str(p.relative_to(root)) for p in root.glob('*') if p.is_file())}
            for name in ['protocol.json', 'manifest.json', 'features.json', 'extract.json']:
                if (root / name).exists():
                    obj = json.loads((root / name).read_text())
                    item[name] = {'keys': list(obj),
                                  'revisions': {k: v for k, v in obj.items() if k in ['sampling', 'generation', 'shape', 'sha256']}}
            for p in root.glob('qwen17/labels/*.json'):
                obj = json.loads(p.read_text())
                item[str(p.relative_to(root))] = {'keys': list(obj)}
            result[run] = item
        return result
    import study
    return getattr(study, stage)(data.commit)


@app.function(image=image, gpu='A100-80GB', cpu=8, memory=49152, timeout=10800,
              max_containers=2, volumes=volumes, retries=0, scaledown_window=5)
def gpu(stage, seed=467):
    import sys
    sys.path.insert(0, '/root/task_prediction')
    import study
    data.reload()
    return study.fit_neural(seed, data.commit) if stage == 'fit_neural' else getattr(study, stage)(data.commit)


def export(stage, result):
    (LOCAL / (stage + '.json')).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'stage': stage, 'summary': result.get('summary', result)}, allow_nan=False), flush=True)


@app.local_entrypoint()
def main(stage: str = 'pipeline'):
    if stage == 'pipeline':
        export('prepare_execution', cpu.remote('prepare_execution'))
        export('extract_text', gpu.remote('extract_text'))
        export('fit_baselines', cpu.remote('fit_baselines'))
        for seed in [467, 468, 469]:
            export('fit_neural_' + str(seed), gpu.remote('fit_neural', seed))
        export('evaluate', cpu.remote('evaluate'))
        export('verify_execution', cpu.remote('verify_execution'))
    elif stage == 'extract_text':
        export(stage, gpu.remote(stage))
    elif stage.startswith('fit_neural_'):
        export(stage, gpu.remote('fit_neural', int(stage.rsplit('_', 1)[1])))
    else:
        export(stage, cpu.remote(stage))
