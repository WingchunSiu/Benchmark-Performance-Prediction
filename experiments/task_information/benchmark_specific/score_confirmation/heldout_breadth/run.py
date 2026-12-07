"""Lock one fixed predictor and evaluate three unseen benchmark families."""
import json
from pathlib import Path
import sys

import modal

HERE = (Path(__file__).resolve().parent if modal.is_local()
        else Path('/root/score_confirmation/heldout_breadth'))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'code_transfer'))

app = modal.App('cs467-heldout-benchmark-breadth')
output = modal.Volume.from_name('cs467-heldout-breadth-20261206', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('torch==2.6.0', 'transformers==4.51.3', 'numpy==1.26.4', 'safetensors==0.5.3',
                      'accelerate==1.6.0', 'huggingface-hub==0.30.2', 'vllm==0.8.5',
                      'fastapi==0.115.12', 'starlette==0.46.2', 'datasets==3.5.0',
                      'pandas==2.2.3', 'pyarrow==19.0.1', 'scikit-learn==1.6.1', 'scipy==1.15.2', 'joblib==1.4.2')
         .env({'HF_HOME': '/cache/hf', 'HF_HUB_DISABLE_XET': '1', 'TOKENIZERS_PARALLELISM': 'false',
               'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
               'VLLM_USE_V1': '0', 'VLLM_WORKER_MULTIPROC_METHOD': 'spawn', 'DO_NOT_TRACK': '1'})
         .run_commands('python -m pip install --no-deps evalplus==0.3.1')
         .pip_install('wget==3.2', 'appdirs==1.4.4', 'tempdir==0.7.1', 'multipledispatch==1.0.0',
                      'tree-sitter==0.23.2', 'tree-sitter-python==0.23.6', 'fire==0.7.0', 'termcolor==2.5.0',
                      'python-dotenv==1.1.0', 'jinja2==3.1.6', 'PyYAML==6.0.2')
         .env({'HUMANEVAL_OVERRIDE_PATH': '/eval/heldout/humaneval.jsonl'}))
if modal.is_local():
    image = (image.add_local_dir(HERE.parent, '/root/score_confirmation', ignore=['__pycache__', '*.log'])
             .add_local_file(HERE.parents[2] / 'information_channels/history_hashes.json',
                             '/root/protected_history_hashes.json'))
volumes = {
    '/runs': modal.Volume.from_name('cs467-public-outcomes-20261023').read_only(),
    '/work': modal.Volume.from_name('cs467-nonagentic-code-20261130').read_only(),
    '/cache': modal.Volume.from_name('cs467-self-success-cache'), '/eval': output,
}


def invoke(stage):
    sys.path.insert(0, '/root/score_confirmation/heldout_breadth')
    import heldout_study
    output.reload()
    return getattr(heldout_study, stage)(output.commit)


@app.function(image=image, volumes=volumes, cpu=4, memory=16384, timeout=1700, scaledown_window=3)
def cpu(stage):
    return invoke(stage)


@app.function(image=image, volumes=volumes, gpu='A100-80GB', cpu=8, memory=49152,
              timeout=5000, max_containers=1, single_use_containers=True, scaledown_window=3)
def gpu(stage):
    return invoke(stage)


@app.function(image=image, volumes={'/eval': output}, cpu=8, memory=16384, timeout=1800,
              max_containers=1, scaledown_window=3)
def isolated_grade():
    return invoke('grade')


@app.local_entrypoint()
def main(stage: str = 'pipeline'):
    stages = ['prepare', 'predict', 'generate', 'grade', 'evaluate'] if stage == 'pipeline' else [stage]
    for name in stages:
        if name == 'grade':
            result = isolated_grade.remote()
        else:
            result = (gpu if name in ('predict', 'generate') else cpu).remote(name)
        (HERE / f'{name}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(json.dumps({'stage': name, **{k: v for k, v in result.items() if k in (
            'counts', 'query_counts', 'seconds', 'official_scores', 'new_macro_mae_pp', 'support_macro_mae_pp')}},
        allow_nan=False), flush=True)
