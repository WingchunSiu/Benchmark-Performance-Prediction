import json
from pathlib import Path
import modal

LOCAL = Path(__file__).resolve().parent if modal.is_local() else Path('/root/research')
app = modal.App('cs467-mmlu-dev-policy-20261107')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
cache = modal.Volume.from_name('cs467-self-success-cache')
base = (modal.Image.debian_slim(python_version='3.11')
        .pip_install('torch==2.6.0', 'transformers==4.51.3', 'numpy==2.2.6', 'safetensors==0.5.3',
                     'accelerate==1.6.0', 'huggingface-hub==0.30.2')
        .env({'HF_HOME': '/cache/hf', 'HF_HUB_DISABLE_XET': '1', 'TOKENIZERS_PARALLELISM': 'false',
              'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}))
cpu = base.pip_install('pandas==2.2.3', 'pyarrow==19.0.1', 'scikit-learn==1.6.1', 'scipy==1.15.2',
                       'joblib==1.4.2', 'math-verify[antlr4_13_2]==0.8.0', 'latex2sympy2_extended==1.10.2', 'sympy==1.14.0')
features = base
gpu = (base.pip_install('vllm==0.8.5', 'numpy==1.26.4', 'fastapi==0.115.12', 'starlette==0.46.2')
       .env({'VLLM_USE_V1':'0', 'VLLM_WORKER_MULTIPROC_METHOD':'spawn', 'DO_NOT_TRACK':'1'}))
if modal.is_local():
    def mount(image):
        return (image.add_local_dir(LOCAL, '/root/research', ignore=['*.log', '__pycache__', 'figures'])
                .add_local_file(LOCAL.parent/'smaller_solver_20261106/grade_policy.py','/root/research/grade_policy.py')
                .add_local_file(LOCAL.parent/'grading_audit_20261106/normalization.py','/root/research/normalization.py'))
    cpu, features, gpu = mount(cpu), mount(features), mount(gpu)


@app.function(image=cpu, cpu=2, memory=8192, timeout=1800, volumes={'/runs': data, '/cache': cache})
def cpu_run(stage):
    import sys
    sys.path.insert(0, '/root/research')
    import research
    data.reload()
    return getattr(research, stage)(data.commit)


@app.function(image=features, gpu='A100-80GB', cpu=4, memory=16384, timeout=1800, retries=0,
              max_containers=1, scaledown_window=5, volumes={'/runs':data,'/cache':cache})
def extract():
    import sys
    sys.path.insert(0, '/root/research')
    import research
    data.reload()
    return research.extract(data.commit)


@app.function(image=gpu, gpu='A100-80GB', cpu=8, memory=32768, timeout=7200, retries=0,
              max_containers=1, scaledown_window=5, volumes={'/runs':data,'/cache':cache})
def generate():
    import sys
    sys.path.insert(0, '/root/research')
    import research
    data.reload()
    return research.generate(data.commit)


@app.function(image=cpu, cpu=.25, memory=1024, timeout=10800)
def pipeline():
    result = {'prepare':cpu_run.remote('prepare'), 'features':extract.remote()}
    result['prediction_summary'] = cpu_run.remote('predict')
    result['generation'] = generate.remote()
    result['grading'] = cpu_run.remote('grade')
    result['evaluation'] = cpu_run.remote('evaluate')
    result['verification'] = cpu_run.remote('verify')
    return result


@app.local_entrypoint()
def main(stage: str = 'inventory'):
    if stage == 'pipeline': result = pipeline.remote()
    elif stage == 'extract': result = extract.remote()
    elif stage == 'generate': result = generate.remote()
    else: result = cpu_run.remote(stage)
    if stage == 'audit_examples':
        print(json.dumps(result,indent=2,allow_nan=False));return
    filename = 'verification.json' if stage == 'verify' else stage + '.json'
    (LOCAL / filename).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    if stage == 'pipeline':
        for name,value in result.items():
            filename = 'evaluate.json' if name == 'evaluation' else name + '.json'
            (LOCAL/filename).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    if stage == 'inventory': print(json.dumps(result['subjects'], indent=2))
    elif stage in ['pipeline','evaluate']:
        ev = result['evaluation'] if stage == 'pipeline' else result
        print(json.dumps({g:{s:{k:rows['final_logistic'][k] for k in ['predicted','observed','bias','nll','auroc']}
                            for s,rows in styles.items()} for g,styles in ev['groups'].items()},indent=2))
    else: print(json.dumps(result, indent=2))
