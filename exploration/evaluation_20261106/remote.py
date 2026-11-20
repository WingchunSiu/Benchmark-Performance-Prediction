import json
from pathlib import Path
import modal

LOCAL = Path(__file__).resolve().parent if modal.is_local() else Path('/root/experiment')
app = modal.App('cs467-evaluation-20261106')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
cache = modal.Volume.from_name('cs467-self-success-cache')
base = (modal.Image.debian_slim(python_version='3.11')
 .pip_install('torch==2.6.0', 'transformers==4.51.3', 'numpy==2.2.6', 'safetensors==0.5.3', 'accelerate==1.6.0', 'huggingface-hub==0.30.2')
 .env({'HF_HOME':'/cache/hf','HF_HUB_DISABLE_XET':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'6','MKL_NUM_THREADS':'6','PYTHONPATH':'/root/experiment'}))
cpu = base.pip_install('pandas==2.2.3','pyarrow==19.0.1','math-verify[antlr4_13_2]==0.8.0','scikit-learn==1.6.1','scipy==1.15.2','joblib==1.4.2')
gpu = (base.pip_install('vllm==0.8.5','numpy==1.26.4','fastapi==0.115.12','starlette==0.46.2')
 .env({'VLLM_USE_V1':'0','VLLM_WORKER_MULTIPROC_METHOD':'spawn','DO_NOT_TRACK':'1'}))
features = base
if modal.is_local():
    def mount(image):
        return (image.add_local_dir(LOCAL,'/root/experiment',ignore=['*.log','__pycache__'])
          .add_local_dir(LOCAL.parents[1]/'predictor','/root/predictor',ignore=['*.log','__pycache__'])
          .add_local_file(LOCAL.parent/'predictor_scale_20261101/experiment.py','/root/scale_engine.py')
          .add_local_file(LOCAL.parent/'prompt_domain_20261101/experiment.py','/root/style_engine.py'))
    cpu, gpu, features = mount(cpu), mount(gpu), mount(features)

@app.function(image=cpu,cpu=6,memory=12288,timeout=1800,volumes={'/runs':data,'/cache':cache})
def cpu_run(stage):
    import sys
    sys.path.insert(0,'/root')
    import experiment
    data.reload()
    if stage=='subgroup_audit':
        import subgroup_audit
        return subgroup_audit.run(data.commit)
    if stage=='reference_sensitivity':
        import reference_sensitivity
        return reference_sensitivity.run(data.commit)
    return getattr(experiment,stage)(data.commit)

@app.function(image=features,gpu='H100',cpu=8,memory=49152,timeout=1800,retries=0,max_containers=1,scaledown_window=5,volumes={'/runs':data,'/cache':cache})
def extract():
    import experiment
    data.reload()
    return experiment.extract(data.commit)

@app.function(image=gpu,gpu='H100',cpu=8,memory=49152,timeout=7200,retries=0,max_containers=1,scaledown_window=5,volumes={'/runs':data,'/cache':cache})
def generate():
    import experiment
    data.reload()
    return experiment.generate(data.commit)

@app.function(image=cpu,cpu=.25,memory=1024,timeout=10800)
def pipeline():
    out={'features':extract.remote(),'predictions':cpu_run.remote('predict')}
    out['generation']=generate.remote()
    out['grading']=cpu_run.remote('grade')
    out['evaluation']=cpu_run.remote('evaluate')
    out['feature_audit']=cpu_run.remote('feature_audit')
    return out

@app.local_entrypoint()
def main(stage: str='inventory'):
    if stage=='pipeline': result=pipeline.remote()
    elif stage=='extract': result=extract.remote()
    elif stage=='generate': result=generate.remote()
    else: result=cpu_run.remote(stage)
    if stage=='audit_examples':
        print(json.dumps(result,indent=2,allow_nan=False))
        return
    (LOCAL/(stage+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if stage=='pipeline':
        for key in ['evaluation','feature_audit']:
            (LOCAL/('evaluate.json' if key=='evaluation' else key+'.json')).write_text(json.dumps(result[key],indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False))
