import json
from pathlib import Path

import modal

LOCAL = Path(__file__).resolve().parent if modal.is_local() else Path('/root/experiment')
app = modal.App('cs467-smaller-solver-20261106')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
cache = modal.Volume.from_name('cs467-self-success-cache')
base = (modal.Image.debian_slim(python_version='3.11')
        .pip_install('torch==2.6.0','transformers==4.51.3','numpy==2.2.6','safetensors==0.5.3','accelerate==1.6.0','huggingface-hub==0.30.2')
        .env({'HF_HOME':'/cache/hf','HF_HUB_DISABLE_XET':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'6','MKL_NUM_THREADS':'6','PYTHONPATH':'/root/experiment'}))
cpu = base.pip_install('math-verify[antlr4_13_2]==0.8.0','latex2sympy2_extended==1.10.2','sympy==1.14.0',
                       'scikit-learn==1.6.1','scipy==1.15.2','joblib==1.4.2')
gpu = (base.pip_install('vllm==0.8.5','numpy==1.26.4','fastapi==0.115.12','starlette==0.46.2')
       .env({'VLLM_USE_V1':'0','VLLM_WORKER_MULTIPROC_METHOD':'spawn','DO_NOT_TRACK':'1'}))
features = base
if modal.is_local():
    def mount(image):
        return (image.add_local_dir(LOCAL,'/root/experiment',ignore=['*.log','__pycache__','figures'])
                .add_local_dir(LOCAL.parents[1]/'predictor','/root/predictor',ignore=['*.log','__pycache__'])
                .add_local_file(LOCAL.parent/'grading_audit_20261106/normalization.py','/root/experiment/normalization.py'))
    cpu,gpu,features = mount(cpu),mount(gpu),mount(features)


@app.function(image=cpu,cpu=6,memory=16384,timeout=3600,volumes={'/runs':data,'/cache':cache})
def cpu_run(stage):
    import sys
    sys.path.insert(0,'/root')
    import experiment
    data.reload()
    return getattr(experiment,stage)(data.commit)


@app.function(image=gpu,gpu='H100',cpu=8,memory=49152,timeout=7200,retries=0,max_containers=1,scaledown_window=5,
              volumes={'/runs':data,'/cache':cache})
def generate(part):
    import experiment
    data.reload()
    return experiment.generate(part,data.commit)


@app.function(image=features,gpu='H100',cpu=8,memory=49152,timeout=1800,retries=0,max_containers=1,scaledown_window=5,
              volumes={'/runs':data,'/cache':cache})
def extract():
    import experiment
    data.reload()
    return experiment.extract(data.commit)


@app.function(image=cpu,cpu=.25,memory=1024,timeout=21600)
def pipeline():
    pilot=cpu_run.remote('pilot_report')
    assert pilot['pipeline_valid'], 'Pilot grading needs review before continuing.'
    out = {'baseline8b':cpu_run.remote('baseline8b')}
    out['generation_train'] = generate.remote('train_dev')
    out['grading_train'] = cpu_run.remote('grade_train')
    out['features'] = extract.remote()
    out['fit'] = cpu_run.remote('fit')
    out['generation_test'] = generate.remote('test')
    out['grading_test'] = cpu_run.remote('grade_test')
    out['evaluation'] = cpu_run.remote('evaluate')
    out['verification'] = cpu_run.remote('verify_run')
    return out


@app.local_entrypoint()
def main(stage: str='prepare'):
    if stage=='pipeline': result=pipeline.remote()
    elif stage in ['pilot','train_dev','test']: result=generate.remote(stage)
    elif stage=='extract': result=extract.remote()
    else: result=cpu_run.remote(stage)
    if stage in ['pilot_examples','error_examples']:
        print(json.dumps(result,indent=2));return
    (LOCAL/(stage+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    if stage=='pipeline':
        for key,value in result.items():
            (LOCAL/('evaluate.json' if key=='evaluation' else key+'.json')).write_text(json.dumps(value,indent=2)+'\n')
    if stage in ['pipeline','evaluate']:
        evaluation=result['evaluation'] if stage=='pipeline' else result
        compact={}
        for solver,v in evaluation['solvers'].items():
            m=v['methods']['final_logistic']
            compact[solver]={'training_rate':v['training_rate'],'nll':m['equal_group_nll'],'score_mae_pp':100*m['score_mae'],
                             'nll_gain_vs_own_constant':m['nll_gain_vs_own_constant'],
                             'groups':{g:{k:r[k] for k in ['predicted','observed','forecast_error','nll','auroc']} for g,r in m['groups'].items()}}
        print(json.dumps(compact,indent=2))
    else:print(json.dumps(result,indent=2))
