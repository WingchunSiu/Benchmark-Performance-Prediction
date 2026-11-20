import json
from pathlib import Path
import modal

LOCAL=Path(__file__).resolve().parent if modal.is_local() else Path('/root/nonlinear')
app=modal.App('cs467-nonlinear-head-20261107')
volume=modal.Volume.from_name('cs467-public-outcomes-20261023')
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('torch==2.6.0+cpu',index_url='https://download.pytorch.org/whl/cpu')
       .pip_install('numpy==1.26.4','scipy==1.15.2','scikit-learn==1.6.1','joblib==1.4.2')
       .env({'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}))
if modal.is_local():image=image.add_local_dir(LOCAL,'/root/nonlinear',ignore=['*.log','figures','__pycache__'])


@app.function(image=image,cpu=4,memory=8192,timeout=3600,retries=0,max_containers=2,
              scaledown_window=5,volumes={'/runs':volume})
def work(stage,solver=''):
    import sys
    sys.path.insert(0,'/root/nonlinear')
    import research
    volume.reload()
    if stage=='fit':return research.fit_solver(solver,volume.commit)
    return getattr(research,stage)(volume.commit)


@app.local_entrypoint()
def main(stage: str='pipeline'):
    if stage=='pipeline':
        result={'prepare':work.remote('prepare')}
        calls={name:work.spawn('fit',name) for name in ['qwen17','qwen8']}
        result['fits']={name:call.get() for name,call in calls.items()}
        result['evaluation']=work.remote('evaluate');result['verification']=work.remote('verify')
        for name,value in result.items():(LOCAL/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'macro':result['evaluation']['macro'],'verification':result['verification']},indent=2))
    else:
        result=work.remote('fit',stage) if stage in ['qwen17','qwen8'] else work.remote(stage)
        (LOCAL/(stage+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps(result,indent=2,allow_nan=False))
