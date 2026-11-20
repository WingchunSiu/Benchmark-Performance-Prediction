import json
import os
from pathlib import Path
import modal

LOCAL=Path(__file__).resolve().parent if modal.is_local() else Path('/root/assessor')
app=modal.App('cs467-strong-assessor-20261114')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('numpy==1.26.4','scipy==1.15.2','scikit-learn==1.6.1')
       .env({'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'}))
if modal.is_local():image=image.add_local_dir(LOCAL,'/root/assessor',ignore=['*.log','__pycache__','figures'])

@app.function(image=image,cpu=4,memory=8192,timeout=3600,max_containers=1,
              volumes={'/runs':data},retries=0,scaledown_window=5)
def stage(name):
    import sys
    sys.path.insert(0,'/root/assessor')
    import core
    data.reload()
    return getattr(core,name)(data.commit)

@app.function(image=image,cpu=2,memory=4096,timeout=7200,max_containers=1,
              volumes={'/runs':data},retries=0,scaledown_window=5,
              secrets=[modal.Secret.from_dict({'OPENAI_API_KEY':os.environ.get('OPENAI_API_KEY','')})])
def infer():
    import sys
    sys.path.insert(0,'/root/assessor')
    import core
    data.reload()
    return core.infer(data.commit)

@app.local_entrypoint()
def main(stage_name: str='pipeline'):
    for name in (['prepare','infer','evaluate'] if stage_name=='pipeline' else [stage_name]):
        result=infer.remote() if name=='infer' else stage.remote(name)
        (LOCAL/(name+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'stage':name,'summary':result.get('summary',result)},allow_nan=False),flush=True)
