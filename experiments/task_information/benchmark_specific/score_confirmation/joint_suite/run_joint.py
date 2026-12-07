"""Cached joint knowledge/code comparison; raw arrays and weights stay on Modal."""
import json
from pathlib import Path
import modal

HERE=Path(__file__).resolve().parent if modal.is_local() else Path('/root/joint_suite')
app=modal.App('cs467-joint-suite-comparison')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
work=modal.Volume.from_name('cs467-nonagentic-code-20261130')
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('numpy==1.26.4','scikit-learn==1.6.1','scipy==1.15.2','joblib==1.4.2')
       .env({'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}))
if modal.is_local():image=image.add_local_dir(HERE,'/root/joint_suite',ignore=['__pycache__','*.log'])

@app.function(image=image,cpu=4,memory=16384,timeout=3600,volumes={'/runs':data,'/work':work},max_containers=1,scaledown_window=2,retries=0)
def cpu(stage):
    import sys
    sys.path.insert(0,'/root/joint_suite')
    import study
    data.reload();work.reload()
    return getattr(study,stage)(work.commit)

@app.local_entrypoint()
def main(stage:str='audit'):
    for name in (['prepare','fit','evaluate'] if stage=='pipeline' else [stage]):
        result=cpu.remote(name)
        (HERE/(name+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'stage':name,'complete':True,'summary':result.get('summary',{})}),flush=True)
