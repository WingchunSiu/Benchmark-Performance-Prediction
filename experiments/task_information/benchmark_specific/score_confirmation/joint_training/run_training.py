"""Registered joint BCE comparison, using cached official data on Modal."""
import json,sys
from pathlib import Path
import modal
HERE=Path(__file__).resolve().parent if modal.is_local() else Path('/root/score_confirmation/joint_training')
sys.path.insert(0,str(HERE.parent))
import runner
app=modal.App('cs467-joint-outcome-training')
work=modal.Volume.from_name('cs467-nonagentic-code-20261130')
volumes={**runner.volumes,'/work':work}
image=runner.image


def invoke(stage):
    import os
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    sys.path.insert(0,'/root/score_confirmation/joint_training')
    import training
    runner.data.reload();work.reload()
    return getattr(training,stage)(work.commit)

@app.function(image=image,cpu=4,memory=16384,timeout=3600,volumes=volumes,max_containers=1,scaledown_window=2,retries=0)
def cpu(stage):return invoke(stage)

@app.function(image=image,cpu=4,memory=24576,gpu='A100-80GB',timeout=10800,volumes=volumes,max_containers=1,single_use_containers=True,scaledown_window=2,retries=0)
def gpu(stage):return invoke(stage)

@app.local_entrypoint()
def main(stage:str='pipeline'):
    for name in (['prepare','fit','evaluate','verify'] if stage=='pipeline' else [stage]):
        result=(gpu if name=='fit' else cpu).remote(name)
        (HERE/(name+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'stage':name,'complete':True,'summary':result.get('summary',result.get('checks',{}))}),flush=True)
