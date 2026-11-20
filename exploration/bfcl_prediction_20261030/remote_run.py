import json
from pathlib import Path
import modal

LOCAL = Path(__file__).resolve().parent
app = modal.App('cs467-bfcl-prediction-20261030')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
cache = modal.Volume.from_name('cs467-self-success-cache')
base = (modal.Image.debian_slim(python_version='3.11')
 .pip_install('torch==2.6.0','transformers==4.51.3','numpy==2.2.6','safetensors==0.5.3','accelerate==1.6.0','huggingface-hub==0.30.2')
 .env({'HF_HOME':'/cache/hf','HF_HUB_DISABLE_XET':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'6','MKL_NUM_THREADS':'6','PYTHONPATH':'/root/experiment'}))
cpu = (base.pip_install('scikit-learn==1.6.1','scipy==1.15.2','joblib==1.4.2')
 .add_local_dir(LOCAL,'/root/experiment',ignore=['*.log','__pycache__']))
gpu = base.add_local_dir(LOCAL,'/root/experiment',ignore=['*.log','__pycache__'])

@app.function(image=cpu,cpu=6,memory=24576,timeout=3600,volumes={'/runs':data,'/cache':cache})
def cpu_run(stage):
 import experiment
 data.reload()
 result=getattr(experiment,stage)(data.commit)
 data.commit()
 return result

@app.function(image=gpu,gpu='H100',cpu=8,memory=49152,timeout=3600,retries=0,max_containers=1,scaledown_window=5,volumes={'/runs':data,'/cache':cache})
def extract():
 import experiment
 data.reload()
 return experiment.extract(data.commit)

@app.local_entrypoint()
def main(stage:str='scout'):
 result=extract.remote() if stage=='extract' else cpu_run.remote(stage)
 if not stage.startswith('audit'):
  (LOCAL/f'{stage}.json').write_text(json.dumps(result,indent=2)+'\n')
 if stage=='evaluate':
  print(json.dumps({k:result[k] for k in ['metrics','comparisons','paired_identical_inputs','selected_representation','behavior','stratified']},indent=2))
 else:print(json.dumps(result,indent=2))
