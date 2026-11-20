import json
from pathlib import Path
import modal

LOCAL=Path(__file__).resolve().parent
app=modal.App('cs467-math-swe-idbd-cpu-20261030')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
cache=modal.Volume.from_name('cs467-self-success-cache')
base=(modal.Image.debian_slim(python_version='3.11')
 .pip_install('torch==2.8.0','transformers==5.22.1','accelerate==1.12.0','numpy==2.2.6','pandas==2.2.3','pyarrow==19.0.1','math-verify[antlr4_13_2]==0.8.0','scikit-learn==1.6.1','scipy==1.15.2','joblib==1.4.2','numba==0.61.2')
 .env({'HF_HOME':'/cache/hf','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'6','MKL_NUM_THREADS':'6','PYTHONPATH':'/root/experiment'}))
cpu=base.add_local_dir(LOCAL,'/root/experiment',ignore=['*.log','__pycache__'])
@app.function(image=cpu,cpu=8,memory=24576,timeout=10800,volumes={'/runs':data,'/cache':cache})
def cpu_run(stage):
 import experiment
 data.reload();result=getattr(experiment,stage)(data.commit);data.commit();return result

@app.function(image=cpu,gpu='H100',cpu=8,memory=49152,timeout=3600,retries=0,max_containers=1,scaledown_window=5,volumes={'/runs':data,'/cache':cache})
def extract():
 import experiment
 data.reload();return experiment.extract(data.commit)

@app.local_entrypoint()
def main(stage:str='prepare'):
 if stage=='extract':result=extract.remote()
 else:result=cpu_run.remote(stage)
 if not stage.startswith('audit'):(LOCAL/f'{stage}.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))
