import json
from pathlib import Path
import modal

LOCAL=Path(__file__).resolve().parent
app=modal.App('cs467-single-model-transfer-20261024')
volume=modal.Volume.from_name('cs467-public-outcomes-20261023')
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('numpy==2.2.6','scipy==1.15.2','scikit-learn==1.6.1','joblib==1.4.2')
       .env({'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4'})
       .add_local_dir(LOCAL,'/root/experiment',ignore=['*.log','__pycache__']))

@app.function(image=image,cpu=4,memory=12288,timeout=1800,retries=0,volumes={'/runs':volume})
def experiment():
    import sys
    sys.path.insert(0,'/root/experiment')
    from experiment import run,sha
    volume.reload()
    p=json.loads(Path('/root/experiment/protocol.json').read_text())
    out=Path('/runs')/p['run_id']
    if (out/'results.json').exists(): return json.loads((out/'results.json').read_text())
    out.mkdir(parents=True,exist_ok=True)
    code=out/'code';code.mkdir(exist_ok=True)
    for name in ['experiment.py','remote_run.py','protocol.json']:
        (code/name).write_bytes((Path('/root/experiment')/name).read_bytes())
    (out/'code_sha256.json').write_text(json.dumps({f.name:sha(f) for f in code.iterdir()},indent=2))
    volume.commit()
    result=run(Path('/runs/cs467-public-outcomes-qwen3-20261023-v1'),Path('/runs/cs467-shared-assessor-20261023-v1'),out,p)
    volume.commit()
    return result

@app.local_entrypoint()
def main():
    result=experiment.remote()
    (LOCAL/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'completed':True,'report':str(LOCAL/'results.json')}))
