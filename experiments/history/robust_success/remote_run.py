"""Single-target probability prediction. Source artifacts remain read-only."""
import json
from pathlib import Path
import modal

LOCAL=Path(__file__).resolve().parent
app=modal.App('cs467-robust-success-20261024')
volume=modal.Volume.from_name('cs467-public-outcomes-20261023')
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('numpy==2.2.6','scipy==1.15.2','scikit-learn==1.6.1','joblib==1.4.2')
       .env({'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4'})
       .add_local_dir(LOCAL,'/root/study',ignore=['*.log','__pycache__']))

@app.function(image=image,cpu=1,memory=2048,timeout=180,volumes={'/runs':volume})
def inventory():
    from collections import Counter
    volume.reload()
    base=Path('/runs/cs467-public-outcomes-qwen3-20261023-v1')
    with (base/'records.jsonl').open() as f: rows=[json.loads(line) for line in f]
    return {'cached_fit_counts':dict(sorted(Counter(r['subject'] for r in rows if r['split']!='test').items())),
            'fields':list(rows[0]),'domains':dict(Counter(r['domain'] for r in rows)),
            'source_manifest':json.loads((base/'manifest.json').read_text())}

@app.function(image=image,cpu=4,memory=16384,timeout=3600,retries=0,volumes={'/runs':volume})
def cpu(stage):
    import sys
    sys.path.insert(0,'/root/study')
    from study import run
    volume.reload()
    result=run(stage)
    volume.commit()
    return result

@app.local_entrypoint()
def main(stage:str='inventory'):
    result=inventory.remote() if stage=='inventory' else cpu.remote(stage)
    (LOCAL/f'{stage}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
