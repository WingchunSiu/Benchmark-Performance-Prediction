"""CPU-only capacity and available-data audit before the larger training study."""
import json
from pathlib import Path
import modal

LOCAL=Path(__file__).resolve().parent if modal.is_local() else Path('/root/sample_scale')
app=modal.App('cs467-sample-sizing-20261107')
volume=modal.Volume.from_name('cs467-public-outcomes-20261023')
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('numpy==1.26.4','scipy==1.15.2','scikit-learn==1.6.1','joblib==1.4.2',
                    'pandas==2.2.3','pyarrow==19.0.1')
       .env({'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}))
if modal.is_local():image=image.add_local_dir(LOCAL,'/root/sample_scale',ignore=['*.log','__pycache__','figures'])

@app.function(image=image,cpu=4,memory=16384,timeout=1200,retries=0,scaledown_window=5,volumes={'/runs':volume})
def inspect_capacity():
    import sys
    sys.path.insert(0,'/root/sample_scale')
    import sizing
    volume.reload()
    result=sizing.inspect_capacity();sizing.write(sizing.OUT/'sizing.json',result);volume.commit();return result

@app.local_entrypoint()
def main():
    result=inspect_capacity.remote()
    (LOCAL/'sizing.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False))
