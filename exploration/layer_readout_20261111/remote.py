import json
from pathlib import Path
import modal

LOCAL = Path(__file__).resolve().parent if modal.is_local() else Path('/root/layer_readout')
app = modal.App('cs467-layer-readout-20261111')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
cache = modal.Volume.from_name('cs467-self-success-cache')
image = (modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.6.0', 'transformers==4.51.3', 'numpy==1.26.4',
                 'safetensors==0.5.3', 'accelerate==1.6.0', 'huggingface-hub==0.30.2',
                 'scikit-learn==1.6.1', 'scipy==1.15.2', 'joblib==1.4.2')
    .env({'HF_HOME': '/cache/hf', 'HF_HUB_DISABLE_XET': '1',
          'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4',
          'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'DO_NOT_TRACK': '1'}))
if modal.is_local():
    image = image.add_local_dir(LOCAL, '/root/layer_readout', ignore=['*.log', '__pycache__', 'figures'])

@app.function(image=image, cpu=4, memory=16384, timeout=3600, retries=0,
              max_containers=1, scaledown_window=5, volumes={'/runs': data})
def cpu(stage):
    import sys
    sys.path.insert(0, '/root/layer_readout')
    from threadpoolctl import threadpool_limits
    import research
    data.reload()
    with threadpool_limits(limits=4):
        return getattr(research, stage)(data.commit)

@app.function(image=image, gpu='A100-80GB', cpu=8, memory=32768, timeout=3600,
              retries=0, max_containers=1, scaledown_window=5,
              volumes={'/runs': data, '/cache': cache})
def extract():
    import sys
    sys.path.insert(0, '/root/layer_readout')
    import research
    data.reload()
    return research.extract(data.commit)

@app.local_entrypoint()
def main(stage: str = 'pipeline'):
    if stage == 'pipeline':
        for name in ['prepare', 'extract', 'fit', 'evaluate', 'verify']:
            value = extract.remote() if name == 'extract' else cpu.remote(name)
            (LOCAL / (name + '.json')).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
            if name in ['prepare', 'extract', 'verify']:
                print(json.dumps({name: value}, indent=2, allow_nan=False))
            else:
                print(json.dumps({name: 'complete', 'selected_layer': value.get('selected_layer')}, allow_nan=False))
    else:
        value = extract.remote() if stage == 'extract' else cpu.remote(stage)
        (LOCAL / (stage + '.json')).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        print(json.dumps(value, indent=2, allow_nan=False))
