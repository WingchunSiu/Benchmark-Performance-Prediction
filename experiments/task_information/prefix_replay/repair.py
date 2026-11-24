"""Record the pre-extraction transformers-argument repair without changing the protocol."""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/prefix_replay')
app = modal.App('cs467-prefix-replay-repair')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = modal.Image.debian_slim(python_version='3.11').pip_install('numpy==1.26.4')
if modal.is_local():
    image = image.add_local_dir(HERE, '/root/prefix_replay', ignore=['__pycache__', '*.log'])


@app.function(image=image, cpu=2, memory=8192, timeout=600, max_containers=1,
              volumes={'/runs': data}, scaledown_window=5, retries=0)
def repair():
    import sys
    sys.path.insert(0, str(HERE))
    import study
    data.reload()
    root = study.R
    manifest = study.read(root / 'register.json')
    assert not any((root / name).exists() for name in ['extract.json', 'features.npz', 'fit.json', 'results.json'])
    old = manifest['code_sha256']
    new = study.code_hashes()
    assert old['study.py'] != new['study.py']
    assert old['runner.py'] == new['runner.py'] and old['protocol.json'] == new['protocol.json']
    record = {
        'repaired_unix': study.time.time(),
        'reason': 'Use torch_dtype for transformers 4.51.3; model loading failed before any forward pass.',
        'old_code_sha256': old, 'new_code_sha256': new,
        'protocol_unchanged': True, 'features_or_predictions_existed': False,
    }
    manifest['code_sha256'] = new
    manifest['runtime_repairs'] = manifest.get('runtime_repairs', []) + [record]
    study.write(root / 'register.json', manifest)
    study.write(root / 'repair.json', record)
    data.commit()
    return record


@app.local_entrypoint()
def main():
    result = repair.remote()
    (HERE / 'repair.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
