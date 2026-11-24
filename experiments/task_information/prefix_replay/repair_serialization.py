"""Record the post-extraction version-string serialization repair."""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/prefix_replay')
app = modal.App('cs467-prefix-replay-serialization-repair')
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
    assert (root / 'extract.json').exists() and (root / 'features.npz').exists()
    assert not any((root / name).exists() for name in ['fit.json', 'results.json'])
    old = manifest['code_sha256']
    new = study.code_hashes()
    assert old['study.py'] != new['study.py']
    assert old['runner.py'] == new['runner.py'] and old['protocol.json'] == new['protocol.json']
    record = {
        'repaired_unix': study.time.time(),
        'reason': 'Serialize the torch version as a plain string for local export; extraction completed before local deserialization failed.',
        'old_code_sha256': old, 'new_code_sha256': new,
        'protocol_unchanged': True, 'features_existed': True, 'predictions_existed': False,
    }
    manifest['code_sha256'] = new
    manifest['runtime_repairs'] = manifest.get('runtime_repairs', []) + [record]
    study.write(root / 'register.json', manifest)
    study.write(root / 'repair_serialization.json', record)
    data.commit()
    return record


@app.local_entrypoint()
def main():
    result = repair.remote()
    (HERE / 'repair_serialization.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
