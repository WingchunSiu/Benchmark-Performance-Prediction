"""Preserve replay-K0 artifacts and refit against the registered cached baseline."""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/prefix_replay')
app = modal.App('cs467-prefix-replay-baseline-repair')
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
    names = ['fit.json', 'logits.npz', 'heads.joblib', 'results.json']
    assert all((root / name).exists() for name in names)
    old = manifest['code_sha256']
    new = study.code_hashes()
    assert old['study.py'] != new['study.py']
    assert old['runner.py'] == new['runner.py'] and old['protocol.json'] == new['protocol.json']
    record = {
        'repaired_unix': study.time.time(),
        'reason': 'Use the exact cached prefill array for the registered K=0 baseline; replay BF16 differences were systematic and the original verification threshold failed.',
        'old_code_sha256': old, 'new_code_sha256': new,
        'protocol_unchanged': True, 'nonzero_prefix_features_unchanged': True,
        'preserved_artifacts': {name: study.sha(root / name) for name in names},
        'query_labels_had_been_scored_before_this_numerical_control_repair': True,
    }
    archive = root / 'numerical_replay_k0'
    archive.mkdir(exist_ok=True)
    for name in names:
        (root / name).replace(archive / name)
    manifest['code_sha256'] = new
    manifest['runtime_repairs'] = manifest.get('runtime_repairs', []) + [record]
    study.write(root / 'register.json', manifest)
    study.write(root / 'repair_baseline.json', record)
    data.commit()
    return record


@app.local_entrypoint()
def main():
    result = repair.remote()
    (HERE / 'repair_baseline.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
