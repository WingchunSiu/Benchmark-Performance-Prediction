"""Run a CPU-only identity audit; keep raw Marin traces off the local machine."""
import hashlib
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/paired_panel')
MOUNT = Path('/runs')
PROTECTED = MOUNT / 'cs467-general-task-prediction-20261119-v1/design/data_manifest.json'
OUTPUT = MOUNT / 'cs467-marin-paired-audit-20261119-v1/identity_audit.json'
app = modal.App('cs467-marin-paired-audit')
volume = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = modal.Image.debian_slim(python_version='3.11')
if modal.is_local():
    image = image.add_local_dir(HERE, str(Path('/root/paired_panel')), ignore=['__pycache__', '*.log', 'identity_audit.json'])


@app.function(image=image, volumes={str(MOUNT): volume}, cpu=2, memory=2048, timeout=420, scaledown_window=5)
def run():
    import sys
    sys.path.insert(0, str(HERE))
    from audit import audit

    volume.reload()
    manifest = PROTECTED.read_bytes()
    result = audit(json.loads(manifest))
    result['protected_manifest'] = str(PROTECTED)
    result['protected_manifest_sha256'] = hashlib.sha256(manifest).hexdigest()
    result['audit_code_sha256'] = hashlib.sha256((HERE / 'audit.py').read_bytes()).hexdigest()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    volume.commit()
    return result


@app.local_entrypoint()
def main():
    result = run.remote()
    (HERE / OUTPUT.name).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({s: {k: v for k, v in vals.items() if k != 'per_model'}
                      for s, vals in result['coverage'].items()}, indent=2))
