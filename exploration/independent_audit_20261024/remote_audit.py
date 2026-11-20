"""CPU only. Never modifies source run; returns aggregate report only."""
import json
from pathlib import Path
import modal

LOCAL = Path(__file__).resolve().parent
app = modal.App('cs467-independent-audit-20261024')
volume = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('numpy==2.2.6', 'scipy==1.15.2', 'scikit-learn==1.6.1', 'joblib==1.4.2')
         .env({'OPENBLAS_NUM_THREADS': '4', 'OMP_NUM_THREADS': '4'})
         .add_local_dir(LOCAL, '/root/audit', ignore=['*.log', '__pycache__']))

@app.function(image=image, cpu=4, memory=8192, timeout=1200, retries=0, volumes={'/runs': volume})
def audit():
    import sys
    sys.path.insert(0, '/root/audit')
    from audit_core import run, sha
    volume.reload()
    out = Path('/runs/cs467-independent-audit-20261024-v1')
    if (out/'audit_summary.json').exists():
        return json.loads((out/'audit_summary.json').read_text())
    result = run('/runs/cs467-shared-assessor-20261023-v1', out)
    code = out/'code'
    code.mkdir()
    for name in ['audit_core.py', 'remote_audit.py', 'protocol.json']:
        (code/name).write_bytes((Path('/root/audit')/name).read_bytes())
    (out/'code_sha256.json').write_text(json.dumps({p.name: sha(p) for p in code.iterdir()}, indent=2))
    volume.commit()
    return result

@app.local_entrypoint()
def main():
    result = audit.remote()
    (LOCAL/'audit_summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'completed': True, 'report': str(LOCAL/'audit_summary.json')}))
