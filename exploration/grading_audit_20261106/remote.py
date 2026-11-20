"""CPU-only audit of existing training/development outcomes; no old files changed."""
import json
from pathlib import Path

import modal

LOCAL = Path(__file__).resolve().parent
app = modal.App('cs467-grading-audit-20261106')
volume = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('numpy==2.2.6', 'math-verify[antlr4_13_2]==0.8.0',
                      'latex2sympy2_extended==1.10.2', 'sympy==1.14.0',
                      'scikit-learn==1.6.1', 'scipy==1.15.2', 'joblib==1.4.2')
         .add_local_dir(LOCAL, '/root/audit', ignore=['__pycache__', '*.log', '*.png', '*.svg']))


@app.function(image=image, cpu=2, memory=4096, timeout=1800, volumes={'/runs': volume})
def run(stage, offset=0):
    import sys
    sys.path.insert(0, '/root/audit')
    import audit
    volume.reload()
    if stage == 'inspect':
        return audit.inspect(offset)
    if stage == 'controls':
        return audit.controls()
    return getattr(audit, stage)(volume.commit)


@app.local_entrypoint()
def main(stage: str = 'audit', offset: int = 0):
    result = run.remote(stage, offset)
    if stage in ['inspect', 'controls']:
        print(json.dumps(result, indent=2))
    else:
        (LOCAL / (stage + '.json')).write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))
