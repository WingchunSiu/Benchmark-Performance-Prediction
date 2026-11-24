"""Read-only numerical diagnostics for the K=0 source-baseline control."""
import json
from pathlib import Path

import modal
import numpy as np

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/prefix_replay')
app = modal.App('cs467-prefix-replay-diagnostics')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = modal.Image.debian_slim(python_version='3.11').pip_install('numpy==1.26.4')
if modal.is_local():
    image = image.add_local_dir(HERE, '/root/prefix_replay', ignore=['__pycache__', '*.log'])


@app.function(image=image, cpu=2, memory=8192, timeout=600, max_containers=1,
              volumes={'/runs': data}, scaledown_window=5, retries=0)
def diagnose():
    import sys
    sys.path.insert(0, str(HERE))
    import study
    data.reload()
    role, cats = study.roles(), study.categories()
    cached = np.load(study.S / 'qwen17/logits.npz')['mixed__final_logistic']
    replay = np.load(study.R / 'logits.npz')['k0']
    delta = np.abs(cached - replay)
    result = {'query_outcomes_read': False}
    for name, mask in {'all': np.ones(len(role), dtype=bool), 'train': role == 'train',
                       'dev': role == 'dev', 'test': role == 'test'}.items():
        result[name] = {
            'n': int(mask.sum()), 'mean': float(delta[mask].mean()),
            'quantiles': np.quantile(delta[mask], [0, .5, .9, .95, .99, .995, 1]).tolist(),
            'above_005': int((delta[mask] > .05).sum()),
        }
    result['per_category'] = {cat: {'max': float(delta[cats == cat].max()),
                                    'p99': float(np.quantile(delta[cats == cat], .99))}
                              for cat in sorted(set(cats))}
    return result


@app.local_entrypoint()
def main():
    result = diagnose.remote()
    (HERE / 'diagnostics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
