"""Read-only prediction diagnostics after metric verification."""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/benchmark_specific')
app = modal.App('cs467-benchmark-specific-diagnostics-20261120')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = modal.Image.debian_slim(python_version='3.11').pip_install('numpy==1.26.4', 'scikit-learn==1.6.1')
if modal.is_local():
    image = image.add_local_dir(HERE, '/root/benchmark_specific', ignore=['__pycache__', '*.log'])


@app.function(image=image, cpu=2, memory=4096, timeout=600, max_containers=1,
              volumes={'/runs': data}, scaledown_window=5, retries=0)
def diagnose():
    import sys
    sys.path.insert(0, str(HERE))
    import numpy as np
    import study as S
    data.reload()
    S.check()
    assert S.read(S.R / 'verification.json')['all_passed']
    records = S.catalog()
    query = [row for row in records if row['role'] == 'query']
    suites = np.array([row['suite'] for row in query])
    _, predictions = S.load_predictions()
    results = S.read(S.R / 'results.json')
    entries = []
    for method in S.METHODS:
        for suite in S.OFFICIAL:
            mask = suites == suite
            scope = S.scope_for_suite(suite)
            values = []
            for seed in S.SEEDS:
                prediction = predictions[f'{scope}__s{seed}__{method}'][mask]
                metric = next(rep for rep in results['metrics'][method][suite]['specific'] if rep['seed'] == seed)
                values.append({'seed': seed, 'prediction_std': float(prediction.std()),
                               'prediction_min': float(prediction.min()), 'prediction_max': float(prediction.max()),
                               'exact_unique': int(len(np.unique(prediction))), 'nll': metric['nll']})
            entries.append({'method': method, 'suite': suite, 'seeds': values,
                            'nll_range': [min(value['nll'] for value in values), max(value['nll'] for value in values)]})
    result = {'cells': entries,
              'summary': {'cells': len(entries), 'new_solver_rollouts': 0}}
    S.write(S.R / 'diagnostics.json', result)
    data.commit()
    return result


@app.local_entrypoint()
def main():
    result = diagnose.remote()
    (HERE / 'diagnostics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'summary': result['summary']}, indent=2), flush=True)
