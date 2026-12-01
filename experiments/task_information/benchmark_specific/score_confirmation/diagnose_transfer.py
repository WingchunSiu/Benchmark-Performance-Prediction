"""Post-result, read-only feature/support audit; no fitting or new answers."""
import json
from pathlib import Path
import sys

import modal
if not modal.is_local():
    sys.path.insert(0, '/root/score_confirmation')
import runner


app = modal.App('cs467-score-confirmation-diagnostic')


@app.function(image=runner.image, cpu=4, memory=16384, timeout=1200,
              volumes=runner.volumes, max_containers=1, scaledown_window=2)
def audit():
    import sys
    sys.path.insert(0, '/root/score_confirmation')
    import joblib
    import numpy as np
    import study
    from core import read, sha, write

    runner.data.reload()
    study.check_lock()
    root = study.R
    source = np.load(root / 'source_arrays.npz')
    query = np.load(root / 'query_features.npy')
    metadata = read(root / 'query_metadata.json')
    suites = np.array([r['suite'] for r in metadata])
    prediction = dict(np.load(root / 'predictions.npz'))
    fit = read(root / 'fit.json')
    output = {}

    def stats(z):
        centroid = z.mean(axis=0)
        return dict(n=len(z), rms=float(np.sqrt(np.mean(z*z))),
                    centroid_rms=float(np.sqrt(np.mean(centroid*centroid))),
                    dimensions_mean_abs_gt3=int((np.abs(centroid)>3).sum()),
                    row_rms_median=float(np.median(np.sqrt(np.mean(z*z, axis=1)))))

    for budget in ['128', '2183']:
        folder = root / 'weights' / budget
        scaler = joblib.load(folder / 'scaler.joblib')
        split = np.load(folder / 'split.npz')
        zs = scaler.transform(source['features']).astype(np.float32)
        zq = scaler.transform(query).astype(np.float32)
        x = np.column_stack([zq, np.tile([0., 11/13, 0.], (len(zq), 1))]).astype(np.float32)
        choice = fit['selections'][budget]['logistic']['score']
        head = joblib.load(folder / f"logistic_{choice['config_value']}.joblib")
        saved = prediction[f'{budget}__logistic__score__s467']
        assert np.allclose(saved, head.predict_proba(x)[:, 1], atol=1e-12, rtol=1e-12)
        target = {}
        for suite in sorted(set(suites)):
            mask = suites == suite
            target[suite] = stats(zq[mask])
            target[suite]['logistic_score_mean_logit'] = float(head.decision_function(x[mask]).mean())
            target[suite]['prediction_ranges'] = {}
            for method in ['logistic', 'mlp']:
                for rule in ['score', 'nll']:
                    arrays = [prediction[f'{budget}__{method}__{rule}__s{seed}'][mask]
                              for seed in [467, 468, 469]]
                    target[suite]['prediction_ranges'][f'{method}_{rule}'] = dict(
                        mean_by_seed=[float(p.mean()) for p in arrays],
                        fraction_gt95_by_seed=[float((p>.95).mean()) for p in arrays],
                        min=float(np.min(arrays)), max=float(np.max(arrays)))
        output[budget] = dict(source_train=stats(zs[split['train']]),
                              source_dev=stats(zs[split['dev']]), targets=target)
    result = dict(scope='Post-result diagnostic only; registered predictions and outcomes unchanged.',
                  budgets=output, logistic_prediction_recomputation_matches=True,
                  source_anchor_cosines=read(root/'extract.json')['anchor_cosines'],
                  hashes=dict(predictions=sha(root/'predictions.npz'),
                              outcomes=sha(root/'outcomes.npz')),
                  causal_scope='Describes feature and forecast shift; does not isolate prompt, difficulty or domain causes.')
    write(root / 'transfer_diagnostic.json', result)
    runner.data.commit()
    return result


@app.local_entrypoint()
def main():
    result = audit.remote()
    (Path(__file__).resolve().parent / 'transfer_diagnostic.json').write_text(
        json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({b: {s: {k: v[k] for k in ['rms', 'centroid_rms', 'logistic_score_mean_logit']}
                         for s, v in r['targets'].items()}
                      for b, r in result['budgets'].items()}))
