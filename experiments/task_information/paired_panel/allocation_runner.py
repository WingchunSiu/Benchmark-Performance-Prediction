"""Run a fixed-budget allocation diagnostic on audited core fit rows only."""
import hashlib
import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/core_panel')
if not modal.is_local():
    sys.path.insert(0, str(HERE))
import core_runner as core

app = modal.App('cs467-mmlu-core-label-allocation')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('numpy==2.2.6', 'scipy==1.15.2', 'scikit-learn==1.6.1')
         .env({'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OMP_NUM_THREADS': '4'}))
CODE = ('allocation.json', 'allocation_runner.py', 'core_runner.py', 'audit.py')
if modal.is_local():
    for name in CODE:
        image = image.add_local_file(HERE / name, str(Path('/root/core_panel') / name))
    image = image.add_local_file(HERE.parent.parent / 'coverage_readouts/training_scale/collection.json',
                                 '/root/scale_collection.json')
ARMS = ('target_only', 'paired', 'distributed')


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def metrics(y, z):
    import numpy as np
    from scipy.special import expit
    from sklearn.metrics import roc_auc_score

    p = expit(z)
    return {'nll': float(np.mean(np.logaddexp(0, z) - y * z)),
            'auroc': float(roc_auc_score(y, z)), 'brier': float(np.mean((p - y)**2)),
            'bias_pp': float(100 * np.mean(p - y))}


def trial(x, target, auxiliary, subject, t, d, v, e, design):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rho = design['rho']
    assert not set(t) & set(d) and len(t) == len(d)
    assert not set(e) & (set(t) | set(d) | set(v))
    scaler = StandardScaler().fit(x[t])
    sx = scaler.transform(x)
    one = sx * np.sqrt(1 + rho**2)
    take = lambda idx, sign: np.c_[sx[idx], sign * rho * sx[idx], np.full(len(idx), 100 * sign)]

    def fit(xx, yy, c, weights=None):
        m = LogisticRegression(C=c, solver='lbfgs', max_iter=500, tol=1e-6)
        m.fit(xx, yy, sample_weight=weights)
        assert m.n_iter_[0] < m.max_iter
        return m

    candidates = []
    vv = subject[v]
    yv = target[v]
    for c in design['c_grid']:
        m = fit(one[t], target[t], c)
        z = m.decision_function(one[v])
        nll = np.logaddexp(0, z) - yv * z
        candidates.append((np.mean([nll[vv == s].mean() for s in sorted(set(vv))]), c, m))
    _, chosen, base = min(candidates, key=lambda s: s[:2])
    preds = {'target_only': base.decision_function(one[e])}
    for name, idx in [('paired', t), ('distributed', d)]:
        weight = np.full(2 * len(t), .5)
        m = fit(np.vstack([take(t, -1), take(idx, 1)]), np.r_[target[t], auxiliary[idx]], chosen, weight)
        preds[name] = m.decision_function(take(e, -1))
    return chosen, preds


@app.function(image=image, volumes={'/runs': core.volume}, cpu=4, memory=4096, timeout=600,
              scaledown_window=5, retries=0)
def run():
    import numpy as np

    core.volume.reload()
    design = core.load(HERE / 'allocation.json')
    root = Path(design['output'])
    root.mkdir(parents=True, exist_ok=True)
    assert not (root / 'report.json').exists(), 'Completed diagnostic; do not rerun in place'
    pairs, audit = core.verified()
    ix = np.array([r[0] for r in pairs])
    role, subject, canon = (np.array([r[j] for r in pairs]) for j in (1, 2, 3))
    a, b = (np.array([r[j] for r in pairs]) for j in (4, 5))
    fx = core.LATEST / 'execution'
    features = fx / 'solver.npy'
    feature_sha = sha(features)
    assert feature_sha == core.load(fx / 'manifest.json')['solver_sha256']
    x = np.load(features, mmap_mode='r')[ix].astype(np.float64)
    assert len(x) == 2183 and np.isfinite(x).all() and len(set(canon)) == len(x)
    subjects = sorted(set(subject))
    assert subjects == ['chemistry', 'engineering', 'math']
    folds = {}
    for j, s in enumerate(subjects):
        test = np.flatnonzero((role == 'train') & (subject == s))
        dev = np.flatnonzero((role == 'dev') & (subject != s))
        assert not np.any(subject[dev] == s)
        for seed in design['seeds']:
            t, d = [], []
            for k, other in enumerate(subjects):
                if other != s:
                    pool = np.flatnonzero((role == 'train') & (subject == other))
                    draw = np.random.default_rng([seed, j, k]).permutation(pool)
                    half = len(draw) // 2
                    t.extend(draw[:half]); d.extend(draw[half:2 * half])
            folds[s, seed] = (np.array(t), np.array(d), dev, test)
    registered = {'registered_unix': time.time(), 'code_sha256': {n: sha(HERE / n) for n in CODE},
                  'feature_sha256': feature_sha, 'source_sha256': audit['provenance'],
                  'ids': {f'{s}/{seed}': {k: canon[v].tolist() for k, v in zip(('T', 'D', 'dev', 'heldout'), idxs)}
                          for (s, seed), idxs in folds.items()}}
    p = root / 'register.json'
    if p.exists():
        old = core.load(p); registered['registered_unix'] = old['registered_unix']
        assert registered == old and not (root / 'locked_predictions.npz').exists()
    else:
        save(p, registered); core.volume.commit()
    # A withheld row is never present in either labels argument received by trial.
    zs, selected = {}, {}
    for (s, seed), idxs in folds.items():
        t, d, dev, test = idxs
        y_target, y_aux = np.full(len(a), -1), np.full(len(b), -1)
        y_target[np.r_[t, dev]] = a[np.r_[t, dev]]
        y_aux[np.r_[t, d]] = b[np.r_[t, d]]
        assert np.all(y_target[test] == -1) and np.all(y_aux[test] == -1)
        c, zs[s, seed] = trial(x, y_target, y_aux, subject, *idxs, design)
        selected[f'{s}/{seed}'] = {'C': c, 'n_target': len(t), 'n_auxiliary_per_joint_arm': len(d),
                                   'dev_items': len(dev), 'evaluation_items': len(test)}
        print(f'{s}/{seed} fitted with C={c}', flush=True)
    archive = root / 'locked_predictions.npz'
    np.savez(archive, **{f'{s}/{seed}/{m}': z for (s, seed), so in zs.items() for m, z in so.items()})
    lock = {'locked_unix': time.time(), 'predictions_sha256': sha(archive), 'folds': selected}
    save(root / 'lock.json', lock); core.volume.commit()
    per_fold, effect = {}, {k: {} for k in ('paired-distributed', 'paired-target_only', 'distributed-target_only')}
    assert sha(archive) == lock['predictions_sha256']
    still_locked = np.load(archive)
    for s in subjects:
        yy = a[(role == 'train') & (subject == s)]
        per_fold[s], loss = {}, {}
        for name in ARMS:
            z = [still_locked[f'{s}/{seed}/{name}'] for seed in design['seeds']]
            met = [metrics(yy, z0) for z0 in z]
            per_fold[s][name] = {k: float(np.mean([m[k] for m in met])) for k in met[0]}
            loss[name] = np.mean([np.logaddexp(0, z0) - yy * z0 for z0 in z], axis=0)
        for k in effect:
            u, v = k.split('-'); effect[k][s] = loss[u] - loss[v]
    rng = np.random.default_rng(467)
    contrasts = {}
    for key, mapping in effect.items():
        delta = [mapping[s] for s in subjects]
        boot = [d[rng.integers(len(d), size=(design['bootstrap_reps'], len(d)))].mean(1) for d in delta]
        contrasts[key] = {'delta_nll': float(np.mean([d.mean() for d in delta])),
                          'ci95': np.quantile(np.mean(boot, axis=0), [.025, .975]).tolist(),
                          'per_subject': {s: float(mapping[s].mean()) for s in subjects}}
    report = {'registration_sha256': sha(p), 'lock': lock, 'results': per_fold, 'contrasts': contrasts,
              'scored_unix': time.time(), 'protected_rows_used': 0, 'generated_tokens': 0,
              'scope': design['status']}
    save(root / 'report.json', report); core.volume.commit()
    return report


@app.local_entrypoint()
def main():
    report = run.remote()
    save(HERE / 'allocation_results.json', report)
    print(json.dumps(report['contrasts'], indent=2))
