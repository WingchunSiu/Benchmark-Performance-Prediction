"""1.7B cached-feature fitting stability; all row-level artifacts stay on Modal."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import modal

LOCAL = Path(__file__).resolve().parent
FILES = ['fit_stability.py', 'stability_core.py', 'stability_protocol.json', 'contracts.py']
app = modal.App('cs467-1b-fitting-stability')
volume = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('numpy==1.26.4', 'scipy==1.15.2', 'scikit-learn==1.6.1', 'joblib==1.4.2')
         .env({'OPENBLAS_NUM_THREADS': '4', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}))
for name in FILES:
    image = image.add_local_file(LOCAL / name, '/root/stability/' + name)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def source_data(protocol):
    import numpy as np
    from contracts import validate_payload
    source = Path(protocol['source'])
    manifest = read(source / 'manifest.json')
    hashes = {name: sha(source / name) for name in ['records.jsonl', 'solver.npy', 'fit_labels.npy',
                                                   'manifest.json', 'baseline_lock.json', 'baseline_predictions.npz']}
    for name, key in [('records.jsonl', 'records_sha256'), ('solver.npy', 'solver_sha256'),
                      ('fit_labels.npy', 'fit_labels_sha256')]:
        assert hashes[name] == manifest[key], name
    old = read(source / 'baseline_lock.json')
    assert hashes['baseline_predictions.npz'] == old['predictions_sha256']
    records = [json.loads(line) for line in (source / 'records.jsonl').read_text().splitlines()]
    assert [r['index'] for r in records] == list(range(len(records)))
    train = np.array([r['index'] for r in records if r['role'] == 'train'])
    dev = np.array([r['index'] for r in records if r['role'] == 'dev'])
    all_query = np.array([r['index'] for r in records if r['role'] == 'query'])
    mask = np.array([records[i]['suite'] == 'mmlu_covered' for i in all_query])
    query = all_query[mask]
    assert (len(train), len(dev), len(query)) == (2015, 168, 600)
    ids = lambda indices: {records[i]['payload']['task']['id'] for i in indices}
    assert len(ids(train)) == len(train) and len(ids(dev)) == len(dev) and len(ids(query)) == len(query)
    assert not ids(train) & ids(dev) and not (ids(train) | ids(dev)) & ids(all_query)
    for i in np.r_[train, dev, query]:
        payload = records[i]['payload']
        assert records[i]['family'] == 'mmlu' and payload['solver_revision'] == protocol['revision']
        assert hashlib.sha256(payload['task']['text'].encode()).hexdigest() == payload['task']['sha256']
        validate_payload(payload, payload['task'], {}, ids(all_query))
    y = np.load(source / 'fit_labels.npy')
    assert np.isnan(y[all_query]).all() and np.isin(y[np.r_[train, dev]], [0, 1]).all()
    raw = np.load(source / 'solver.npy')
    assert raw.shape == (len(records), 2048) and np.isfinite(raw).all()
    policy = np.array([[r['payload']['generation_policy']['temperature'],
                        np.log2(r['payload']['generation_policy']['max_new_tokens']) / 13,
                        int(r['payload']['generation_policy']['thinking'])] for r in records], dtype=np.float32)
    groups = np.array([r['group'] for r in records])
    assert set(groups[query]) == {'chemistry', 'engineering', 'math'}
    assert Counter(groups[query]) == {'chemistry': 200, 'engineering': 200, 'math': 200}
    previous = np.load(source / 'baseline_predictions.npz')['mmlu_only__s467__solver_linear'][mask]
    return source, records, train, dev, query, mask, raw, policy, groups, y, previous, hashes, old


def fit(protocol, code):
    import warnings
    import joblib
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from stability_core import draws_within_groups, log_loss
    started = time.time()
    dest = Path(protocol['destination'])
    current_code = {name: sha(code / name) for name in FILES}
    if (dest / 'fit_lock.json').exists():
        result = read(dest / 'fit_lock.json')
        assert result['code_sha256'] == current_code
        assert all(sha(dest / n) == h for n, h in result['artifacts_sha256'].items())
        return result
    source, records, train, dev, query, mask, raw, policy, groups, labels, previous, hashes, old = source_data(protocol)
    old_case = old['cases']['mmlu_only__s467']['models']['solver_linear']
    grid = np.array(protocol['fit']['C_reference_grid'])
    resampling = protocol['resampling']
    train_draws = draws_within_groups(groups[train], resampling['training_draws'], resampling['training_seed'])
    dev_draws = draws_within_groups(groups[dev], resampling['development_draws'], resampling['development_seed'])
    unique_counts = np.array([len(set(v)) for v in train_draws])
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'code').mkdir(exist_ok=True)
    for name in FILES:
        (dest / 'code' / name).write_bytes((code / name).read_bytes())
    preflight = {'registered_unix': time.time(), 'code_sha256': current_code, 'source_sha256': hashes,
                 'query_labels_read': False, 'counts': {'train': len(train), 'development': len(dev), 'query': len(query)},
                 'subject_counts': {role: dict(Counter(groups[ii])) for role, ii in [('train', train), ('dev', dev), ('query', query)]},
                 'actual_C_grid': (grid * protocol['fit']['reference_n'] / len(train)).tolist(),
                 'all_inputs_validated': True, 'protected_query_ids_excluded': True,
                 'train_unique_draw_counts': {'min': int(unique_counts.min()), 'mean': float(unique_counts.mean()), 'max': int(unique_counts.max())},
                 'baseline_source_selection': old_case}
    write(dest / 'preflight.json', preflight)
    volume.commit()
    np.savez(dest / 'resamples.npz', train_draws=train_draws, dev_draws=dev_draws,
             train_indices=train, dev_indices=dev, query_indices=query, query_mask=mask)
    T, V, C = len(train_draws), len(dev_draws), len(grid)
    dev_p = np.empty((T + 1, C, len(dev)))
    query_p = np.empty((T + 1, C, len(query)))
    train_nll = np.empty((T + 1, C))
    dev_weights = np.array([1/(len(set(groups[dev])) * np.sum(groups[dev] == g)) for g in groups[dev]])
    dw = np.array([np.bincount(d, minlength=len(dev)) * dev_weights for d in dev_draws])
    assert np.allclose(dw.sum(axis=1), 1)
    iteration_counts = []
    fits = 0
    for t in range(T + 1):
        ii = train if t == 0 else train[train_draws[t - 1]]
        scaler = StandardScaler().fit(raw[ii])
        transformed = scaler.transform(raw[np.r_[ii, dev, query]]).astype(np.float32)
        x = np.column_stack([transformed, policy[np.r_[ii, dev, query]]])
        bundle = {'scaler': scaler, 'models': []}
        for c, reference in enumerate(grid):
            model = LogisticRegression(C=reference * protocol['fit']['reference_n'] / len(ii), max_iter=3000, tol=1e-5)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                model.fit(x[:len(ii)], labels[ii], sample_weight=np.ones(len(ii), dtype=np.float32))
            assert not any(issubclass(w.category, ConvergenceWarning) for w in caught), (t, c)
            assert np.max(model.n_iter_) < 3000
            p = model.predict_proba(x)[:, 1]
            assert np.isfinite(p).all()
            train_nll[t, c] = float(log_loss(labels[ii], p[:len(ii)]).mean())
            dev_p[t, c] = p[len(ii):len(ii) + len(dev)]
            query_p[t, c] = p[len(ii) + len(dev):]
            bundle['models'].append(model)
            iteration_counts.append(int(np.max(model.n_iter_)))
            fits += 1
        joblib.dump(bundle, dest / f'fit_{t:02d}.joblib')
        if t == 0:
            base_scores = log_loss(labels[dev], dev_p[0]) @ dev_weights
            old_scores = np.array([v['source_dev_macro_nll'] for v in old_case['trials']])
            chosen = int(np.argmin(base_scores))
            replay = {'dev_loss_max_error': float(np.max(abs(base_scores - old_scores))),
                      'covered_prediction_max_error': float(np.max(abs(query_p[0, chosen] - previous))),
                      'selected_C_reference': float(grid[chosen])}
            assert replay['dev_loss_max_error'] < 1e-6 and replay['covered_prediction_max_error'] < 1e-6, replay
            assert grid[chosen] == old_case['selected_C_reference']
            print(json.dumps({'baseline_replay': replay}), flush=True)
        if t % 5 == 0:
            print(json.dumps({'training_resample': t, 'total_resamples': T, 'fits': fits,
                              'seconds': round(time.time() - started, 1)}), flush=True)
    dev_losses = log_loss(labels[dev], dev_p)
    original_scores = dev_losses @ dev_weights
    resampled_scores = np.einsum('tcn,jn->tjc', dev_losses, dw)
    original_choices = original_scores.argmin(axis=-1)
    resampled_choices = resampled_scores.argmin(axis=-1)
    c0 = int(original_choices[0])
    arms = {'baseline': query_p[0, c0], 'train_fixed_C': query_p[1:, c0],
            'dev_only': query_p[0, resampled_choices[0]],
            'train_reselect': query_p[np.arange(1, T + 1), original_choices[1:]],
            'joint': query_p[np.arange(1, T + 1)[:, None], resampled_choices[1:]]}
    averages = {name: p.reshape(-1, len(query)).mean(axis=0) for name, p in arms.items() if name != 'baseline'}
    np.savez_compressed(dest / 'predictions.npz', **arms, **{'average__' + k: v for k, v in averages.items()},
                        dev_grid=dev_p, query_grid=query_p, original_scores=original_scores,
                        resampled_scores=resampled_scores, original_choices=original_choices,
                        resampled_choices=resampled_choices, train_nll=train_nll)
    result = {'locked_unix': time.time(), 'query_labels_read': False, 'code_sha256': current_code,
              'source_sha256': hashes, 'baseline_replay': replay, 'preflight': preflight,
              'artifacts_sha256': {p.name: sha(p) for p in dest.glob('*.joblib')},
              'execution': {'fits': fits, 'fit_seconds': time.time() - started, 'gpu': 0,
                            'new_answers': 0, 'new_features': 0, 'max_optimizer_iterations': max(iteration_counts)},
              'penalty_choices': {'baseline': float(grid[c0]),
                  'dev_only': {str(v): int(np.sum(resampled_choices[0] == c)) for c, v in enumerate(grid)},
                  'train_reselect': {str(v): int(np.sum(original_choices[1:] == c)) for c, v in enumerate(grid)},
                  'joint': {str(v): int(np.sum(resampled_choices[1:] == c)) for c, v in enumerate(grid)}}}
    result['artifacts_sha256'].update({n: sha(dest / n) for n in ['predictions.npz', 'resamples.npz', 'preflight.json']})
    assert all(sha(source / n) == h for n, h in hashes.items())
    write(dest / 'fit_lock.json', result)
    volume.commit()
    return result


def evaluate(protocol, code):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from stability_core import distribution, factorial_variance, log_loss, matrix_metrics, prediction_stability, weighted_auc
    start = time.time()
    source, dest = Path(protocol['source']), Path(protocol['destination'])
    lock = read(dest / 'fit_lock.json')
    assert lock['query_labels_read'] is False and lock['locked_unix'] < start
    assert lock['code_sha256'] == {n: sha(code / n) for n in FILES}
    assert all(sha(dest / n) == h for n, h in lock['artifacts_sha256'].items())
    records = [json.loads(line) for line in (source / 'records.jsonl').read_text().splitlines()]
    indices = np.load(dest / 'resamples.npz')
    query = indices['query_indices']
    groups = np.array([records[i]['group'] for i in query])
    p = np.load(dest / 'predictions.npz')
    # Only now open outcomes; only the registered covered-domain slice is scored.
    outcomes_hash = sha(source / 'query_outcomes.npz')
    assert outcomes_hash == read(source / 'evaluation.json')['query_outcomes_sha256']
    y = np.load(source / 'query_outcomes.npz')['y'][indices['query_mask']]
    assert np.isin(y, [0, 1]).all() and len(y) == 600
    result = {'protocol': protocol, 'fit_lock': lock, 'query_outcomes_sha256': outcomes_hash,
              'arms': {}, 'averages': {}, 'verification': {}, 'scope': 'Fixed-pool bootstrap sensitivity and previously inspected covered-domain regression.'}
    baseline = p['baseline']
    baseline_metrics, baseline_groups = matrix_metrics(y, baseline, groups)
    result['baseline'] = {k: float(v) for k, v in baseline_metrics.items()}
    result['baseline']['groups'] = {g: {k: float(v) for k, v in vals.items()} for g, vals in baseline_groups.items()}
    assert abs(result['baseline']['nll'] - .6178282130695114) < 1e-6
    baseline_ranks = {}
    for g in sorted(set(groups)):
        at = groups == g
        assert abs(baseline_groups[g]['auroc'] - roc_auc_score(y[at], baseline[at])) < 1e-12
    counts = {}
    rng = np.random.default_rng(protocol['uncertainty']['query_bootstrap_seed'])
    B = protocol['uncertainty']['query_bootstrap_draws']
    for g in sorted(set(groups)):
        n = int(np.sum(groups == g))
        counts[g] = rng.multinomial(n, np.full(n, 1/n), size=B)

    def query_bootstrap(probability):
        entries = []
        for g in sorted(set(groups)):
            at = groups == g
            yy, pp, cc = y[at], probability[at], counts[g]
            entries.append({'nll': cc @ log_loss(yy, pp) / len(yy),
                            'brier': cc @ ((pp - yy)**2) / len(yy),
                            'auroc': weighted_auc(yy, pp, cc),
                            'score_mae_pp': 100*abs(cc @ (pp-yy)/len(yy))})
        return {k: np.mean([v[k] for v in entries], axis=0) for k in entries[0]}

    base_boot = query_bootstrap(baseline)
    grid = np.array(protocol['fit']['C_reference_grid'])
    result['candidate_grid'] = []
    for c, reference in enumerate(grid):
        mm, _ = matrix_metrics(y, p['query_grid'][0, c], groups)
        result['candidate_grid'].append({'C_reference': float(reference),
            'C_actual': float(reference * protocol['fit']['reference_n'] / 2015),
            'train_nll': float(p['train_nll'][0, c]), 'dev_nll': float(p['original_scores'][0, c]),
            'query': {k: float(v) for k, v in mm.items()}})
    for name in ['train_fixed_C', 'dev_only', 'train_reselect', 'joint']:
        probabilities = p[name]
        flat = probabilities.reshape(-1, len(y))
        metrics, per_group = matrix_metrics(y, flat, groups)
        result['arms'][name] = {'refit_or_choice_combinations': len(flat),
            'metrics': {k: distribution(v) for k, v in metrics.items()},
            'paired_delta': {k: distribution(v - baseline_metrics[k]) for k, v in metrics.items()},
            'groups': {g: {k: distribution(v) for k, v in vals.items()} for g, vals in per_group.items()},
            'stability': prediction_stability(flat, baseline, groups)}
        average = p['average__' + name]
        avg_metrics, avg_groups = matrix_metrics(y, average, groups)
        boot = query_bootstrap(average)
        variance = float(np.mean([flat[:, groups == g].var(axis=0).mean() for g in sorted(set(groups))]))
        brier_identity_error = abs(metrics['brier'].mean() - avg_metrics['brier'] - variance)
        assert brier_identity_error < 1e-12
        result['averages'][name] = {'metrics': {k: float(v) for k, v in avg_metrics.items()},
            'delta_vs_baseline': {k: float(v - baseline_metrics[k]) for k, v in avg_metrics.items()},
            'paired_query_ci95': {k: np.quantile(boot[k] - base_boot[k], [.025, .975]).tolist() for k in boot},
            'groups': {g: {k: float(v) for k, v in vals.items()} for g, vals in avg_groups.items()},
            'brier_variance_removed_vs_members': variance, 'brier_identity_error': float(brier_identity_error),
            'nll_improvement_vs_mean_member': float(metrics['nll'].mean() - avg_metrics['nll'])}
        print(json.dumps({'arm': name, 'average_nll': float(avg_metrics['nll']),
                          'average_auc': float(avg_metrics['auroc']),
                          'nll_delta_ci': result['averages'][name]['paired_query_ci95']['nll']}), flush=True)
    result['factorial_probability_variance'] = factorial_variance(p['joint'])
    joint_nll = matrix_metrics(y, p['joint'], groups)[0]['nll']
    result['factorial_nll_variance'] = factorial_variance(joint_nll)
    train = indices['train_indices']
    fit_y = np.load(source / 'fit_labels.npy')
    constants = np.zeros(len(y))
    for g in sorted(set(groups)):
        tr = [i for i in train if records[i]['group'] == g]
        constants[groups == g] = (fit_y[tr].sum() + .5) / (len(tr) + 1)
    const_metrics, _ = matrix_metrics(y, constants, groups)
    result['training_subject_constants'] = {k: float(v) for k, v in const_metrics.items()}
    result['constant_relative_nll'] = {'baseline': 1 - baseline_metrics['nll'] / const_metrics['nll'],
                                     **{k: 1-v['metrics']['nll']/const_metrics['nll'] for k,v in result['averages'].items()}}
    # Replay every development choice from saved scores independently of the fit loop.
    assert np.array_equal(p['original_choices'], p['original_scores'].argmin(axis=-1))
    assert np.array_equal(p['resampled_choices'], p['resampled_scores'].argmin(axis=-1))
    result['verification'] = {'baseline_replayed': True, 'group_auc_matches_sklearn': True,
        'fit_artifacts_unchanged': all(sha(dest / n) == h for n, h in lock['artifacts_sha256'].items()),
        'source_files_unchanged': all(sha(source / n) == h for n, h in lock['source_sha256'].items()),
        'choices_replayed': True, 'prediction_lock_before_query_labels': lock['locked_unix'] < start,
        'all_converged': True, 'brier_identities': True, 'factorial_identities': True}
    assert all(result['verification'].values())
    result['execution'] = {**lock['execution'], 'evaluation_seconds': time.time() - start}
    write(dest / 'results.json', result)
    volume.commit()
    return result


@app.function(image=image, cpu=4, memory=12288, timeout=3600,
              volumes={'/runs': volume}, max_containers=1, retries=0, scaledown_window=5)
def run(stage):
    import sys
    sys.path.insert(0, '/root/stability')
    volume.reload()
    code = Path('/root/stability')
    protocol = read(code / 'stability_protocol.json')
    if stage == 'fit':
        return fit(protocol, code)
    if stage == 'evaluate':
        return evaluate(protocol, code)
    raise ValueError(stage)


@app.local_entrypoint()
def main(stage: str = 'all'):
    if stage in ['fit', 'all']:
        result = run.remote('fit')
        write(LOCAL / 'stability_fit.json', result)
        print(json.dumps({'fit': result['execution'], 'choices': result['penalty_choices']}), flush=True)
    if stage in ['evaluate', 'all']:
        result = run.remote('evaluate')
        write(LOCAL / 'stability_results.json', result)
        print(json.dumps({'verification': result['verification'],
                          'variance': result['factorial_probability_variance'], 'execution': result['execution']}), flush=True)
