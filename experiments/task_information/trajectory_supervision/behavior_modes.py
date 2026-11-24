"""Non-neural behavior modeling: subclassify historical outcomes, marginalize at test."""

import time
from pathlib import Path

import numpy as np
from data import EXEC, jsonl, load, read, sha
from fit import (
    CODE,
    config,
    digest,
    family_weights,
    nll,
    policy_features,
    readout,
    split,
    write,
)
from scoring import comparison, metrics
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from targets import blocks, descriptors, permutation
from threadpoolctl import threadpool_limits

K = 4


def mode_labels(z, y, train, dev, weight, seed) -> np.ndarray:
    modes = np.full(len(y), -1)
    for outcome in (0, 1):
        keep = y[train] == outcome
        pool = train[keep]
        km = KMeans(n_clusters=K, n_init=10, random_state=seed)  # pyright: ignore[reportArgumentType]
        clusters = km.fit(z[pool], sample_weight=weight[keep])
        at = dev[y[dev] == outcome]
        assert clusters.labels_ is not None
        modes[pool] = outcome * K + np.asarray(clusters.labels_)
        modes[at] = outcome * K + np.asarray(clusters.predict(z[at]))
    assert set(modes[train]) == set(range(2 * K)) and (modes[dev] >= 0).all()
    return modes


def marginal(softmax):
    return softmax[:, K:].sum(axis=1)


def fit_softmax(x, y, groups, train, dev, query, weight, labels, true_modes):
    values = []
    for c in (.0001, .001, .01):
        model = LogisticRegression(C=c * 600 / len(train), max_iter=3000, tol=1e-5)
        model.fit(x[train], labels[train], sample_weight=weight)
        np.testing.assert_array_equal(model.classes_, np.arange(2 * K))
        probs = model.predict_proba(x[dev])
        curve = nll(y[dev], marginal(probs))
        cost = np.mean([curve[groups[dev] == g].mean() for g in sorted(set(groups[dev]))])
        values.append((float(cost), c, model, probs))
    cost, c, model, probs = min(values, key=lambda q: q[0])
    marginal_y = np.where(y[dev] == 1, marginal(probs), 1 - marginal(probs))
    log_losses = -np.log(np.clip(probs[np.arange(len(dev)), true_modes[dev]] / np.maximum(marginal_y, 1e-10), 1e-10, 1))
    prior = np.bincount(labels[train], weights=weight, minlength=2*K).reshape(2, K)
    prior = (prior / prior.sum(axis=1, keepdims=True)).ravel()
    return marginal(model.predict_proba(x[query])), {'source_dev_nll': cost, 'c_ref': c,
            'dev_mode_ce_conditional_on_observed_outcome': float(log_losses.mean()),
            'dev_mode_prior_ce': float(-np.log(prior[true_modes[dev]]).mean()),
            'mode_counts': np.bincount(labels[train], minlength=2*K).tolist()}


def run_config():
    plan = read(CODE / 'modes_protocol.json')
    plan['files'] = {name: sha(CODE / name) for name in ('modes_protocol.json', 'behavior_modes.py', 'modes_remote.py',
                              'protocol.json', 'targets.py', 'fit.py', 'data.py', 'scoring.py')}
    return plan, config(), Path(plan['run'])


def fit(commit):
    plan, cfg, root = run_config()
    root.mkdir(parents=True, exist_ok=True)
    records, y, traces, info = load()
    cases, dev, query = split(records, cfg)
    assert np.isnan(y[query]).all() and set(traces).isdisjoint(query)
    start = time.time()
    er, lr, ans = root / 'registration.json', root / 'prediction_lock.json', root / 'predictions.npz'
    if lr.exists():
        old = read(lr)
        assert old['files'] == plan['files'] and old['prediction_sha256'] == sha(ans)
        return old
    registration = {'registered_unix': start, 'plan': plan, 'lineage': info, 'query_sha256': digest(query),
                    'train_sha256': {k: digest(v) for k, v in cases.items()}}
    if er.exists():
        old = read(er)
        assert {**registration, 'registered_unix': old['registered_unix']} == old
    else:
        write(er, registration)
        commit()
    raw = descriptors(records, traces)
    groups = np.array([r['group'] for r in records])
    policies = policy_features(records)
    prefill = np.load(EXEC / 'solver.npy').astype(np.float32)
    seed = cfg['train']['seed']
    saved, details = {}, {}
    with threadpool_limits(limits=4):
        for case, train in cases.items():
            w = family_weights(records, train)
            x = np.column_stack([StandardScaler().fit(prefill[train]).transform(prefill), policies])
            shape, text, mask, variance = blocks(raw, train, dev, groups)
            assert set(np.flatnonzero(mask)) == set(train) | set(dev)
            ordinals = permutation(train, y, groups, traces, seed)
            labels = {'shape_modes': mode_labels(shape, y, train, dev, w, seed),
                      'text_modes': mode_labels(np.column_stack([shape / np.sqrt(shape.shape[1]),
                                                                 text / np.sqrt(text.shape[1])]), y, train, dev, w, seed)}
            labels['text_modes_shuffled'] = labels['text_modes'][ordinals]
            pred, _, reference = readout(prefill, policies, y, groups, train, dev, query, w)
            saved[f'{case}__solver_linear'] = pred
            details[case] = {'solver_linear': reference, 'text_svd_variance': variance,
                             'shuffled_class_fraction': float(np.mean(labels['text_modes'][train] != labels['text_modes_shuffled'][train]))}
            for name, mode in labels.items():
                assert (mode[train] // K == y[train]).all()
                truth = labels['text_modes'] if name.endswith('_shuffled') else mode
                pred, diagnostics = fit_softmax(x, y, groups, train, dev, query, w, mode, truth)
                saved[f'{case}__{name}'] = pred
                details[case][name] = diagnostics
            print(f'{case} ready: {len(train)} historical prompts', flush=True)
    assert len(saved) == len(cases) * len(plan['methods'])
    assert all(np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all() for v in saved.values())
    np.savez(ans, **saved)
    result = {'locked_unix': time.time(), 'files': plan['files'], 'register_sha256': sha(er),
              'prediction_sha256': sha(ans), 'query_read': False, 'predictions': len(saved), 'fits': details}
    write(lr, result)
    commit()
    return result


def score(commit):
    plan, cfg, root = run_config()
    registration, lock = read(root / 'registration.json'), read(root / 'prediction_lock.json')
    ans = root / 'predictions.npz'
    assert lock['files'] == plan['files'] and lock['register_sha256'] == sha(root / 'registration.json')
    assert lock['prediction_sha256'] == sha(ans) and lock['query_read'] is False
    assert registration['registered_unix'] < lock['locked_unix'] < time.time()
    catalog = EXEC / 'records.jsonl'
    assert sha(catalog) == registration['lineage']['artifact_sha256'][str(catalog)]
    query = [r for r in jsonl(catalog) if r['role'] == 'query']
    assert digest([r['index'] for r in query]) == registration['query_sha256']
    expected = {f'{c}__{m}' for c in cfg['conditions'] for m in plan['methods']}
    with np.load(ans, allow_pickle=False) as f:
        assert set(f.files) == expected
        pred = {key: f[key] for key in expected}
    query_file = EXEC / 'query_outcomes.npz'
    assert read(EXEC / 'evaluation.json')['query_outcomes_sha256'] == sha(query_file)
    started = time.time()
    with np.load(query_file, allow_pickle=False) as f:
        y, samples = f['y'], f['samples']
    assert len(y) == len(samples) == len(query)
    suite = np.array([r['suite'] for r in query])
    group = np.array([r['group'] for r in query])
    rng = np.random.default_rng(cfg['train']['seed'])
    results = {c: {} for c in cfg['conditions']}
    for name, size in cfg['queries'].items():
        mask = suite == name
        assert mask.sum() == size
        take = {g: np.flatnonzero(group[mask] == g) for g in sorted(set(group[mask]))}
        freq = {g: rng.multinomial(len(ii), np.full(len(ii), 1 / len(ii)), size=cfg['bootstrap_draws'])
                for g, ii in take.items()}
        for case in cfg['conditions']:
            p = {m: pred[f'{case}__{m}'][mask] for m in plan['methods']}
            vals = {m: metrics(y[mask], pp, samples[mask], take) for m, pp in p.items()}
            pairs = {f'{a}_vs_{b}': comparison(y[mask], p[a], p[b], take, freq, vals[a], vals[b])
                     for a, b in plan['comparisons']}
            results[case][name] = {'metrics': vals, 'paired': pairs}
    aggregate = {'fit': lock, 'query_read_unix': started, 'results': results, 'status': plan['status']}
    write(root / 'evaluation.json', aggregate)
    commit()
    return aggregate
