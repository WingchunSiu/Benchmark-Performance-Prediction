"""Score only after all registered predictions are locked and hash-verified."""

import time
from collections import Counter
from pathlib import Path

import numpy as np
from data import EXEC, jsonl, read, sha
from fit import config, digest, hashes, nll, write


def auc(y, p):
    """Weighted pairwise AUROC, including ties and legacy fractions."""
    y = np.atleast_2d(y)
    order = np.argsort(p, kind='stable')
    bins = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    pos = np.add.reduceat(y[:, order], bins, axis=1)
    neg = np.add.reduceat(1 - y[:, order], bins, axis=1)
    return auc_from_masses(pos, neg)


def auc_from_masses(pos, neg):
    pairs = pos.sum(1) * neg.sum(1)
    numerator = (pos * (neg.cumsum(1) - .5 * neg)).sum(1)
    return np.divide(numerator, pairs, out=np.full(len(pos), np.nan), where=pairs > 0)


def bootstrap_auc(y, p, frequencies):
    order = np.argsort(p, kind='stable')
    bins = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    pos = np.add.reduceat(frequencies[:, order] * y[None, order], bins, axis=1)
    neg = np.add.reduceat(frequencies[:, order] * (1 - y[None, order]), bins, axis=1)
    return auc_from_masses(pos, neg)


def single(y, p, samples):
    a = auc(y, p)[0]
    calibration = []
    for k in range(10):
        in_bin = np.minimum(9, (p * 10).astype(int)) == k
        if in_bin.any():
            calibration.append({'bin': k, 'n': int(in_bin.sum()), 'actual': float(y[in_bin].mean()),
                                'predicted': float(p[in_bin].mean())})
    return {'n': len(p), 'answer_samples': int(samples.sum()), 'nll': float(nll(y, p).mean()),
            'brier': float(np.mean(y * (1 - p)**2 + (1 - y) * p**2)),
            'auroc': float(a) if np.isfinite(a) else None, 'actual': float(y.mean()),
            'predicted': float(p.mean()), 'score_error_pp': 100 * abs(float((p - y).mean())),
            'score_bias_pp': 100 * float((p - y).mean()), 'reliability': calibration}


def metrics(y, p, samples, groups):
    result = single(y, p, samples)
    result['pooled_nll'] = result['nll']
    result['pooled_auroc'] = result['auroc']
    per = {g: single(y[ii], p[ii], samples[ii]) for g, ii in groups.items()}
    for key in ('nll', 'brier', 'auroc'):
        values = [m[key] for m in per.values() if m[key] is not None]
        result[key] = float(np.mean(values)) if values else None
    result['score_mae_pp'] = float(np.mean([m['score_error_pp'] for m in per.values()]))
    result['groups'] = per
    return result


def comparison(y, a, b, groups, frequencies, at_a, at_b):
    delta = nll(y, a) - nll(y, b)
    group_delta = [frequencies[g] @ delta[ii] / len(ii) for g, ii in groups.items()]
    auc_delta = [bootstrap_auc(y[ii], a[ii], frequencies[g]) - bootstrap_auc(y[ii], b[ii], frequencies[g])
                 for g, ii in groups.items() if 0 < y[ii].sum() < len(ii)]
    nll_dist = np.mean(group_delta, axis=0)
    if auc_delta:
        matrix = np.asarray(auc_delta)
        valid = np.isfinite(matrix).sum(0)
        auc_dist = np.nansum(matrix, axis=0)[valid > 0] / valid[valid > 0]
    else:
        auc_dist = []
    return {'nll_delta': at_a['nll'] - at_b['nll'], 'nll_ci95': np.quantile(nll_dist, [.025, .975]).tolist(),
            'auroc_delta': at_a['auroc'] - at_b['auroc'] if auc_delta else None,
            'auroc_ci95': np.quantile(auc_dist, [.025, .975]).tolist() if len(auc_dist) else None}


def run(commit):
    cfg = config()
    root = Path(cfg['run'])
    registration = root / 'registration.json'
    lock_file = root / 'prediction_lock.json'
    predictions = root / 'predictions.npz'
    lock = read(lock_file)
    assert lock['code'] == hashes() and sha(registration) == lock['registration_sha256']
    assert sha(predictions) == lock['prediction_sha256'] and lock['query_outcome_file_opened'] is False
    reg = read(registration)
    assert reg['registered_unix'] < lock['locked_unix'] < time.time()
    checked = reg['lineage']['artifact_sha256']
    assert sha(EXEC / 'records.jsonl') == checked[str(EXEC / 'records.jsonl')]
    records = [r for r in jsonl(EXEC / 'records.jsonl') if r['role'] == 'query']
    assert digest([r['index'] for r in records]) == lock['query_order_sha256'] == reg['query_order_sha256']
    assert Counter(r['suite'] for r in records) == cfg['queries']
    expected = {f'{case}__{method}' for case in cfg['conditions'] for method in cfg['methods']}
    with np.load(predictions, allow_pickle=False) as f:
        assert set(f.files) == expected
        pred = {k: f[k] for k in expected}
    assert all(len(p) == len(records) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all() for p in pred.values())
    started = time.time()
    source = EXEC / 'query_outcomes.npz'
    assert sha(source) == read(EXEC / 'evaluation.json')['query_outcomes_sha256']
    with np.load(source, allow_pickle=False) as f:
        y, samples = f['y'], f['samples']
    assert len(y) == len(samples) == len(records) and ((y >= 0) & (y <= 1)).all() and (samples > 0).all()
    rng = np.random.default_rng(cfg['train']['seed'])
    results = {case: {} for case in cfg['conditions']}
    suite = np.asarray([r['suite'] for r in records])
    group = np.asarray([r['group'] for r in records])
    for name in cfg['queries']:
        keep = suite == name
        g = group[keep]
        groups = {key: np.flatnonzero(g == key) for key in sorted(set(g))}
        freq = {k: rng.multinomial(len(ii), np.full(len(ii), 1 / len(ii)), size=cfg['bootstrap_draws'])
                for k, ii in groups.items()}
        for case in cfg['conditions']:
            local = {m: pred[f'{case}__{m}'][keep] for m in cfg['methods']}
            values = {m: metrics(y[keep], p, samples[keep], groups) for m, p in local.items()}
            pair = {f'{a}_vs_{b}': comparison(y[keep], local[a], local[b], groups, freq, values[a], values[b])
                    for a, b in cfg['comparisons']}
            results[case][name] = {'metrics': values, 'paired': pair}
    result = {'scope': cfg['status'], 'query_read_started_unix': started, 'fit': lock, 'results': results,
              'prediction_lock_sha256': sha(lock_file), 'query_outcomes_sha256': sha(source)}
    write(root / 'evaluation.json', result)
    commit()
    return result
