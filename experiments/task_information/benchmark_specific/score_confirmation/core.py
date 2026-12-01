"""Pure score-selection and evaluation helpers; no access to query outcomes in fitting."""
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).open()]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text)).casefold()


def score_metrics(y, p, groups):
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    assert len(y) == len(p) == len(groups) and len(y)
    assert np.isfinite(p).all() and np.isin(y, [0, 1]).all()
    clipped = np.clip(p, 1e-7, 1-1e-7)
    nll = -(y*np.log(clipped)+(1-y)*np.log1p(-clipped))
    per = {}
    for group in sorted(set(groups)):
        mask = groups == group
        per[str(group)] = dict(n=int(mask.sum()), actual=float(y[mask].mean()),
                              predicted=float(p[mask].mean()),
                              score_error_pp=float(100*abs(p[mask].mean()-y[mask].mean())),
                              nll=float(nll[mask].mean()))
    return dict(n=len(y), actual=float(y.mean()), predicted=float(p.mean()),
                bias_pp=float(100*(p.mean()-y.mean())),
                score_error_pp=float(100*abs(p.mean()-y.mean())),
                subject_mae_pp=float(np.mean([v['score_error_pp'] for v in per.values()])),
                nll=float(nll.mean()), macro_nll=float(np.mean([v['nll'] for v in per.values()])),
                brier=float(np.mean((p-y)**2)), groups=per)


def select_trial(trials, rule):
    # Do not use NLL as an implicit tie breaker when selecting score error.
    key = 'dev_subject_mae_pp' if rule == 'score' else 'dev_macro_nll'
    return min(trials, key=lambda row: (row[key], row['config_value'], row.get('epoch', 0)))


def balanced_subset(indices, groups, total, seed):
    indices, groups = np.asarray(indices), np.asarray(groups)
    assert 0 < total <= len(indices)
    if total == len(indices):
        return indices.copy()
    rng = np.random.default_rng(seed)
    categories = sorted(set(groups[indices]))
    pools = [rng.permutation(indices[groups[indices] == group]) for group in categories]
    result = []
    # Outcome-blind, roughly equal per source subject, nested for a fixed seed.
    for round_index in range(max(map(len, pools))):
        for pool in pools:
            if round_index < len(pool):
                result.append(int(pool[round_index]))
                if len(result) == total:
                    return np.asarray(result, dtype=np.int64)
    raise AssertionError('Insufficient source rows')


def primary_error(y, predictions, suite_ids, primary):
    """Mean per-run, per-suite absolute error, never an implicit ensemble."""
    return float(np.mean([100*abs(p[suite_ids==suite].mean()-y[suite_ids==suite].mean())
                          for p in predictions for suite in primary]))


def paired_interval(y, first, second, suites, groups, primary, draws=2000, seed=4671128):
    rng = np.random.default_rng(seed)
    buckets = [np.flatnonzero((suites == suite) & (groups == group))
               for suite in primary for group in sorted(set(groups[suites==suite]))]
    deltas = []
    for _ in range(draws):
        sample = np.concatenate([rng.choice(ids, len(ids), replace=True) for ids in buckets])
        yy, ss = y[sample], suites[sample]
        a = primary_error(yy, [p[sample] for p in first], ss, primary)
        b = primary_error(yy, [p[sample] for p in second], ss, primary)
        deltas.append(a-b)
    return dict(delta_pp=primary_error(y, first, suites, primary)-primary_error(y, second, suites, primary),
                ci95=np.quantile(deltas, [.025,.975]).tolist(),
                interpretation='Paired question bootstrap conditional on source pool and three fitted seeds; not across-benchmark or training-population uncertainty.')
