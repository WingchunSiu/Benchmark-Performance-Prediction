"""Probability and benchmark-score metrics for deterministic and fractional outcomes."""
import numpy as np
from sklearn.metrics import roc_auc_score


def nll(y, p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=np.float64)
    return -y * np.log(p) - (1 - y) * np.log(1 - p)


def brier(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return y * (1 - p)**2 + (1 - y) * p**2


def macro_nll(y, p, groups):
    groups = np.asarray(groups)
    return float(np.mean([nll(y[groups == group], p[groups == group]).mean()
                          for group in sorted(set(groups))]))


def bernoulli_kl(p, q):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    q = np.clip(np.asarray(q, dtype=np.float64), 1e-6, 1 - 1e-6)
    return p * (np.log(p) - np.log(q)) + (1 - p) * (np.log1p(-p) - np.log1p(-q))


def symmetric_bernoulli_kl(p, q):
    return .5 * (bernoulli_kl(p, q) + bernoulli_kl(q, p))


def metric(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    weights = np.r_[y, 1 - y]
    auc = None
    if 0 < y.sum() < len(y):
        auc = float(roc_auc_score(np.r_[np.ones(len(y)), np.zeros(len(y))],
                                  np.r_[p, p], sample_weight=weights))
    return {'n': len(y), 'nll': float(nll(y, p).mean()), 'brier': float(brier(y, p).mean()),
            'auroc': auc, 'actual': float(y.mean()), 'predicted': float(p.mean()),
            'bias_pp': float(100 * (p.mean() - y.mean())),
            'score_error_pp': float(100 * abs(p.mean() - y.mean()))}


def suite_metric(y, p, groups):
    groups = np.asarray(groups)
    per = {group: metric(y[groups == group], p[groups == group]) for group in sorted(set(groups))}
    aucs = [value['auroc'] for value in per.values() if value['auroc'] is not None]
    return {'n': len(y), 'nll': float(np.mean([value['nll'] for value in per.values()])),
            'brier': float(np.mean([value['brier'] for value in per.values()])),
            'auroc': float(np.mean(aucs)) if aucs else None,
            'actual': float(y.mean()), 'predicted': float(p.mean()),
            'bias_pp': float(100 * (p.mean() - y.mean())),
            'score_mae_pp': float(np.mean([value['score_error_pp'] for value in per.values()])),
            'groups': per}
