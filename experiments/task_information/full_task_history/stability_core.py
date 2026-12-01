"""Small numerical helpers for the registered cached-feature stability study."""
import numpy as np
from scipy.stats import rankdata


def draws_within_groups(groups, count, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.flatnonzero(groups == g),
                                     (count, np.sum(groups == g)), replace=True)
                           for g in sorted(set(groups))], axis=1)


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def distribution(x):
    a = np.asarray(x, dtype=float)
    return {'mean': float(a.mean()), 'sd': float(a.std()),
            'median': float(np.median(a)), 'p025': float(np.quantile(a, .025)),
            'p975': float(np.quantile(a, .975)), 'min': float(a.min()), 'max': float(a.max())}


def matrix_metrics(y, p, groups):
    """Each leading probability dimension identifies a frozen predictor."""
    by_group = {}
    for g in sorted(set(groups)):
        use = groups == g
        yy, pp = y[use], p[..., use]
        npos, nneg = yy.sum(), (1 - yy).sum()
        assert npos > 0 and nneg > 0
        ranks = rankdata(pp, axis=-1)
        auc = (np.sum(ranks * yy, axis=-1) - npos * (npos + 1) / 2) / (npos * nneg)
        by_group[g] = {'nll': log_loss(yy, pp).mean(axis=-1),
                       'brier': ((pp - yy) ** 2).mean(axis=-1),
                       'auroc': auc, 'score_mae_pp': 100 * abs(pp.mean(axis=-1) - yy.mean()),
                       'bias_pp': 100 * (pp.mean(axis=-1) - yy.mean())}
    macro = {k: np.mean([v[k] for v in by_group.values()], axis=0)
             for k in next(iter(by_group.values()))}
    return macro, by_group


def weighted_auc(y, p, counts):
    """Binary AUC with ties and bootstrap multiplicities, one frozen score vector."""
    order = np.argsort(p, kind='stable')
    yy, pp, ww = y[order], p[order], counts[..., order]
    starts = np.r_[0, np.flatnonzero(np.diff(pp)) + 1]
    pos = np.add.reduceat(ww * yy, starts, axis=-1)
    neg = np.add.reduceat(ww * (1 - yy), starts, axis=-1)
    previous_neg = np.cumsum(neg, axis=-1) - neg
    denominator = pos.sum(axis=-1) * neg.sum(axis=-1)
    return np.divide(np.sum(pos * (previous_neg + .5 * neg), axis=-1), denominator,
                     out=np.full(denominator.shape, np.nan), where=denominator > 0)


def factorial_variance(values):
    """Exact empirical two-factor decomposition, population variance convention."""
    overall = values.mean(axis=(0, 1))
    a, b = values.mean(axis=1), values.mean(axis=0)
    interaction = values - a[:, None] - b[None, :] + overall
    result = {'training': np.mean((a - overall) ** 2, axis=0),
              'development': np.mean((b - overall) ** 2, axis=0),
              'interaction': np.mean(interaction ** 2, axis=(0, 1)),
              'total': np.var(values, axis=(0, 1))}
    error = np.max(abs(sum(result[k] for k in ['training', 'development', 'interaction']) - result['total']))
    assert error < 1e-12, error
    means = {k: float(v.mean()) for k, v in result.items()}
    return {'mean_variance': means, 'fraction': {k: means[k] / means['total'] if means['total'] else 0.
                                                for k in ['training', 'development', 'interaction']},
            'identity_max_error': float(error)}


def prediction_stability(p, baseline, groups):
    p = p.reshape(-1, p.shape[-1])
    probability_sd = p.std(axis=0)
    rank_sds, correlations, overlaps = [], [], []
    for g in sorted(set(groups)):
        at = groups == g
        pp, bb = p[:, at], baseline[at]
        ranks = rankdata(pp, axis=-1)
        br = rankdata(bb)
        rank_sds.extend((ranks / len(bb)).std(axis=0).tolist())
        a, b = ranks - ranks.mean(axis=1, keepdims=True), br - br.mean()
        correlations.append((a @ b) / np.sqrt(np.sum(a*a, axis=1) * np.sum(b*b)))
        k = len(bb) // 4
        mask = np.zeros(len(bb), dtype=bool)
        mask[np.argsort(bb, kind='stable')[:k]] = True
        selected = np.argsort(pp, axis=1, kind='stable')[:, :k]
        overlaps.append(mask[selected].mean(axis=1))
    return {'probability_sd_median': float(np.median(probability_sd)),
            'probability_sd_p90': float(np.quantile(probability_sd, .9)),
            'probability_sd_rms': float(np.sqrt(np.mean(probability_sd ** 2))),
            'rank_percentile_sd_median': float(np.median(rank_sds)),
            'rank_percentile_sd_p90': float(np.quantile(rank_sds, .9)),
            'within_subject_spearman': distribution(np.mean(correlations, axis=0)),
            'lowest_quartile_overlap': distribution(np.mean(overlaps, axis=0))}
