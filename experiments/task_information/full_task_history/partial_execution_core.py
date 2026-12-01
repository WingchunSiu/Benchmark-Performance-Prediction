"""Boundary and metric helpers for partial-execution replay."""
import numpy as np
from sklearn.metrics import roc_auc_score


def prefix_payload(row, position, k):
    if k <= 0 or not row['prompt_tokens']:
        raise ValueError('Positive checkpoint and nonempty prompt required')
    if len(row['response_tokens']) <= k:
        return None
    return {'position': position, 'checkpoint': k,
            'prompt_tokens': list(row['prompt_tokens']),
            'prefix_tokens': list(row['response_tokens'][:k])}


def cohort(roles, lengths, k, role):
    return np.flatnonzero((np.asarray(roles) == role) & (np.asarray(lengths) > k))


def macro_weights(groups):
    groups = np.asarray(groups)
    unique = np.unique(groups)
    return np.array([1 / (len(unique) * np.sum(groups == g)) for g in groups])


def metrics(y, p, groups):
    from answer_state_core import binary_metrics
    details = {}
    for g in sorted(set(groups)):
        use = groups == g
        yy, pp = y[use], p[use]
        item = binary_metrics(yy, pp)
        bins, assignments = [], np.minimum(9, (pp * 10).astype(int))
        for b in range(10):
            at = assignments == b
            bins.append({'lo': b/10, 'hi': (b+1)/10, 'n': int(at.sum()),
                         'predicted': float(pp[at].mean()) if at.any() else None,
                         'observed': float(yy[at].mean()) if at.any() else None})
        details[g] = {**{k: float(v.mean()) for k, v in item.items()},
                      'n': int(use.sum()), 'observed': float(yy.mean()), 'predicted': float(pp.mean()),
                      'score_mae_pp': float(100*abs((pp-yy).mean())),
                      'bias_pp': float(100*(pp-yy).mean()),
                      'auroc': float(roc_auc_score(yy, pp)) if len(set(yy)) == 2 else None,
                      'calibration_bins': bins}
    names = ['nll', 'brier', 'accuracy', 'score_mae_pp', 'bias_pp']
    macro = {k: float(np.mean([v[k] for v in details.values()])) for k in names}
    aucs = [v['auroc'] for v in details.values()]
    macro['auroc'] = float(np.mean(aucs)) if all(v is not None for v in aucs) else None
    macro['micro_accuracy'] = float(np.mean((p >= .5) == y))
    return {'metrics': macro, 'groups': details}
