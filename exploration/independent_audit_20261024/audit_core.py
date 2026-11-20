"""Read-only audit of completed assessor artifacts; all arrays stay on Modal."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm
from threadpoolctl import threadpool_limits


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def losses(p, y):
    p = np.clip(p, 1e-7, 1-1e-7)
    return -y*np.log(p)-(1-y)*np.log1p(-p)


def fit_calibration(z, y, offset_only=False):
    # Same bounds/objective as the original; analytic gradient for resampling.
    def fg(v):
        a, b = (1., v[0]) if offset_only else v
        t = a*z+b
        e = expit(t)-y
        g = [e.mean()] if offset_only else [(e*z).mean(), e.mean()]
        return float(np.mean(np.logaddexp(0, t)-y*t)), np.asarray(g)
    initial = [0.] if offset_only else [1., 0.]
    bounds = [(-5, 5)] if offset_only else [(.1, 5), (-5, 5)]
    fit = minimize(fg, initial, jac=True, bounds=bounds, method='L-BFGS-B',
                   options={'ftol': 1e-12, 'gtol': 1e-8, 'maxiter': 500})
    if not fit.success:
        raise RuntimeError(fit.message)
    return np.array([1., fit.x[0]]) if offset_only else fit.x


def paired_summary(d, rng, draws=3000):
    d = np.asarray(d)
    bs = np.array([d[rng.integers(len(d), size=len(d))].mean() for _ in range(draws)])
    sd = float(d.std(ddof=1))
    k = norm.ppf(.975)+norm.ppf(.8)
    return {'mean': float(d.mean()), 'ci95': np.quantile(bs, [.025, .975]).tolist(),
            'question_sd': sd, 'n': len(d),
            'normal_approx_80pct_mde': float(k*sd/np.sqrt(len(d))),
            'normal_approx_n_for_0_002': int(np.ceil((k*sd/.002)**2)),
            'normal_approx_n_for_0_005': int(np.ceil((k*sd/.005)**2))}


def run(root, out):
    threadpool_limits(4)
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    assert not (out/'audit_summary.json').exists(), 'Do not overwrite a completed audit'
    rng = np.random.default_rng(4671024)
    manifest = json.loads((root/'manifest.json').read_text())
    lock = json.loads((root/'PREDICTIONS_LOCK.json').read_text())
    assert sha(root/'records.jsonl') == manifest['records_sha256']
    assert sha(root/'test_predictions.npz') == lock['sha256']
    assert sha(root/'assessor_heads.joblib') == lock['heads_sha256']
    # Unicode line separators can legally occur inside a JSON string.
    with (root/'records.jsonl').open() as stream:
        records = [json.loads(x) for x in stream if x.strip()]
    names = manifest['target_names']
    masks = {s: np.array([r['split'] == s for r in records]) for s in ['train', 'validation', 'test']}
    yy = {}
    for s in masks:
        assert sha(root/f'labels_{s}.npz') == manifest['label_sha256'][s]
        with np.load(root/f'labels_{s}.npz') as a:
            assert np.array_equal(a['ids'], np.flatnonzero(masks[s]))
            yy[s] = a['y'].astype(float)
    with np.load(root/'test_predictions.npz') as a:
        assert np.array_equal(a['ids'], np.flatnonzero(masks['test']))
        pred = {k: a[k].copy() for k in a.files if k != 'ids'}
    y = yy['test']
    old = json.loads((root/'metrics.json').read_text())
    reproduced = {k: float(losses(p, y).mean()) for k, p in pred.items()}
    for k, v in reproduced.items():
        assert abs(v-old['methods'][k]['macro']['nll']) < 1e-12
    report = {'scope': 'Exploratory audit of existing reused holdout; no new solver outcomes.',
              'integrity_checks': 'records, labels, heads, predictions hashes verified; macro NLL reproduced',
              'targets': names, 'reproduced_macro_nll': reproduced,
              'success_by_split': {s: dict(zip(names, v.mean(0).tolist())) for s, v in yy.items()},
              'fixed_model_differences': {}, 'prediction_bands': {},
              'calibration': {}, 'calibration_resampling': {}}
    for e in ['4b', '8b']:
        d = losses(pred[e+'_heads'], y)-losses(pred[e+'_shared'], y)
        report['fixed_model_differences'][e] = {
            'macro': paired_summary(d.mean(1), rng),
            'per_target': {name: paired_summary(d[:, j], rng) for j, name in enumerate(names)}}
    models = joblib.load(root/'assessor_heads.joblib')
    raw = {}
    for e in ['4b', '8b']:
        with np.load(root/f'features_{e}.npz') as a:
            assert np.array_equal(a['ids'], np.arange(len(records)))
            h = a['h']
        for kind in ['shared', 'heads']:
            key = e+'_'+kind
            obj = models[key]
            z = {}
            for split in ['validation', 'test']:
                x = obj['transformer'].transform(h[masks[split]])
                if kind == 'shared':
                    probs = np.tile(obj['head'].predict_proba(x)[:, 1, None], (1, len(names)))
                else:
                    probs = np.column_stack([lm.predict_proba(x)[:, 1] for lm in obj['heads']])
                z[split] = logit(np.clip(probs, 1e-6, 1-1e-6))
            raw[key] = z
            pars = np.asarray(obj['calibration'])
            restored = expit(z['test']*pars[:, 0]+pars[:, 1])
            assert np.max(np.abs(restored-pred[key])) < 1e-6
            offset_pars = np.array([fit_calibration(z['validation'][:, j], yy['validation'][:, j], True)
                                    for j in range(len(names))])
            offset_pred = expit(z['test']+offset_pars[:, 1])
            report['calibration'][key] = {
                'original_parameters_slope_intercept': pars.tolist(),
                'original_test_overprediction': (pred[key]-y).mean(0).tolist(),
                'raw_macro_nll': float(losses(expit(z['test']), y).mean()),
                'offset_only_macro_nll': float(losses(offset_pred, y).mean()),
                'affine_macro_nll': reproduced[key],
                'note': 'Raw shared has no target identity calibration: not an equally conditioned competitor.'}
            if kind == 'shared':
                # Define score bands from validation predictions, never from test outcomes.
                pv = expit(z['validation']*pars[:, 0]+pars[:, 1])
                bands = {}
                for j, name in enumerate(names):
                    cuts = np.quantile(pv[:, j], [.25, .5, .75])
                    groups = np.digitize(pred[key][:, j], cuts)
                    bands[name] = [{'n': int((groups == b).sum()),
                                    'p_mean': float(pred[key][groups == b, j].mean()),
                                    'success': float(y[groups == b, j].mean())} for b in range(4)]
                report['prediction_bands'][key] = bands
        del h
    # Paired validation-row bootstrap; original head/C are held fixed, test stays fixed.
    # This measures calibration-set sensitivity, not a full training-procedure CI.
    draws = 300
    distributions = {e: [] for e in ['4b', '8b']}
    for b in range(draws):
        ix = rng.integers(len(yy['validation']), size=len(yy['validation']))
        vals = {}
        for key, z in raw.items():
            pp = np.empty_like(y)
            for j in range(len(names)):
                a, c = fit_calibration(z['validation'][ix, j], yy['validation'][ix, j])
                pp[:, j] = expit(a*z['test'][:, j]+c)
            vals[key] = losses(pp, y).mean(0)
        for e in distributions:
            distributions[e].append(vals[e+'_heads']-vals[e+'_shared'])
        if b % 50 == 0:
            print(json.dumps({'calibration_bootstrap_done': b, 'total': draws}), flush=True)
    for e, values in distributions.items():
        a = np.asarray(values)
        report['calibration_resampling'][e] = {
            'draws': draws, 'macro_delta_quantiles_025_50_975': np.quantile(a.mean(1), [.025, .5, .975]).tolist(),
            'fraction_delta_negative': float(np.mean(a.mean(1) < 0)),
            'per_target_delta_quantiles': {name: np.quantile(a[:, j], [.025, .5, .975]).tolist() for j, name in enumerate(names)},
            'scope': 'Calibration sample sensitivity only; original selected heads and test outcomes fixed. Not population CI.'}
    subjects = np.array([r['subject'] for r in records])
    report['subject_coverage'] = {s: {str(k): int(np.sum(subjects[masks[s]] == k)) for k in sorted(set(subjects))} for s in masks}
    report['pairwise_disagreement'] = {}
    for j in range(len(names)):
        for k in range(j+1, len(names)):
            p = pred['4b_shared']
            report['pairwise_disagreement'][names[j]+'__'+names[k]] = {
                'observed': float(np.mean(y[:, j] != y[:, k])),
                'conditional_independence_plugin': float(np.mean(p[:, j]+p[:, k]-2*p[:, j]*p[:, k])),
                'note': 'Gap can reflect shared omitted question information, marginal error, or outcome dependence; not a causal test.'}
    report['power_scope'] = 'Normal planning approximations for these fixed fitted loss contrasts on iid questions. Not observed power, oracle interaction power, training uncertainty, or multiple-testing adjustment.'
    (out/'audit_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    return report
