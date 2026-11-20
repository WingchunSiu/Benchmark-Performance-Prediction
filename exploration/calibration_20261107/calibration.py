"""Frozen-head global calibration. Per-question data and coefficients stay remote."""
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

CODE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cfg():
    return read(CODE / 'protocol.json')


def paths():
    c = cfg()
    return Path(c['run']), Path(c['source'])


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def records():
    _, source = paths()
    return [json.loads(line) for line in (source / 'records.jsonl').open()]


def source_files():
    _, source = paths()
    names = ['records.jsonl', 'protocol.json', 'prediction_lock.json', 'evaluate.json',
             'verification.json', 'features_17.npy', 'predictions_17.npz', 'predictions_8b.npz']
    for solver in cfg()['solvers']:
        names += [f'logits_{solver}.npz', f'fit_{solver}.json',
                  f'grades_{solver}_train_dev.json', f'grades_{solver}_test.json']
        names += [f'fits/{solver}/{method}.joblib' for method in cfg()['calibrated_methods']]
    return [source / name for name in names]


def snapshot():
    return {str(path): sha(path) for path in source_files()}


def code_hashes():
    return {name: sha(CODE / name) for name in ['calibration.py', 'remote.py', 'protocol.json']}


def logit_loss(z, y):
    return np.logaddexp(0, z) - y * z


def objective(theta, z, y):
    transformed = theta[0] * z + theta[1]
    residual = expit(transformed) - y
    return float(logit_loss(transformed, y).mean()), np.array([(residual * z).mean(), residual.mean()])


def calibrate(z, y):
    options = cfg()['optimizer']
    result = minimize(objective, np.array(options['initial']), args=(z, y), jac=True,
                      method='L-BFGS-B', bounds=[(options['slope_lower_bound'], None), (None, None)],
                      options={key: options[key] for key in ['maxiter', 'ftol', 'gtol']})
    value, gradient = objective(result.x, z, y)
    projected = gradient.copy()
    if result.x[0] <= options['slope_lower_bound'] * 1.001:
        projected[0] = min(gradient[0], 0)
    assert result.success or np.max(np.abs(projected)) < 1e-6, (result.message, projected)
    assert np.isfinite(result.x).all() and result.x[0] > 0
    assert value <= objective(np.array([1., 0.]), z, y)[0] + 1e-9
    assert abs(expit(result.x[0] * z + result.x[1]).mean() - y.mean()) < 1e-6
    return result.x, {'converged': bool(result.success), 'iterations': int(result.nit),
                      'projected_gradient_max': float(np.max(np.abs(projected))),
                      'slope_at_lower_bound': bool(result.x[0] <= options['slope_lower_bound'] * 1.001)}


def numerical_checks():
    z = np.linspace(-5, 5, 151)
    planted = np.array([.65, -.7])
    fitted, _ = calibrate(z, expit(planted[0] * z + planted[1]))
    assert np.allclose(fitted, planted, atol=1e-5)
    y = np.array([0, 1, 2, 3, 4, 5, 6]) / 6
    x = np.linspace(-3, 3, len(y))
    theta = np.array([.7, -.3]); loss, gradient = objective(theta, x, y)
    epsilon = 1e-5
    finite = np.array([(objective(theta + epsilon * np.eye(2)[j], x, y)[0] -
                        objective(theta - epsilon * np.eye(2)[j], x, y)[0]) / (2 * epsilon) for j in range(2)])
    assert np.allclose(gradient, finite, atol=1e-8)
    binary = np.concatenate([np.r_[np.ones(round(v * 6)), np.zeros(6 - round(v * 6))] for v in y])
    assert np.isclose(loss, logit_loss(theta[0] * np.repeat(x, 6) + theta[1], binary).mean())
    assert np.array_equal(np.argsort(z), np.argsort(planted[0] * z + planted[1]))
    return {'planted_transform_recovered': True, 'gradient_matches_finite_difference': True,
            'fractional_labels_match_binary_outcomes': True, 'positive_slope_preserves_order': True}


def prepare(commit):
    root, source = paths(); root.mkdir(parents=True, exist_ok=True)
    if (root / 'manifest.json').exists():
        assert read(root / 'protocol.json') == cfg()
        assert snapshot() == read(root / 'manifest.json')['source_sha256']
        return read(root / 'manifest.json')
    rr = records(); counts = dict(Counter(r['role'] for r in rr))
    assert counts == {'train': 2396, 'dev_id': 200, 'dev_ood': 60, 'test': 800}
    old = read(source / 'verification.json'); assert all(old['checks'].values())
    result = {'roles': counts, 'source_sha256': snapshot(), 'code_sha256': code_hashes(),
              'source_integrity_checks': len(old['checks']), 'numerical_checks': numerical_checks(),
              'scope': cfg()['history']}
    write(root / 'protocol.json', cfg()); write(root / 'manifest.json', result)
    destination = root / 'code'; destination.mkdir(exist_ok=True)
    for name in code_hashes():
        (destination / name).write_bytes((CODE / name).read_bytes())
    commit(); return result


def fit(commit):
    root, source = paths()
    if (root / 'calibration_lock.json').exists():
        return read(root / 'fit_summary.json')
    manifest = read(root / 'manifest.json')
    assert code_hashes() == manifest['code_sha256']
    assert snapshot() == manifest['source_sha256']
    rr = records(); dev = np.array([r['index'] for r in rr if r['role'] in ['dev_id', 'dev_ood']])
    assert len(dev) == 260 and all(rr[int(i)]['role'] != 'test' for i in dev)
    strata = defaultdict(list)
    for local, i in enumerate(dev):
        strata[(rr[int(i)]['role'], rr[int(i)]['group'])].append(local)
    rng = np.random.default_rng(cfg()['seed'])
    count = cfg()['uncertainty']['development_refit_draws']
    draws = np.column_stack([rng.choice(v, size=(count, len(v)), replace=True) for v in strata.values()])
    assert draws.shape == (count, 260)
    summary = {'calibration_questions': 260, 'calibration_roles': {'dev_id': 200, 'dev_ood': 60},
               'test_labels_parsed': False, 'source': str(source), 'solvers': {},
               'dev_refit_draws': count, 'dev_strata': {str(k): len(v) for k, v in strata.items()},
               'history': cfg()['history'], 'fit_started_unix': time.time()}
    for solver, suffix in [('qwen17', '17'), ('qwen8', '8b')]:
        grades = {g['index']: g for g in read(source / f'grades_{solver}_train_dev.json')}
        assert not any(rr[i]['role'] == 'test' for i in grades)
        assert all(grades[int(i)]['n'] == 6 for i in dev)
        y = np.array([grades[int(i)]['successes'] / grades[int(i)]['n'] for i in dev])
        base_p = np.load(source / f'predictions_{suffix}.npz')
        base_z = np.load(source / f'logits_{solver}.npz')
        probabilities = {m: base_p[m] for m in base_p.files}
        logits = {m: base_z[m] for m in base_z.files}
        coefficients = {}; bootstrap = {}; methods = {}
        for method in cfg()['calibrated_methods']:
            z = base_z[method]; theta, convergence = calibrate(z[dev], y)
            coefficients[method] = theta
            name = method + '_calibrated'
            logits[name] = theta[0] * z + theta[1]; probabilities[name] = expit(logits[name])
            fitted = [calibrate(z[dev][sample], y[sample]) for sample in draws]
            bootstrap[method] = np.stack([pair[0] for pair in fitted])
            methods[method] = {'development_fit_nll_before': float(logit_loss(z[dev], y).mean()),
                               'development_fit_nll_after': float(logit_loss(logits[name][dev], y).mean()),
                               'development_forecast_before': float(base_p[method][dev].mean()),
                               'development_forecast_after': float(probabilities[name][dev].mean()),
                               'development_observed': float(y.mean()), 'optimizer': convergence,
                               'bootstrap_optimizer_converged': sum(pair[1]['converged'] for pair in fitted)}
        rate = float(y.mean()); assert 0 < rate < 1
        probabilities['dev_rate_constant'] = np.full(len(rr), rate)
        logits['dev_rate_constant'] = np.full(len(rr), np.log(rate / (1 - rate)))
        coefficients['dev_rate_constant'] = np.array([rate])
        bootstrap['dev_rate_constant'] = y[draws].mean(axis=1)
        np.savez(root / f'coefficients_{solver}.npz', **coefficients)
        np.savez(root / f'bootstrap_coefficients_{solver}.npz', **bootstrap)
        np.savez(root / f'predictions_{solver}.npz', **probabilities)
        np.savez(root / f'logits_{solver}.npz', **logits)
        summary['solvers'][solver] = {'development_questions': len(dev), 'development_answers': 1560,
                                     'development_success_rate': rate, 'methods': methods}
    summary['fit_finished_unix'] = time.time()
    write(root / 'fit_summary.json', summary)
    names = ['fit_summary.json', 'protocol.json', 'manifest.json']
    for solver in cfg()['solvers']:
        names += [f'{kind}_{solver}.npz' for kind in ['coefficients', 'bootstrap_coefficients', 'predictions', 'logits']]
    lock = {'locked_at_unix': time.time(), 'source_sha256': manifest['source_sha256'],
            'artifact_sha256': {name: sha(root / name) for name in names},
            'code_sha256': code_hashes(), 'test_labels_parsed_during_fit': False,
            'scope': 'Lock calibration, bootstrap refits and all test predictions before this study parses test labels. Historical test results were already known.'}
    write(root / 'calibration_lock.json', lock); commit(); return summary


def score(c, n, p, z):
    y = c / n; clipped = np.clip(p, .005, .995)
    loss = -y * np.log(clipped) - (1 - y) * np.log1p(-clipped)
    brier = clipped ** 2 - 2 * clipped * y + y
    auc = None
    if 0 < y.mean() < 1:
        auc = float(roc_auc_score(np.r_[np.ones(len(y)), np.zeros(len(y))],
                                 np.r_[z, z], sample_weight=np.r_[y, 1 - y]))
    return {'questions': len(y), 'answers': int(n.sum()), 'predicted': float(p.mean()),
            'observed': float(y.mean()), 'forecast_error': float(p.mean() - y.mean()),
            'nll': float(loss.mean()), 'brier': float(brier.mean()),
            'unclipped_nll': float(logit_loss(z, y).mean()), 'auroc': auc}, loss, brier


def interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def evaluate(commit):
    root, source = paths(); lock = read(root / 'calibration_lock.json')
    assert all(sha(root / name) == digest for name, digest in lock['artifact_sha256'].items())
    assert snapshot() == lock['source_sha256']
    assert code_hashes() == lock['code_sha256']
    test_started = time.time()
    rr = records(); test = [r for r in rr if r['role'] == 'test']; ii = np.array([r['index'] for r in test])
    groups = cfg()['test']['groups']; rng = np.random.default_rng(cfg()['seed'] + 1)
    memberships = {}; draws = {}
    for group in groups:
        jj = np.array([j for j, r in enumerate(test) if r['group'] == group]); memberships[group] = jj
        strata = defaultdict(list)
        for local, j in enumerate(jj):
            r = test[int(j)]; strata[r.get('subject', r['topic']) if group.startswith('mmlu_') else 'all'].append(local)
        count = cfg()['uncertainty']['test_question_draws']
        draws[group] = np.column_stack([rng.choice(v, size=(count, len(v)), replace=True) for v in strata.values()])
        assert len(jj) == 200
    previous = read(source / 'evaluate.json')
    result = {'solvers': {}, 'protocol': cfg(), 'test_labels_first_parsed_unix': test_started,
              'calibration_lock_sha256': sha(root / 'calibration_lock.json'), 'base_metrics_replayed': {},
              'uncertainty': cfg()['uncertainty'], 'scope': cfg()['history']}
    for solver in cfg()['solvers']:
        grades = {g['index']: g for g in read(source / f'grades_{solver}_test.json')}
        c = np.array([grades[int(i)]['successes'] for i in ii]); n = np.array([grades[int(i)]['n'] for i in ii]); y = c / n
        all_p = np.load(root / f'predictions_{solver}.npz'); all_z = np.load(root / f'logits_{solver}.npz')
        boot = np.load(root / f'bootstrap_coefficients_{solver}.npz')
        methods = {}; saved_draws = {}; replay = True
        for name in all_p.files:
            p = all_p[name][ii]; z = all_z[name][ii]; panels = {}; loss_draws = []; brier_draws = []; error_draws = []; joint_errors = []
            raw_method = name.removesuffix('_calibrated')
            if name.endswith('_calibrated'):
                theta = boot[raw_method]; raw_z = all_z[raw_method][ii]
                joint_z = theta[:, 0, None] * raw_z + theta[:, 1, None]
                joint_p = expit(joint_z)
            elif name == 'dev_rate_constant':
                joint_p = np.repeat(boot[name][:, None], len(ii), axis=1)
            else:
                joint_p = np.repeat(p[None, :], cfg()['uncertainty']['development_refit_draws'], axis=0)
            for group in groups:
                jj = memberships[group]; dd = draws[group]; point, loss, brier = score(c[jj], n[jj], p[jj], z[jj])
                error = p[jj] - y[jj]; bd = error[dd].mean(axis=1)
                joint_count = len(joint_p); paired_rows = np.arange(joint_count)[:, None]
                joint = joint_p[:, jj][paired_rows, dd[:joint_count]] - y[jj][dd[:joint_count]]
                joint_error = joint.mean(axis=1)
                point.update(forecast_error_ci95=interval(bd), observed_ci95=interval(y[jj][dd].mean(axis=1)),
                             forecast_error_joint_ci95=interval(joint_error))
                bins = []
                for ids in np.array_split(np.argsort(z[jj], kind='stable'), 4):
                    by = y[jj][ids]; bp = p[jj][ids]; bdq = rng.integers(len(ids), size=(2000, len(ids)))
                    bins.append({'questions': len(ids), 'predicted': float(bp.mean()), 'observed': float(by.mean()),
                                 'observed_ci95': interval(by[bdq].mean(axis=1))})
                point['quartiles'] = bins; panels[group] = point
                loss_draws.append(loss[dd].mean(axis=1)); brier_draws.append(brier[dd].mean(axis=1)); error_draws.append(bd); joint_errors.append(joint_error)
                if name in cfg()['base_methods']:
                    old = previous['solvers'][solver]['methods'][name]['groups'][group]
                    replay &= all(np.isclose(point[k], old[k], atol=1e-12, rtol=0) for k in ['predicted', 'observed', 'forecast_error', 'nll', 'brier', 'auroc'])
            overall = {'equal_group_nll': float(np.mean([p['nll'] for p in panels.values()])),
                       'equal_group_brier': float(np.mean([p['brier'] for p in panels.values()])),
                       'equal_group_unclipped_nll': float(np.mean([p['unclipped_nll'] for p in panels.values()])),
                       'score_mae': float(np.mean([abs(p['forecast_error']) for p in panels.values()])),
                       'score_mae_ci95': interval(np.abs(np.stack(error_draws)).mean(axis=0)),
                       'score_mae_joint_ci95': interval(np.abs(np.stack(joint_errors)).mean(axis=0)), 'groups': panels}
            methods[name] = overall
            saved_draws[name] = {'nll': np.stack(loss_draws), 'brier': np.stack(brier_draws), 'error': np.stack(error_draws)}
        assert replay
        result['base_metrics_replayed'][solver] = bool(replay)
        contrasts = {}
        pairs = [(m + '_calibrated', m) for m in cfg()['calibrated_methods']]
        pairs += [('final_logistic_calibrated', 'length_calibrated'), ('final_logistic_calibrated', 'dev_rate_constant')]
        for candidate, reference in pairs:
            contrast = {}; per = {}
            for measure in ['nll', 'brier']:
                delta = saved_draws[candidate][measure] - saved_draws[reference][measure]
                key = 'equal_group_' + measure
                contrast[key + '_difference'] = methods[candidate][key] - methods[reference][key]
                contrast[key + '_difference_ci95'] = interval(delta.mean(axis=0))
            contrast['score_mae_difference'] = methods[candidate]['score_mae'] - methods[reference]['score_mae']
            contrast['score_mae_difference_ci95'] = interval(np.abs(saved_draws[candidate]['error']).mean(axis=0) - np.abs(saved_draws[reference]['error']).mean(axis=0))
            for j, group in enumerate(groups):
                per[group] = {'nll_difference': methods[candidate]['groups'][group]['nll'] - methods[reference]['groups'][group]['nll'],
                              'nll_difference_ci95': interval(saved_draws[candidate]['nll'][j] - saved_draws[reference]['nll'][j])}
            contrast['groups'] = per; contrasts[candidate + '_minus_' + reference] = contrast
        result['solvers'][solver] = {'methods': methods, 'paired_contrasts': contrasts}
    write(root / 'evaluate.json', result); commit(); return result


def verify(commit):
    root, source = paths(); manifest = read(root / 'manifest.json'); lock = read(root / 'calibration_lock.json')
    fit_summary = read(root / 'fit_summary.json'); ev = read(root / 'evaluate.json')
    checks = {'source_artifacts_unchanged': snapshot() == manifest['source_sha256'],
              'fit_artifacts_locked': all(sha(root / name) == digest for name, digest in lock['artifact_sha256'].items()),
              'fit_code_unchanged': code_hashes() == lock['code_sha256'],
              'prediction_lock_before_current_test_scoring': lock['locked_at_unix'] <= ev['test_labels_first_parsed_unix'],
              'only_development_labels_fit': fit_summary['test_labels_parsed'] is False,
              'original_metrics_replayed': all(ev['base_metrics_replayed'].values()),
              'recorded_test_reuse': 'already been examined' in ev['scope']}
    for name, value in manifest['numerical_checks'].items(): checks['numerical/' + name] = value
    expected = set(cfg()['base_methods']) | {m + '_calibrated' for m in cfg()['calibrated_methods']} | {'dev_rate_constant'}
    for solver in cfg()['solvers']:
        methods = ev['solvers'][solver]['methods']; theta = np.load(root / f'coefficients_{solver}.npz')
        checks[solver + '/all_methods'] = set(methods) == expected
        checks[solver + '/development_budget'] = fit_summary['solvers'][solver]['development_answers'] == 1560
        for method in cfg()['calibrated_methods']:
            checks[solver + '/' + method + '/positive_slope'] = bool(theta[method][0] > 0)
            checks[solver + '/' + method + '/rank_preserved'] = all(np.isclose(methods[method]['groups'][g]['auroc'], methods[method + '_calibrated']['groups'][g]['auroc'], atol=1e-12, rtol=0) for g in cfg()['test']['groups'])
        checks[solver + '/group_budget'] = all(g['questions'] == 200 and g['answers'] == 400 for m in methods.values() for g in m['groups'].values())
        checks[solver + '/mean_aggregation'] = all(np.isclose(m['score_mae'], np.mean([abs(g['forecast_error']) for g in m['groups'].values()])) for m in methods.values())
    assert all(checks.values()), [key for key, value in checks.items() if not value]
    result = {'checks': {key: bool(value) for key, value in checks.items()},
              'evaluation_sha256': sha(root / 'evaluate.json'), 'source_integrity_checks': manifest['source_integrity_checks'],
              'resources': 'CPU only; no model loading or new solver rollout.', 'scope': cfg()['history']}
    write(root / 'verification.json', result); commit(); return result
