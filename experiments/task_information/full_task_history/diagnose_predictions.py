"""CPU-only post-hoc loss attribution for existing, immutable prediction vectors.

Raw questions, labels, probabilities and cross-fit outputs stay on Modal.
Only aggregates are exported. Recalibration uses evaluation labels as a
cross-fitted diagnostic and is never reported as a new method/test score.
"""
import hashlib
import json
from pathlib import Path
import time

import modal

LOCAL = Path(__file__).resolve().parent
app = modal.App('cs467-frozen-prediction-diagnostics')
volume = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('numpy==2.2.6', 'scipy==1.15.2', 'scikit-learn==1.6.1', 'joblib==1.4.2')
         .env({'OPENBLAS_NUM_THREADS': '2', 'OMP_NUM_THREADS': '2'})
         .add_local_file(LOCAL / 'diagnostic_protocol.json', '/root/diagnostic_protocol.json'))


def read(p):
    return json.loads(Path(p).read_text())


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines()]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@app.function(image=image, cpu=2, memory=4096, timeout=1800,
              volumes={'/runs': volume}, retries=0, max_containers=1)
def diagnose():
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit, logit, xlogy
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import KFold

    start = time.time()
    volume.reload()
    provenance, checks, cases, remote_predictions = {}, {}, {}, {}
    protocol = read('/root/diagnostic_protocol.json')

    def track(p):
        p = Path(p)
        provenance[str(p)] = sha(p)
        return p

    def loss(y, p):
        q = np.clip(p, 1e-12, 1 - 1e-12)
        return -y * np.log(q) - (1 - y) * np.log1p(-q)

    def auc(y, p, counts=None):
        order = np.argsort(p, kind='stable')
        starts = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
        w = np.ones((1, len(y))) if counts is None else counts
        pos = np.add.reduceat((w * y)[:, order], starts, axis=1)
        neg = np.add.reduceat((w * (1 - y))[:, order], starts, axis=1)
        den = pos.sum(1) * neg.sum(1)
        return np.divide((pos * (neg.cumsum(1) - .5 * neg)).sum(1), den,
                         out=np.full(len(w), np.nan), where=den > 0)

    def interval(x):
        z = np.asarray(x)
        z = z[np.isfinite(z)]
        return np.quantile(z, [.025, .975]).tolist() if len(z) else None

    def calibrate(y, p):
        z = logit(np.clip(p, 1e-6, 1 - 1e-6))
        cp, cr = np.empty(len(y)), np.empty(len(y))
        params = []
        for tr, te in KFold(5, shuffle=True, random_state=467).split(y):
            def objective(ab):
                zz = ab[0] * z[tr] + ab[1]
                err = expit(zz) - y[tr]
                value = np.mean(np.logaddexp(0, zz) - y[tr] * zz)
                grad = np.array([np.mean(err * z[tr]), np.mean(err)])
                return value, grad
            opt = minimize(objective, np.array([1., 0.]), jac=True,
                           method='L-BFGS-B', bounds=[(0., 10.), (-10., 10.)],
                           options={'ftol': 1e-12, 'gtol': 1e-8, 'maxiter': 1000})
            assert opt.success, opt.message
            cp[te] = expit(opt.x[0] * z[te] + opt.x[1])
            cr[te] = np.clip(y[tr].mean(), 1e-6, 1 - 1e-6)
            params.append({'slope': float(opt.x[0]), 'intercept': float(opt.x[1])})
        return cp, cr, params

    def basic(y, p, samples, prior):
        n = len(y)
        ll = loss(y, p)
        brier = y * (1 - p)**2 + (1 - y) * p**2
        r = float(y.mean())
        ent = float(-xlogy(r, r) - xlogy(1 - r, 1 - r))
        conf = np.maximum(p, 1 - p)
        err = np.where(p >= .5, 1 - y, y)
        out = {'questions': n, 'answer_samples': int(samples.sum()),
               'observed': r, 'predicted': float(p.mean()),
               'nll': float(ll.mean()), 'brier': float(brier.mean()),
               'auroc': float(auc(y, p)[0]) if 0 < r < 1 else None,
               'training_prior_nll': float(loss(y, prior).mean()),
               'evaluation_group_entropy': ent,
               'nll_gain_over_group_entropy': ent - float(ll.mean()),
               'prediction_quantiles': np.quantile(p, [0, .05, .25, .5, .75, .95, 1]).tolist(),
               'forecast_between_04_06_fraction': float(((p >= .4) & (p <= .6)).mean()),
               'fractional_label_questions': int(((y > 0) & (y < 1)).sum()),
               'threshold_accuracy': float(1 - err.mean())}
        if 0 < r < 1:
            independent = roc_auc_score(np.r_[np.ones(n), np.zeros(n)], np.r_[p, p],
                                        sample_weight=np.r_[y, 1 - y])
            assert abs(independent - out['auroc']) < 1e-12
        out['confident_errors'] = {}
        for t in [.8, .9, .95]:
            wrong_mass = y * (p <= 1 - t + 1e-12) + (1 - y) * (p >= t - 1e-12)
            wrong_loss = (-y * np.log(np.clip(p, 1e-12, 1)) * (p <= 1 - t + 1e-12)
                          -(1 - y) * np.log(np.clip(1 - p, 1e-12, 1)) * (p >= t - 1e-12))
            out['confident_errors'][str(t)] = {
                'question_equivalent_count': float(wrong_mass.sum()),
                'outcome_fraction': float(wrong_mass.mean()),
                'failed_forecast_sample_mass': float((wrong_mass * samples).sum()),
                'loss_per_question': float(wrong_loss.mean()),
                'total_loss_share': float(wrong_loss.sum() / ll.sum()),
                'all_confident_fraction': float((conf >= t - 1e-12).mean()),
                'confidence_capped_nll': float(loss(y, np.clip(p, 1 - t, t)).mean())}
        out['loss_tail'] = {}
        for f in [.01, .05, .1, .2]:
            k = int(np.ceil(n * f))
            out['loss_tail'][str(f)] = {'questions': k, 'loss_share': float(np.sort(ll)[-k:].sum() / ll.sum())}
        out['confidence_bands'] = []
        for lo, hi in zip([.5, .6, .8, .9, .95], [.6, .8, .9, .95, 1.000001]):
            at = (conf >= lo) & (conf < hi)
            out['confidence_bands'].append({'low': lo, 'high': min(hi, 1.),
                'questions': int(at.sum()), 'question_fraction': float(at.mean()),
                'loss_share': float(ll[at].sum() / ll.sum()),
                'accuracy': float(1 - err[at].mean()) if at.any() else None})
        assert abs(sum(v['loss_share'] for v in out['confidence_bands']) - 1) < 1e-10
        out['probability_bins'] = []
        bid = np.minimum(9, (p * 10).astype(int))
        for b in range(10):
            at = bid == b
            out['probability_bins'].append({'low': b / 10, 'high': (b + 1) / 10,
                'questions': int(at.sum()), 'success_mass': float(y[at].sum()),
                'failure_mass': float((1 - y[at]).sum()),
                'predicted': float(p[at].mean()) if at.any() else None,
                'observed': float(y[at].mean()) if at.any() else None})
        order = np.argsort(p, kind='stable')
        out['prediction_quartiles'] = [{'questions': len(ii), 'predicted': float(p[ii].mean()),
                                      'observed': float(y[ii].mean())} for ii in np.array_split(order, 4)]
        out['top_bottom_quartile_success_gap'] = out['prediction_quartiles'][-1]['observed'] - out['prediction_quartiles'][0]['observed']
        out['same_005_clip_nll'] = float(loss(y, np.clip(p, .005, .995)).mean())
        return out

    def analyze(name, y, p, samples, groups, prior, expected, description):
        y, p, samples, groups = map(np.asarray, (y, p, samples, groups))
        prior = np.broadcast_to(prior, p.shape)
        assert len(y) == len(p) == len(groups) == len(samples)
        assert np.isfinite(y).all() and np.isfinite(p).all()
        assert np.all((y >= 0) & (y <= 1)) and np.all((p >= 0) & (p <= 1))
        all_groups = sorted(set(groups))
        result = {'description': description, 'groups': {}, 'pooled': basic(y, p, samples, prior)}
        boot_nll, boot_auc, boot_delta, boot_gap = [], [], [], []
        cp = np.zeros(len(y)); cr = np.zeros(len(y))
        rng = np.random.default_rng(467)
        for g in all_groups:
            ii = np.flatnonzero(groups == g)
            yy, pp = y[ii], p[ii]
            item = basic(yy, pp, samples[ii], prior[ii])
            c, r, params = calibrate(yy, pp)
            cp[ii], cr[ii] = c, r
            item['crossfit_calibration'] = {'nll': float(loss(yy, c).mean()),
                'nll_change': float((loss(yy, c) - loss(yy, pp)).mean()),
                'group_rate_nll': float(loss(yy, r).mean()), 'fold_parameters': params}
            counts = rng.multinomial(len(ii), np.full(len(ii), 1 / len(ii)), size=1000)
            bn = counts @ loss(yy, pp) / len(ii)
            ba = auc(yy, pp, counts)
            bd = counts @ (loss(yy, c) - loss(yy, pp)) / len(ii)
            boot_nll.append(bn); boot_auc.append(ba); boot_delta.append(bd)
            item['nll_ci95'] = interval(bn); item['auroc_ci95'] = interval(ba)
            item['crossfit_calibration']['conditional_delta_ci95'] = interval(bd)
            order = np.argsort(pp, kind='stable'); low, high = np.array_split(order, 4)[::3]
            gap = (counts[:, high] @ yy[high] / np.maximum(1, counts[:, high].sum(1))
                   -counts[:, low] @ yy[low] / np.maximum(1, counts[:, low].sum(1)))
            item['quartile_gap_ci95'] = interval(gap); boot_gap.append(gap)
            result['groups'][str(g)] = item
        values = list(result['groups'].values())
        macro = {k: float(np.mean([v[k] for v in values])) for k in [
            'nll', 'brier', 'observed', 'predicted', 'training_prior_nll', 'evaluation_group_entropy',
            'nll_gain_over_group_entropy', 'forecast_between_04_06_fraction', 'top_bottom_quartile_success_gap']}
        macro['auroc'] = float(np.mean([v['auroc'] for v in values if v['auroc'] is not None]))
        macro['nll_ci95'] = interval(np.mean(boot_nll, axis=0))
        macro['auroc_ci95'] = interval(np.nanmean(boot_auc, axis=0))
        macro['quartile_gap_ci95'] = interval(np.mean(boot_gap, axis=0))
        macro['crossfit_calibration_nll'] = float(np.mean([v['crossfit_calibration']['nll'] for v in values]))
        macro['crossfit_group_rate_nll'] = float(np.mean([v['crossfit_calibration']['group_rate_nll'] for v in values]))
        macro['crossfit_calibration_nll_change'] = macro['crossfit_calibration_nll'] - macro['nll']
        macro['crossfit_calibration_delta_conditional_ci95'] = interval(np.mean(boot_delta, axis=0))
        macro['confident_errors'] = {}
        for t in [.8, .9, .95]:
            d = [v['confident_errors'][str(t)] for v in values]
            macro['confident_errors'][str(t)] = {
                'outcome_fraction': float(np.mean([x['outcome_fraction'] for x in d])),
                'loss_per_question': float(np.mean([x['loss_per_question'] for x in d])),
                'total_loss_share': float(np.mean([x['loss_per_question'] for x in d]) / macro['nll']),
                'confidence_capped_nll': float(np.mean([x['confidence_capped_nll'] for x in d]))}
        macro['loss_tail'] = {str(f): float(np.mean([v['loss_tail'][str(f)]['loss_share'] * v['nll'] for v in values]) / macro['nll']) for f in [.01, .05, .1, .2]}
        macro['confidence_bands'] = [{
            'low': values[0]['confidence_bands'][i]['low'], 'high': values[0]['confidence_bands'][i]['high'],
            'question_fraction': float(np.mean([v['confidence_bands'][i]['question_fraction'] for v in values])),
            'loss_share': float(np.mean([v['confidence_bands'][i]['loss_share'] * v['nll'] for v in values]) / macro['nll'])} for i in range(5)]
        macro['quartiles'] = [{k: float(np.mean([v['prediction_quartiles'][i][k] for v in values])) for k in ['predicted', 'observed']} for i in range(4)]
        result['macro'] = macro
        if expected is not None:
            delta = abs(macro['nll'] - expected)
            checks[name + '/nll_replay_error'] = delta
            assert delta < 1e-6, (name, delta, expected, macro['nll'])
        cases[name] = result
        remote_predictions[name + '__crossfit_calibration'] = cp
        remote_predictions[name + '__crossfit_rate'] = cr
        print(json.dumps({'case': name, 'nll': macro['nll'], 'auc': macro['auroc'],
                          'confident_90_loss_share': macro['confident_errors']['0.9']['total_loss_share'],
                          'crossfit_calibration_nll': macro['crossfit_calibration_nll']}), flush=True)

    # Current 1.7B regression vectors, unchanged original order.
    root = Path('/runs/cs467-general-task-prediction-20261119-v1/execution')
    rr = [r for r in rows(track(root / 'records.jsonl')) if r['role'] == 'query']
    pfile = track(root / 'baseline_predictions.npz')
    assert sha(pfile) == read(root / 'baseline_lock.json')['predictions_sha256']
    pred = np.load(pfile); yy = np.load(track(root / 'query_outcomes.npz'))
    old = read(track(root / 'evaluation.json'))
    assert sha(root / 'query_outcomes.npz') == old['query_outcomes_sha256']
    suites = np.array([r['suite'] for r in rr]); groups = np.array([r['group'] for r in rr])
    for condition in ['mmlu_only', 'mixed128']:
        pp = pred[condition + '__s467__solver_linear']
        checks[condition + '/identical_other_seed_predictions'] = all(
            np.array_equal(pp, pred[f'{condition}__s{s}__solver_linear']) for s in [468, 469])
        for suite in sorted(set(suites)):
            at = suites == suite
            expected = old['metrics'][condition]['solver_linear'][0]['suites'][suite]['nll']
            analyze('current/' + condition + '/' + suite, yy['y'][at], np.clip(pp[at], 1e-6, 1 - 1e-6),
                    yy['samples'][at], groups[at], pred[condition + '__s467__rate'][at], expected,
                    'Frozen Qwen3-1.7B final-state logistic; source-only or mixed-128 support as named; previously inspected tasks.')

    # Same official questions and n2100 procedure, separate solver outcomes.
    root = Path('/runs/cs467-sample-scale-20261107-v1')
    rr = rows(track(root / 'records.jsonl')); old = read(track(root / 'evaluation.json'))
    for solver in ['qwen17', 'qwen8']:
        info = read(root / solver / 'fit.json')['sizes']['2100']
        for role, file, label_key in [('test', 'logits.npz', 'sizes'), ('shift', 'shift_logits.npz', 'cached_shift')]:
            qr = [r for r in rr if r['role'] == role]
            path = root / solver / 'n2100' / file
            assert sha(track(path)) == info['logits_sha256' if role == 'test' else 'shift_logits_sha256']
            zz = np.load(path)
            source = Path('/runs/cs467-domain-experts-20261107-v1' if role == 'test' else '/runs/cs467-official-coverage-20261107-v1') / solver
            mapping = {}
            for cat in sorted(set(r['official']['category'] for r in qr)):
                lab = read(track(source / 'labels' / (cat + '.json')))
                mapping.update(zip(lab['indices'], lab['labels']))
            y = np.array([mapping[r['source_index']] for r in qr])
            expected = old['solvers'][solver][label_key]['2100']['pooled_linear']['nll']
            analyze('matched_scale/' + solver + '/' + role, y, expit(zz['pooled_linear']), np.ones(len(y), int),
                    np.array([r['official']['category'] for r in qr]), expit(zz['global_constant']), expected,
                    'n2100 cached official MMLU-Pro, matched question identities and training procedure across solver sizes; older 2100-row pool.')

    # Midterm: same frozen predictions, four answers per question, published audited membership.
    root = Path('/runs/cs467-generalization-eval-20261028-v1')
    rr = rows(track(root / 'records.jsonl')); gr = {g['index']: g for g in read(track(root / 'grades.json'))}
    old = read(track(root / 'evaluate.json')); original = read(track(root / 'evaluate_official.json'))
    path = track(root / 'predictions.npz'); assert sha(path) == read(root / 'prediction_lock.json')['sha256']
    pp = np.load(path); keep = np.asarray(old['eligibility']['eligible_indices'])
    y = np.array([gr[i]['successes'] / gr[i]['n'] for i in keep]); samples = np.array([gr[i]['n'] for i in keep])
    groups = np.array([rr[i]['panel'] for i in keep])
    for method in ['all_data_final', 'mixed', 'word_problems']:
        analyze('midterm/' + method, y, pp[method][keep], samples, groups, pp['constant'][keep],
                old['metrics'][method]['averages']['equal_panel']['nll'],
                'Qwen3-8B historical custom math/science protocol, temperature 0.7, four outcomes/question, unchanged audited membership.')
    sensitivity = {'audited_questions': len(keep), 'original_membership_questions': len(original['eligibility']['eligible_indices']),
        'final_head_audited_nll': old['metrics']['all_data_final']['averages']['equal_panel']['nll'],
        'final_head_original_membership_nll': original['metrics']['all_data_final']['averages']['equal_panel']['nll'],
        'interpretation': 'Original-membership view uses saved historical scoring; does not undo every historical checker change. No regrading in this diagnostic.'}
    # Expected BCE against a fraction equals the mean BCE against its binary repeats.
    checkp = np.array([.15, .6, .92]); checky = np.array([0., .5, 1.])
    repeated = np.array([[0, 0, 0, 0], [0, 1, 0, 1], [1, 1, 1, 1]])
    checks['fractional_bce_equals_repeat_average'] = bool(np.allclose(loss(checky, checkp), loss(repeated, checkp[:, None]).mean(1)))
    checks['source_files_unchanged'] = all(sha(p) == h for p, h in provenance.items())
    assert checks['source_files_unchanged'] and checks['fractional_bce_equals_repeat_average']
    out = {'protocol': protocol, 'sources_sha256': provenance, 'checks': checks, 'cases': cases,
           'midterm_membership_sensitivity': sensitivity,
           'execution': {'seconds': time.time() - start, 'gpu': 0, 'new_answers': 0, 'frozen_predictor_refits': 0},
           'crossfit_note': 'Within-evaluation-group cross-fit calibration is exploratory and uses evaluation labels. Conditional bootstrap holds its fitted outputs fixed. Not a new generalization result.'}
    dest = Path('/runs/cs467-general-task-prediction-20261119-v1/execution/prediction_diagnostics_v1')
    dest.mkdir(exist_ok=True)
    np.savez(dest / 'crossfit_diagnostic_predictions.npz', **remote_predictions)
    (dest / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    (dest / 'aggregate.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    volume.commit()
    return out


@app.local_entrypoint()
def main():
    value = diagnose.remote()
    (LOCAL / 'prediction_diagnostics.json').write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'execution': value['execution'], 'checks': value['checks'],
                      'midterm_membership_sensitivity': value['midterm_membership_sensitivity']}, indent=2))
