"""Compare frozen forecasts with explicitly named constant references."""
import hashlib
import json
from pathlib import Path
import time
import modal

LOCAL = Path(__file__).resolve().parent
app = modal.App('cs467-relative-nll-diagnostic')
volume = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('numpy==2.2.6', 'scipy==1.15.2')
         .env({'OPENBLAS_NUM_THREADS': '2', 'OMP_NUM_THREADS': '2'})
         .add_local_file(LOCAL / 'relative_nll_protocol.json', '/root/relative_nll_protocol.json')
         .add_local_file(LOCAL / 'relative_nll.py', '/root/relative_nll.py'))


def read(p):
    return json.loads(Path(p).read_text())


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines()]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@app.function(image=image, cpu=2, memory=4096, timeout=300, volumes={'/runs': volume}, retries=0)
def run():
    import numpy as np
    from scipy.special import expit, xlogy
    start = time.time()
    volume.reload()
    sources, results, verification = {}, {}, {}
    diagroot = Path('/runs/cs467-general-task-prediction-20261119-v1/execution/prediction_diagnostics_v1')

    def track(p):
        sources[str(p)] = sha(p)
        return p

    original = read(track(diagroot / 'aggregate.json'))
    crossfit = np.load(track(diagroot / 'crossfit_diagnostic_predictions.npz'))

    def nll(y, p):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -y * np.log(p) - (1 - y) * np.log1p(-p)

    def entropy(r):
        return -xlogy(r, r) - xlogy(1 - r, 1 - r)

    def ci(x):
        return np.quantile(x, [.025, .975]).tolist()

    def compare(name, y, p, prior, groups):
        y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
        prior = np.broadcast_to(prior, p.shape)
        cr = crossfit[name + '__crossfit_rate']
        assert len(y) == len(p) == len(groups) == len(cr)
        group_results, bpred, btrain, bhind, bcf = {}, [], [], [], []
        rng = np.random.default_rng(4671126)
        for g in sorted(set(groups)):
            at = groups == g; yy = y[at]; pp = p[at]
            ll = nll(yy, pp); tl = nll(yy, prior[at]); cl = nll(yy, cr[at])
            rate = yy.mean(); h = float(entropy(rate))
            group_results[str(g)] = {'questions': len(yy), 'actual': float(rate),
                'predictor_nll': float(ll.mean()), 'training_prior_nll': float(tl.mean()),
                'hindsight_group_rate_nll': h, 'crossfit_group_rate_nll': float(cl.mean()),
                'net_group_gain_nats': h - float(ll.mean()),
                'net_group_gain_bits': (h - float(ll.mean())) / np.log(2)}
            count = rng.multinomial(len(yy), np.full(len(yy), 1 / len(yy)), size=2000)
            bpred.append(count @ ll / len(yy)); btrain.append(count @ tl / len(yy))
            bhind.append(entropy(count @ yy / len(yy))); bcf.append(count @ cl / len(yy))
        macro = {k: float(np.mean([v[k] for v in group_results.values()])) for k in [
            'predictor_nll', 'training_prior_nll', 'hindsight_group_rate_nll', 'crossfit_group_rate_nll']}
        frozen = original['cases'][name]['macro']
        err = max(abs(macro[k] - frozen[old]) for k, old in [
            ('predictor_nll', 'nll'), ('training_prior_nll', 'training_prior_nll'),
            ('hindsight_group_rate_nll', 'evaluation_group_entropy'), ('crossfit_group_rate_nll', 'crossfit_group_rate_nll')])
        assert err < 1e-6, (name, err)
        verification[name + '/replay_max_error'] = err
        bp, bt, bh, bc = [np.mean(a, axis=0) for a in [bpred, btrain, bhind, bcf]]
        gains = {}
        for key, b in [('training_prior', bt), ('hindsight_group_rate', bh), ('crossfit_group_rate', bc)]:
            ref = macro[key + '_nll']; gain = ref - macro['predictor_nll']
            gains[key] = {'reference_nll': ref, 'gain_nats': gain, 'gain_nats_ci95': ci(b - bp),
                'relative_reduction': gain / ref, 'relative_reduction_ci95': ci((b - bp) / b),
                'gain_bits': gain / np.log(2), 'gain_bits_ci95': ci((b - bp) / np.log(2))}
        mismatch = macro['training_prior_nll'] - macro['hindsight_group_rate_nll']
        net = gains['hindsight_group_rate']['gain_nats']
        total = gains['training_prior']['gain_nats']
        assert abs(mismatch + net - total) < 1e-12
        casesummary = {'questions': len(y), 'groups': len(group_results), 'macro': macro, 'gains': gains,
            'group_details': group_results, 'decomposition': {'training_constant_to_group_rate_nats': mismatch,
            'training_constant_to_group_rate_ci95': ci(bt - bh), 'group_rate_to_predictor_nats': net,
            'total_train_constant_to_predictor_nats': total,
            'mismatch_fraction_of_total_gain': mismatch / total if total > 0 else None},
            'within_group_auroc': frozen['auroc']}
        results[name] = casesummary
        print(json.dumps({'case': name, 'relative_gain_train': gains['training_prior']['relative_reduction'],
            'relative_gain_group': gains['hindsight_group_rate']['relative_reduction'],
            'group_gain_nats_ci95': gains['hindsight_group_rate']['gain_nats_ci95']}), flush=True)

    root = Path('/runs/cs467-general-task-prediction-20261119-v1/execution')
    rr = [r for r in rows(track(root / 'records.jsonl')) if r['role'] == 'query']
    path = track(root / 'baseline_predictions.npz')
    assert sha(path) == read(root / 'baseline_lock.json')['predictions_sha256']
    pp = np.load(path); yy = np.load(track(root / 'query_outcomes.npz'))['y']
    assert sha(root / 'query_outcomes.npz') == read(root / 'evaluation.json')['query_outcomes_sha256']
    suites = np.array([r['suite'] for r in rr]); groups = np.array([r['group'] for r in rr])
    for suite in ['mmlu_covered', 'mmlu_subject_shift', 'mmlu_eight_subjects']:
        at = suites == suite
        compare('current/mmlu_only/' + suite, yy[at], np.clip(pp['mmlu_only__s467__solver_linear'][at], 1e-6, 1 - 1e-6),
                pp['mmlu_only__s467__rate'][at], groups[at])

    root = Path('/runs/cs467-sample-scale-20261107-v1'); rr = rows(track(root / 'records.jsonl'))
    for solver in ['qwen17', 'qwen8']:
        info = read(root / solver / 'fit.json')['sizes']['2100']
        for role, file in [('test', 'logits.npz'), ('shift', 'shift_logits.npz')]:
            qr = [r for r in rr if r['role'] == role]; path = track(root / solver / 'n2100' / file)
            assert sha(path) == info['logits_sha256' if role == 'test' else 'shift_logits_sha256']
            zz = np.load(path)
            source = Path('/runs/cs467-domain-experts-20261107-v1' if role == 'test' else '/runs/cs467-official-coverage-20261107-v1') / solver
            mapping = {}
            for cat in sorted(set(r['official']['category'] for r in qr)):
                lab = read(track(source / 'labels' / (cat + '.json'))); mapping.update(zip(lab['indices'], lab['labels']))
            y = np.array([mapping[r['source_index']] for r in qr])
            compare('matched_scale/' + solver + '/' + role, y, expit(zz['pooled_linear']), expit(zz['global_constant']),
                    np.array([r['official']['category'] for r in qr]))

    root = Path('/runs/cs467-generalization-eval-20261028-v1')
    rr = rows(track(root / 'records.jsonl')); gr = {v['index']: v for v in read(track(root / 'grades.json'))}
    keep = np.asarray(read(track(root / 'evaluate.json'))['eligibility']['eligible_indices'])
    path = track(root / 'predictions.npz'); assert sha(path) == read(root / 'prediction_lock.json')['sha256']
    pp = np.load(path); groups = np.array([rr[i]['panel'] for i in keep])
    y = np.array([gr[i]['successes'] / gr[i]['n'] for i in keep])
    for method in ['all_data_final', 'mixed', 'word_problems']:
        compare('midterm/' + method, y, pp[method][keep], pp['constant'][keep], groups)

    verification['source_files_unchanged'] = all(sha(p) == h for p, h in sources.items())
    assert verification['source_files_unchanged']
    verification['constant_reproduces_zero_gain'] = bool(np.allclose(nll(np.array([0, 1]), np.array([.5, .5])).mean(), np.log(2)))
    out = {'protocol': read('/root/relative_nll_protocol.json'), 'analysis_code_sha256': sha('/root/relative_nll.py'),
        'source_files_sha256': sources, 'verification': verification, 'cases': results,
        'execution': {'seconds': time.time() - start, 'gpu': 0, 'new_answers': 0, 'new_model_fits': 0}}
    dest = diagroot / 'relative_nll_v1'; dest.mkdir(exist_ok=True)
    (dest / 'results.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    (dest / 'protocol.json').write_text(json.dumps(out['protocol'], indent=2) + '\n')
    (dest / 'analysis.py').write_bytes(Path('/root/relative_nll.py').read_bytes())
    volume.commit()
    return out


@app.local_entrypoint()
def main():
    result = run.remote()
    (LOCAL / 'relative_nll.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'execution': result['execution'], 'verification': result['verification']}, indent=2))
