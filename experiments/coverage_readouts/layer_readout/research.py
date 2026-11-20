"""One frozen-input, frozen-outcome 1.7B depth comparison. Raw data stay on Modal."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

CODE = Path('/root/layer_readout')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def rows(path):
    return [json.loads(line) for line in Path(path).open()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config():
    return read(CODE / 'protocol.json')


def roots():
    c = config()
    return tuple(Path(c[k]) for k in ['run', 'source_run', 'official_run', 'domain_run'])


def code_hashes():
    return {name: sha(CODE / name) for name in ['research.py', 'remote.py', 'protocol.json', 'DESIGN.md']}


def source_hashes():
    _, source, official, domain = roots()
    paths = [source / n for n in ['records.jsonl', 'manifest.json', 'verification.json',
                                 'code/protocol.json', 'evaluation.json', 'qwen17/features.npy',
                                 'qwen17/n2100/heads.joblib', 'qwen17/n2100/fit.json',
                                 'qwen17/n2100/logits.npz', 'qwen17/n2100/shift_logits.npz']]
    for directory in [official, domain, source / 'fresh']:
        paths += [directory / 'records.jsonl', directory / 'qwen17/prompts.jsonl']
        paths += [directory / f'qwen17/labels/{cat}.json' for cat in config()['categories']]
    paths += [official / f'qwen17/labels/{cat}.json' for cat in config()['shift_categories']]
    paths += [official / 'code/official_sources.json', official / 'code/protocol.json']
    return {str(p): sha(p) for p in paths}


def check_sources():
    root, _, _, _ = roots()
    manifest = read(root / 'manifest.json')
    assert manifest['code_sha256'] == code_hashes(), 'Registered experiment code changed'
    assert manifest['source_sha256'] == source_hashes(), 'A referenced parent artifact changed'
    return manifest


def masks(rr):
    role = np.array([r['role'] for r in rr])
    cat = np.array([r['official']['category'] for r in rr])
    transform = np.array([r['role'] == 'train' and r['source'] == 'official' for r in rr])
    return role, cat, transform


def prepare(commit):
    root, source, official, domain = roots()
    root.mkdir(exist_ok=True)
    if (root / 'manifest.json').exists():
        return check_sources()
    c = config()
    assert read(source / 'verification.json')['all_passed']
    previous = read(source / 'code/protocol.json')
    spec = previous['solvers']['qwen17']
    assert spec['model'] == c['model'] and spec['revision'] == c['revision']
    assert spec['layers'] == max(c['layers']) == 28 and spec['hidden_size'] == c['hidden_size']
    rr = rows(source / 'records.jsonl')
    role, cats, transform = masks(rr)
    assert len(rr) == 3392 and (role == 'train').sum() == c['training_labels']
    assert (role == 'dev').sum() == 180 and (role == 'test').sum() == 600
    assert (role == 'shift').sum() == 512 and transform.sum() == c['transform_questions']
    assert len(set(r['official']['question_id'] for r in rr)) == len(rr)
    tables = {name: rows(path / 'qwen17/prompts.jsonl') for name, path in
              [('official', official), ('domain_test', domain), ('fresh', source / 'fresh')]}
    pp = [tables[r['source']][r['source_index']] for r in rr]
    (root / 'records.jsonl').write_bytes((source / 'records.jsonl').read_bytes())
    (root / 'prompts.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in pp))
    for name in code_hashes():
        path = root / 'code' / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes((CODE / name).read_bytes())
    value = {'registered_unix': time.time(), 'code_sha256': code_hashes(),
             'source_sha256': source_hashes(), 'records_sha256': sha(root / 'records.jsonl'),
             'prompts_sha256': sha(root / 'prompts.jsonl'), 'scope': c['scope'],
             'counts': dict(Counter(role)), 'transform_questions': int(transform.sum()),
             'training_by_subject': dict(Counter(cats[role == 'train'])),
             'new_outcomes': 0, 'synthetic': sanity()}
    write(root / 'manifest.json', value)
    commit()
    return value


def numerical_control(cached, fresh, reference, use):
    a, b = cached.astype(np.float64), fresh.astype(np.float64)
    cos = np.sum(a * b, axis=1) / np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
    transform, head = reference['transform'], reference['pooled']['head']
    z1 = head.decision_function(transform.transform(cached.astype(np.float32)))
    z2 = head.decision_function(transform.transform(fresh.astype(np.float32)))
    v = {'mean_cosine': float(cos.mean()), 'min_cosine': float(cos.min()),
         'logit_abs_p99': float(np.quantile(np.abs(z1 - z2), .99)),
         'logit_abs_max': float(np.max(np.abs(z1 - z2))),
         'main_mean_probability_abs': float(abs(expit(z1[use]).mean() - expit(z2[use]).mean()))}
    thresholds = config()['numerical_control']
    v['passed'] = (v['mean_cosine'] >= thresholds['mean_cosine_min'] and
                   v['logit_abs_p99'] <= thresholds['logit_abs_p99_max'] and
                   v['main_mean_probability_abs'] <= thresholds['main_mean_probability_abs_max'])
    return v


def extract(commit):
    import torch
    from transformers import AutoModel, AutoTokenizer
    root, source, _, _ = roots()
    check_sources()
    if (root / 'extract.json').exists():
        return read(root / 'extract.json')
    c = config()
    pp = rows(root / 'prompts.jsonl')
    started = time.monotonic()
    tok = AutoTokenizer.from_pretrained(c['model'], revision=c['revision'])
    assert all(tok(p['text'])['input_ids'] == p['tokens'] for p in pp), 'Stored official token mismatch'
    model = AutoModel.from_pretrained(c['model'], revision=c['revision'],
                                     torch_dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
    assert len(model.layers) == 28 and model.config.hidden_size == c['hidden_size']
    result = {layer: np.empty((len(pp), c['hidden_size']), dtype=np.float16) for layer in c['layers']}
    captured = {}
    handles = []
    for layer in c['layers']:
        if layer == 28:
            continue
        def hook(module, args, output, layer=layer):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[layer] = model.norm(hidden[:, -1]).float().cpu().numpy().astype(np.float16)
        handles.append(model.layers[layer - 1].register_forward_hook(hook))
    order = sorted(range(len(pp)), key=lambda i: len(pp[i]['tokens']))
    with torch.inference_mode():
        for offset in range(0, len(order), c['batch_size']):
            ii = order[offset:offset + c['batch_size']]
            width = max(len(pp[i]['tokens']) for i in ii)
            ids = torch.full((len(ii), width), tok.pad_token_id, device='cuda', dtype=torch.long)
            mask = torch.zeros_like(ids)
            for j, i in enumerate(ii):
                ids[j, -len(pp[i]['tokens']):] = torch.tensor(pp[i]['tokens'], device='cuda')
                mask[j, -len(pp[i]['tokens']):] = 1
            output = model(input_ids=ids, attention_mask=mask,
                           position_ids=(mask.cumsum(-1) - 1).clamp_min(0), use_cache=False)
            for layer in c['layers']:
                value = output.last_hidden_state[:, -1].float().cpu().numpy() if layer == 28 else captured[layer]
                result[layer][ii] = value
            del output
            if offset % (10 * c['batch_size']) == 0:
                print(json.dumps({'prefill_completed': min(offset + len(ii), len(order)),
                                  'total': len(order), 'seconds': round(time.monotonic() - started, 1)}), flush=True)
    for handle in handles:
        handle.remove()
    for layer, array in result.items():
        assert np.isfinite(array).all()
        np.save(root / f'layer_{layer}.npy', array)
    cached = np.load(source / 'qwen17/features.npy')
    reference = joblib.load(source / 'qwen17/n2100/heads.joblib')
    role, _, _ = masks(rows(root / 'records.jsonl'))
    control = numerical_control(cached, result[28], reference, role == 'test')
    assert control['passed'], control
    value = {'seconds': time.monotonic() - started, 'gpu': torch.cuda.get_device_name(0),
             'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
             'shape_per_layer': [len(pp), c['hidden_size']], 'layers': c['layers'],
             'features_sha256': {str(layer): sha(root / f'layer_{layer}.npy') for layer in c['layers']},
             'normalization': c['normalization'], 'all_prompt_tokens_match': True,
             'numerical_control': control, 'new_outcomes': 0}
    write(root / 'extract.json', value)
    commit()
    return value


def labels(rr, wanted):
    _, source, official, domain = roots()
    locations = {'official': official, 'domain_test': domain, 'fresh': source / 'fresh'}
    needed = {(r['source'], r['official']['category']) for r in rr if r['role'] in wanted}
    tables = {}
    for origin, cat in needed:
        value = read(locations[origin] / f'qwen17/labels/{cat}.json')
        tables[(origin, cat)] = dict(zip(value['indices'], value['labels']))
    y = np.array([tables[(r['source'], r['official']['category'])][r['source_index']]
                  if r['role'] in wanted else np.nan for r in rr], dtype=np.float64)
    assert np.isin(y[np.isfinite(y)], [0, 1]).all()
    return y


def ll(y, z):
    return np.logaddexp(0., z) - y * z


def macro_nll(y, z, cats):
    return float(np.mean([ll(y[cats == cat], z[cats == cat]).mean() for cat in sorted(set(cats))]))


def fit(commit):
    root, source, _, _ = roots()
    check_sources()
    if (root / 'prediction_lock.json').exists():
        return read(root / 'fit.json')
    assert read(root / 'extract.json')['numerical_control']['passed']
    c = config()
    rr = rows(root / 'records.jsonl')
    role, cats, transform_mask = masks(rr)
    train, dev = role == 'train', role == 'dev'
    y = labels(rr, {'train', 'dev'})
    assert np.isnan(y[(role == 'test') | (role == 'shift')]).all()
    reference = joblib.load(source / 'qwen17/n2100/heads.joblib')
    cached = np.load(source / 'qwen17/features.npy').astype(np.float32)
    reference_z = reference['pooled']['head'].decision_function(reference['transform'].transform(cached))
    anchor = StandardScaler().fit(cached[transform_mask])
    assert np.allclose(anchor.mean_, reference['transform'].mean_, atol=1e-6)
    assert np.allclose(anchor.scale_, reference['transform'].scale_, atol=1e-6)
    predictions = {'cached_final': reference_z}
    trace, bundles, selected = {}, {}, {}
    for layer in c['layers']:
        key = f'layer_{layer}'
        raw = np.load(root / f'{key}.npy').astype(np.float32)
        scaler = StandardScaler().fit(raw[transform_mask])
        x = scaler.transform(raw)
        trials, models = [], []
        for Cref in c['reference_C_grid']:
            Cactual = Cref * c['regularization_reference_n'] / int(train.sum())
            head = LogisticRegression(C=Cactual, max_iter=3000, tol=1e-5, solver='lbfgs', random_state=c['seed'])
            head.fit(x[train], y[train])
            assert head.n_iter_.max() < 3000
            z = head.decision_function(x)
            trials.append({'C_reference': Cref, 'C_actual': Cactual,
                           'train_nll': macro_nll(y[train], z[train], cats[train]),
                           'dev_nll': macro_nll(y[dev], z[dev], cats[dev]),
                           'iterations': int(head.n_iter_.max())})
            models.append((head, z))
        j = min(range(len(trials)), key=lambda i: trials[i]['dev_nll'])
        head, z = models[j]
        predictions[key] = z
        bundles[key] = {'transform': scaler, 'head': head}
        trace[key], selected[key] = trials, trials[j]
    selected_layer = min(c['layers'], key=lambda layer: (selected[f'layer_{layer}']['dev_nll'], -layer))
    predictions['dev_selected'] = predictions[f'layer_{selected_layer}'].copy()
    # Existing controls receive the exact same training label budget, without refitting.
    for target, filename in [('test', 'logits.npz'), ('shift', 'shift_logits.npz')]:
        saved = np.load(source / f'qwen17/n2100/{filename}')
        assert np.max(np.abs(predictions['cached_final'][role == target] - saved['pooled_linear'])) < 1e-10
        predictions['cached_final'][role == target] = saved['pooled_linear']
        for name in ['domain_constant', 'length', 'tfidf']:
            if name not in saved:
                continue
            if name not in predictions:
                predictions[name] = np.full(len(rr), np.nan)
            predictions[name][role == target] = saved[name]
    joblib.dump(bundles, root / 'heads.joblib')
    np.savez(root / 'logits.npz', **predictions)
    summary = {'selected_layer': selected_layer, 'trials': trace, 'selected': selected,
               'cached_final_train_nll': macro_nll(y[train], reference_z[train], cats[train]),
               'cached_final_dev_nll': macro_nll(y[dev], reference_z[dev], cats[dev]),
               'test_labels_read': False, 'transform_questions': int(transform_mask.sum()),
               'training_labels': int(train.sum()), 'dev_questions': int(dev.sum())}
    write(root / 'fit.json', summary)
    lock = {'locked_unix': time.time(), 'code_sha256': code_hashes(),
            'features_sha256': read(root / 'extract.json')['features_sha256'],
            'heads_sha256': sha(root / 'heads.joblib'), 'logits_sha256': sha(root / 'logits.npz'),
            'fit_sha256': sha(root / 'fit.json'), 'test_labels_read': False}
    write(root / 'prediction_lock.json', lock)
    commit()
    return summary


def one_metric(y, z):
    p = expit(z)
    return {'questions': len(y), 'predicted': float(p.mean()), 'observed': float(y.mean()),
            'bias_pp': float(100 * (p.mean() - y.mean())), 'nll': float(ll(y, z).mean()),
            'brier': float(np.mean((p - y) ** 2)),
            'auroc': float(roc_auc_score(y, z)) if 0 < y.mean() < 1 else None}


def metric(y, z, cats):
    result = one_metric(y, z)
    result['categories'] = {cat: one_metric(y[cats == cat], z[cats == cat]) for cat in sorted(set(cats))}
    result['score_mae_pp'] = float(np.mean([abs(v['bias_pp']) for v in result['categories'].values()]))
    result['macro_category_auroc'] = float(np.mean([v['auroc'] for v in result['categories'].values()]))
    return result


def bootstrap(y, z, cats, draws):
    bias = 100 * (expit(z) - y)
    errors, offset = [], 0
    for cat in sorted(set(cats)):
        n = int((cats == cat).sum())
        errors.append(np.abs(bias[draws[:, offset:offset + n]].mean(axis=1)))
        offset += n
    return {'nll': ll(y, z)[draws].mean(axis=1), 'score_mae_pp': np.mean(errors, axis=0)}


def calibration(y, z):
    p = expit(z)
    buckets = np.minimum((p * 10).astype(int), 9)
    answer = []
    for b in range(10):
        mask = buckets == b
        n = int(mask.sum())
        if not n:
            continue
        rate = float(y[mask].mean())
        width = 1.96 * np.sqrt(rate * (1 - rate) / n + 1.96 ** 2 / (4 * n ** 2)) / (1 + 1.96 ** 2 / n)
        center = (rate + 1.96 ** 2 / (2 * n)) / (1 + 1.96 ** 2 / n)
        answer.append({'bin': b, 'questions': n, 'predicted': float(p[mask].mean()),
                       'observed': rate, 'observed_wilson95': [center - width, center + width]})
    return answer


def evaluate(commit):
    root, source, _, _ = roots()
    check_sources()
    if (root / 'evaluate.json').exists():
        return read(root / 'evaluate.json')
    started = time.time()
    c = config()
    lock = read(root / 'prediction_lock.json')
    assert lock['locked_unix'] < started
    assert lock['code_sha256'] == code_hashes()
    assert sha(root / 'logits.npz') == lock['logits_sha256']
    rr = rows(root / 'records.jsonl')
    roles, cats, _ = masks(rr)
    zz = dict(np.load(root / 'logits.npz'))
    y = labels(rr, {'test', 'shift'})
    result = {'scope': c['scope'], 'selected_layer': read(root / 'fit.json')['selected_layer'],
              'evaluation_started_unix': started, 'suites': {}}
    rng = np.random.default_rng(c['bootstrap_seed'])
    for suite in ['test', 'shift']:
        use = roles == suite
        yy, cc = y[use], cats[use]
        draws = np.concatenate([rng.choice(np.flatnonzero(cc == cat),
                                size=(c['bootstrap_draws'], int((cc == cat).sum())), replace=True)
                                for cat in sorted(set(cc))], axis=1)
        metrics, boots = {}, {}
        for name, z in zz.items():
            if suite == 'shift' and name == 'domain_constant':
                assert np.isnan(z[use]).all()  # No training rate for unseen subjects.
                continue
            assert np.isfinite(z[use]).all()
            metrics[name] = metric(yy, z[use], cc)
            boots[name] = bootstrap(yy, z[use], cc, draws)
        pairs = {name: ('cached_final', name) for name in ['layer_14', 'layer_21', 'layer_28', 'dev_selected']}
        pairs.update({f'cached_final_vs_{control}': (control, 'cached_final')
                      for control in ['domain_constant', 'length', 'tfidf'] if control in metrics})
        contrasts = {}
        for name, (baseline, candidate) in pairs.items():
            contrasts[name] = {}
            for field in ['nll', 'score_mae_pp']:
                change = metrics[candidate][field] - metrics[baseline][field]
                distribution = boots[candidate][field] - boots[baseline][field]
                contrasts[name][field] = {'change': change,
                                         'ci95': np.quantile(distribution, [.025, .975]).tolist()}
        curves = {name: calibration(yy, zz[name][use]) for name in ['cached_final', 'layer_14', 'layer_21', 'layer_28']}
        result['suites'][suite] = {'methods': metrics, 'comparisons': contrasts, 'calibration': curves}
    previous = read(source / 'evaluation.json')['solvers']['qwen17']
    result['anchor_replay'] = {}
    for suite, old in [('test', previous['sizes']['2100']), ('shift', previous['cached_shift']['2100'])]:
        for name, old_name in [('cached_final', 'pooled_linear'), ('domain_constant', 'domain_constant'),
                               ('length', 'length'), ('tfidf', 'tfidf')]:
            if old_name not in old:
                continue
            for field in ['nll', 'brier', 'auroc', 'score_mae_pp', 'predicted', 'observed']:
                a = result['suites'][suite]['methods'][name][field]
                result['anchor_replay'][f'{suite}/{name}/{field}'] = abs(a - old[old_name][field]) < 1e-10
    assert all(result['anchor_replay'].values())
    result['bootstrap'] = {'draws': c['bootstrap_draws'], 'seed': c['bootstrap_seed'],
                           'unit': 'Whole questions stratified by subject; fitted heads fixed; pointwise intervals.'}
    write(root / 'evaluate.json', result)
    commit()
    return result


def sanity():
    y = np.array([0., 1., 0., 1., 1., 0.])
    z = np.array([-1., 1., .2, .8, .5, -.5])
    cats = np.array(['a', 'a', 'b', 'b', 'c', 'c'])
    draws = np.tile(np.arange(6), (5, 1))
    m = metric(y, z, cats)
    b = bootstrap(y, z, cats, draws)
    checks = {'bootstrap_nll_identity': bool(np.allclose(b['nll'], m['nll'])),
              'bootstrap_score_identity': bool(np.allclose(b['score_mae_pp'], m['score_mae_pp'])),
              'calibration_count': sum(v['questions'] for v in calibration(y, z)) == len(y),
              'proper_loss_formula': bool(np.allclose(ll(y, z), -y * np.log(expit(z)) - (1-y) * np.log(expit(-z))))}
    assert all(checks.values())
    return checks


def verify(commit):
    root, source, _, _ = roots()
    manifest = check_sources()
    c = config()
    extraction, fitted, lock, ev = [read(root / name) for name in
                                    ['extract.json', 'fit.json', 'prediction_lock.json', 'evaluate.json']]
    rr = rows(root / 'records.jsonl')
    role, cats, transform_mask = masks(rr)
    zz = dict(np.load(root / 'logits.npz'))
    yy = labels(rr, {'train', 'dev'})
    bundles = joblib.load(root / 'heads.joblib')
    checks = {'records_unchanged': sha(root / 'records.jsonl') == manifest['records_sha256'],
              'prompts_unchanged': sha(root / 'prompts.jsonl') == manifest['prompts_sha256'],
              'heads_unchanged': sha(root / 'heads.joblib') == lock['heads_sha256'],
              'predictions_unchanged': sha(root / 'logits.npz') == lock['logits_sha256'],
              'fit_unchanged': sha(root / 'fit.json') == lock['fit_sha256'],
              'registered_before_extraction_and_lock': manifest['registered_unix'] < lock['locked_unix'],
              'locked_before_evaluation': lock['locked_unix'] < ev['evaluation_started_unix'],
              'no_test_labels_in_fit': not fitted['test_labels_read'] and not lock['test_labels_read'],
              'fit_labels_masked': bool(np.isnan(yy[(role == 'test') | (role == 'shift')]).all()),
              'one_solver_only': c['solver'] == 'qwen17', 'new_outcomes_zero': extraction['new_outcomes'] == 0,
              'official_tokens_rechecked': extraction['all_prompt_tokens_match'],
              'numerical_final_control': extraction['numerical_control']['passed'],
              'anchor_replay': all(ev['anchor_replay'].values())}
    for layer in c['layers']:
        key = f'layer_{layer}'
        a = np.load(root / f'{key}.npy').astype(np.float32)
        bundle = bundles[key]
        scaler = StandardScaler().fit(a[transform_mask])
        checks[key + '/features_unchanged'] = sha(root / f'{key}.npy') == lock['features_sha256'][str(layer)]
        checks[key + '/training_only_transform'] = bool(np.array_equal(scaler.mean_, bundle['transform'].mean_) and
                                                       np.array_equal(scaler.scale_, bundle['transform'].scale_))
        checks[key + '/prediction_replay'] = bool(np.array_equal(bundle['head'].decision_function(scaler.transform(a)), zz[key]))
        trials = fitted['trials'][key]
        best = min(trials, key=lambda trial: trial['dev_nll'])
        checks[key + '/dev_only_C_selection'] = best == fitted['selected'][key]
        checks[key + '/fixed_grid'] = [v['C_reference'] for v in trials] == c['reference_C_grid']
        checks[key + '/penalty_preserved'] = all(abs(v['C_actual'] - v['C_reference'] * 600 / 2100) < 1e-15 for v in trials)
    best_layer = min(c['layers'], key=lambda layer: (fitted['selected'][f'layer_{layer}']['dev_nll'], -layer))
    checks['dev_only_layer_selection'] = best_layer == fitted['selected_layer'] == ev['selected_layer']
    checks['selected_prediction_identity'] = bool(np.array_equal(zz['dev_selected'], zz[f'layer_{best_layer}']))
    checks.update({f'anchor/{name}': value for name, value in ev['anchor_replay'].items()})
    checks.update({f'synthetic/{name}': value for name, value in sanity().items()})
    value = {'checks': checks, 'passed': sum(checks.values()), 'total': len(checks), 'all_passed': all(checks.values()),
             'source_artifacts_unchanged': True, 'selected_layer': best_layer}
    assert value['all_passed'], [k for k, v in checks.items() if not v]
    write(root / 'verify.json', value)
    commit()
    return value
