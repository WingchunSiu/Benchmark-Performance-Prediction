"""Prefix replay extraction, fitting and evaluation. Raw examples stay on Modal."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

CODE = Path(__file__).resolve().parent
P = json.loads((CODE / 'protocol.json').read_text())
R = Path(P['run'])
S = Path(P['source_run'])
KEYS = [f'k{k}' for k in P['prefix_tokens']]


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).open()]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def code_hashes():
    return {name: sha(CODE / name) for name in ['study.py', 'runner.py', 'protocol.json']}


def records():
    return rows(S / 'records.jsonl')


def prompts():
    return rows(S / 'qwen17/prompts.jsonl')


def responses():
    result = {}
    for category in sorted({r['official']['category'] for r in records()}):
        value = read(S / 'qwen17/answers' / f'{category}.json')
        indices = [r['index'] for r in records() if r['official']['category'] == category]
        assert len(value) == len(indices)
        for index, answer in zip(indices, value):
            result[index] = answer['model_outputs']
    return [result[i] for i in range(len(records()))]


def labels(categories):
    y = np.full(len(records()), np.nan)
    for category in categories:
        value = read(S / 'qwen17/labels' / f'{category}.json')
        y[value['indices']] = value['labels']
    return y


def roles():
    return np.array([r['role'] for r in records()])


def categories():
    return np.array([r['official']['category'] for r in records()])


def register(commit):
    rr, pp = records(), prompts()
    assert len(rr) == len(pp) == 1692
    assert dict(Counter(r['role'] for r in rr)) == {'train': 1000, 'dev': 180, 'test': 512}
    assert sum('mixed' in r['recipes'] for r in rr) == 600
    R.mkdir(parents=True, exist_ok=True)
    path = R / 'register.json'
    if path.exists():
        return check()
    response_hashes = {}
    for category in sorted(set(categories())):
        path_answers = S / 'qwen17/answers' / f'{category}.json'
        summary = read(S / 'qwen17/categories' / f'{category}.json')
        response_hashes[category] = sha(path_answers)
        assert response_hashes[category] == summary['answers_sha256']
        assert len(read(path_answers)) == sum(categories() == category)
    result = {
        'registered_unix': time.time(),
        'code_sha256': code_hashes(),
        'records_sha256': sha(S / 'records.jsonl'),
        'prompts_sha256': sha(S / 'qwen17/prompts.jsonl'),
        'source_features_sha256': sha(S / 'qwen17/features.npy'),
        'response_sha256': response_hashes,
        'counts': {'records': len(rr), 'mixed_fit': 600, 'dev': 180, 'held_out': 512},
        'prefix_tokens': P['prefix_tokens'],
        'query_outcomes_read': False,
        'new_rollouts': 0,
    }
    write(R / 'register.json', result)
    commit()
    return result


def check():
    manifest = read(R / 'register.json')
    assert manifest['code_sha256'] == code_hashes(), 'Registered code changed'
    assert manifest['records_sha256'] == sha(S / 'records.jsonl')
    assert manifest['prompts_sha256'] == sha(S / 'qwen17/prompts.jsonl')
    assert manifest['source_features_sha256'] == sha(S / 'qwen17/features.npy')
    return manifest


def observed_positions(prompt_length, response_length, prefixes):
    return [prompt_length + min(k, response_length) - 1 for k in prefixes]


def extract(commit):
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    check()
    if (R / 'extract.json').exists():
        return read(R / 'extract.json')
    started = time.monotonic()
    spec = P['solver']
    tok = AutoTokenizer.from_pretrained(spec['model'], revision=spec['revision'], local_files_only=True)
    rr, pp, answers = records(), prompts(), responses()
    response_ids = [tok.encode(text, add_special_tokens=False) for text in answers]
    lengths = np.array([len(ids) for ids in response_ids], dtype=np.int32)
    prompt_lengths = np.array([len(p['tokens']) for p in pp])
    assert (prompt_lengths + np.minimum(lengths, max(P['prefix_tokens'])) < 4096).all()
    sequences = [p['tokens'] + ids[:max(P['prefix_tokens'])] for p, ids in zip(pp, response_ids)]
    model = AutoModel.from_pretrained(
        spec['model'], revision=spec['revision'], torch_dtype=torch.bfloat16,
        attn_implementation='sdpa', device_map='cuda', local_files_only=True).eval()
    assert len(model.layers) == spec['layers'] and model.config.hidden_size == spec['hidden_size']
    outputs = {key: np.empty((len(rr), spec['hidden_size']), dtype=np.float16) for key in KEYS}

    def forward(indices):
        width = max(len(sequences[i]) for i in indices)
        ids = torch.full((len(indices), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, i in enumerate(indices):
            ids[j, -len(sequences[i]):] = torch.tensor(sequences[i], dtype=torch.long)
            mask[j, -len(sequences[i]):] = 1
        return model(input_ids=ids.cuda(), attention_mask=mask.cuda(),
                     position_ids=(mask.cumsum(-1) - 1).clamp_min(0).cuda(),
                     use_cache=False).last_hidden_state

    with torch.inference_mode():
        smoke = int(np.argmax(prompt_lengths + np.minimum(lengths, 128) > 0))
        whole = forward([smoke])
        prompt_only = model(input_ids=torch.tensor([pp[smoke]['tokens']]).cuda(),
                            use_cache=False).last_hidden_state
        smoke_cosine = float(torch.nn.functional.cosine_similarity(
            whole[0, -len(sequences[smoke]) + prompt_lengths[smoke] - 1].float(),
            prompt_only[0, -1].float(), dim=0))
        assert smoke_cosine > .995, smoke_cosine
        del whole, prompt_only
        order = sorted(range(len(rr)), key=lambda i: len(sequences[i]))
        for offset in range(0, len(order), P['resources']['extraction_batch_size']):
            indices = order[offset:offset + P['resources']['extraction_batch_size']]
            hidden = forward(indices)
            for j, i in enumerate(indices):
                start = hidden.shape[1] - len(sequences[i])
                for key, position in zip(KEYS, observed_positions(len(pp[i]['tokens']), len(response_ids[i]), P['prefix_tokens'])):
                    outputs[key][i] = hidden[j, start + position].float().cpu().numpy()
            del hidden
            if offset % 320 == 0:
                print(json.dumps({'extracted': min(offset + len(indices), len(rr)), 'total': len(rr)}), flush=True)
    for value in outputs.values():
        assert np.isfinite(value).all()
    np.savez(R / 'features.npz', response_lengths=lengths, prompt_lengths=prompt_lengths, **outputs)
    cached = np.load(S / 'qwen17/features.npy').astype(np.float64)
    replay = outputs['k0'].astype(np.float64)
    cosine = np.sum(cached * replay, axis=1) / np.sqrt(np.sum(cached**2, axis=1) * np.sum(replay**2, axis=1))
    assert cosine.mean() > .999, cosine.mean()
    result = {
        'completed_unix': time.time(), 'features_sha256': sha(R / 'features.npz'),
        'shape': [len(rr), spec['hidden_size']], 'prefix_tokens': P['prefix_tokens'],
        'response_token_quantiles': np.quantile(lengths, [0, .1, .5, .9, 1]).tolist(),
        'common_early_counts': {role: int(((roles() == role) & (lengths > 128)).sum()) for role in ['train', 'dev', 'test']},
        'causality_smoke_cosine': smoke_cosine,
        'source_prefill_cosine_mean': float(cosine.mean()),
        'source_prefill_cosine_min': float(cosine.min()),
        'seconds': time.monotonic() - started, 'gpu': torch.cuda.get_device_name(),
        'torch': str(torch.__version__), 'transformers': str(transformers.__version__),
        'query_outcomes_read': False, 'new_rollouts': 0,
    }
    write(R / 'extract.json', result)
    commit()
    return result


def loss(y, logits):
    return np.logaddexp(0., logits) - y * logits


def fit(commit):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    check()
    if (R / 'fit.json').exists():
        return read(R / 'fit.json')
    started = time.time()
    extraction = read(R / 'extract.json')
    assert extraction['features_sha256'] == sha(R / 'features.npz')
    role, cats = roles(), categories()
    y = labels(P['fit']['training_categories'])
    train, dev, test = role == 'train', role == 'dev', role == 'test'
    use = np.array(['mixed' in r['recipes'] for r in records()])
    assert train.sum() == 1000 and use.sum() == 600 and dev.sum() == 180 and test.sum() == 512
    assert np.isfinite(y[train | dev]).all() and np.isnan(y[test]).all()
    with np.load(R / 'features.npz') as features:
        arrays = {key: features[key].astype(np.float32) for key in KEYS}
        response_lengths = features['response_lengths']
    arrays['k0'] = np.load(S / 'qwen17/features.npy').astype(np.float32)
    logits, details, parameters = {}, {}, {}
    rate = float(y[use].mean())
    logits['training_constant'] = np.full(len(rr := records()), np.log(rate / (1 - rate)))
    for key in KEYS:
        raw = arrays[key]
        transform = StandardScaler().fit(raw[train])
        x = transform.transform(raw)
        candidates, heads = [], []
        for c in P['fit']['C_grid']:
            head = LogisticRegression(C=c, max_iter=3000, tol=1e-5, solver='lbfgs', random_state=P['seed'])
            head.fit(x[use], y[use])
            z = head.decision_function(x)
            by_category = {cat: float(loss(y[dev & (cats == cat)], z[dev & (cats == cat)]).mean())
                           for cat in P['fit']['training_categories']}
            candidates.append({'C': c, 'macro_dev_nll': float(np.mean(list(by_category.values()))),
                               'category_dev_nll': by_category, 'iterations': int(head.n_iter_[0])})
            heads.append(head)
        best = min(range(len(candidates)), key=lambda j: (candidates[j]['macro_dev_nll'], candidates[j]['C']))
        head = heads[best]
        logits[key] = head.decision_function(x)
        parameters[key] = {'transform': transform, 'head': head}
        details[key] = {'selected_C': candidates[best]['C'], 'dev_candidates': candidates}
    assert all(z.shape == (len(rr),) and np.isfinite(z).all() for z in logits.values())
    np.savez(R / 'logits.npz', **logits)
    joblib.dump(parameters, R / 'heads.joblib')
    cached_logits = np.load(S / 'qwen17/logits.npz')['mixed__final_logistic']
    agreement = float(np.max(np.abs(cached_logits - logits['k0'])))
    result = {
        'locked_unix': started, 'logits_sha256': sha(R / 'logits.npz'),
        'heads_sha256': sha(R / 'heads.joblib'), 'features_sha256': extraction['features_sha256'],
        'response_lengths_sha256': text_sha(json.dumps(response_lengths.tolist())),
        'query_index_sha256': text_sha(json.dumps(np.flatnonzero(test).tolist())),
        'query_outcomes_read': False, 'training_rate': rate, 'methods': details,
        'source_baseline_max_abs_logit_difference': agreement,
        'query_forecast_means': {key: {cat: float(1 / (1 + np.exp(-z[test & (cats == cat)])).mean())
                                       for cat in P['evaluation']['categories']} for key, z in logits.items()},
    }
    write(R / 'fit.json', result)
    commit()
    return result


def metric(y, logits):
    from sklearn.metrics import roc_auc_score
    from scipy.special import expit
    p = expit(logits)
    return {
        'n': int(len(y)), 'observed': float(y.mean()), 'predicted': float(p.mean()),
        'bias_pp': float(100 * (p - y).mean()), 'nll': float(loss(y, logits).mean()),
        'brier': float(np.mean((p - y) ** 2)),
        'auroc': float(roc_auc_score(y, logits)) if 0 < y.sum() < len(y) else None,
    }


def macro_metric(y, logits, cats):
    values = {cat: metric(y[cats == cat], logits[cats == cat]) for cat in sorted(set(cats))}
    aurocs = [v['auroc'] for v in values.values() if v['auroc'] is not None]
    return {
        'nll': float(np.mean([v['nll'] for v in values.values()])),
        'auroc': float(np.mean(aurocs)) if aurocs else None,
        'brier': float(np.mean([v['brier'] for v in values.values()])),
        'absolute_score_error_pp': float(np.mean([abs(v['bias_pp']) for v in values.values()])),
        'categories': values,
    }


def bootstrap(y, logits, cats, candidate):
    rng = np.random.default_rng(P['evaluation']['bootstrap']['seed'])
    draws = {key: [] for key in ['nll', 'auroc']}
    for _ in range(P['evaluation']['bootstrap']['draws']):
        per_category = []
        for cat in sorted(set(cats)):
            indices = np.flatnonzero(cats == cat)
            sampled = rng.choice(indices, size=len(indices), replace=True)
            delta = {}
            for name in ['nll', 'auroc']:
                a = metric(y[sampled], logits[candidate][sampled])
                b = metric(y[sampled], logits['k0'][sampled])
                delta[name] = a[name] - b[name]
            per_category.append(delta)
        for name in draws:
            value = np.mean([v[name] for v in per_category])
            if np.isfinite(value):
                draws[name].append(value)
    points = {}
    for name in draws:
        values = []
        for cat in sorted(set(cats)):
            use = cats == cat
            values.append(metric(y[use], logits[candidate][use])[name] - metric(y[use], logits['k0'][use])[name])
        lo, hi = np.quantile(draws[name], [.025, .975])
        points[name] = {'delta': float(np.mean(values)), 'ci95': [float(lo), float(hi)]}
    return points


def evaluate(commit):
    check()
    if (R / 'results.json').exists():
        return read(R / 'results.json')
    lock = read(R / 'fit.json')
    assert not lock['query_outcomes_read'] and lock['logits_sha256'] == sha(R / 'logits.npz')
    role, cats_all = roles(), categories()
    test = role == 'test'
    assert text_sha(json.dumps(np.flatnonzero(test).tolist())) == lock['query_index_sha256']
    y_all = labels(P['evaluation']['categories'])
    assert np.isfinite(y_all[test]).all()
    with np.load(R / 'features.npz') as features:
        lengths = features['response_lengths']
    assert text_sha(json.dumps(lengths.tolist())) == lock['response_lengths_sha256']
    logits = dict(np.load(R / 'logits.npz'))
    y, cats = y_all[test], cats_all[test]
    z = {key: value[test] for key, value in logits.items()}
    early = lengths[test] > max(P['prefix_tokens'])
    panels = {'all_rollouts': np.ones(len(y), dtype=bool), 'common_early': early}
    matrix = {panel: {key: macro_metric(y[mask], values[mask], cats[mask]) for key, values in z.items()}
              for panel, mask in panels.items()}
    contrasts = {key: bootstrap(y[early], {name: value[early] for name, value in z.items()}, cats[early], key)
                 for key in ['k8', 'k32', 'k128']}
    contrast = contrasts['k32']
    primary = matrix['common_early']
    all_metrics = matrix['all_rollouts']
    gate = (
        primary['k0']['nll'] - primary['k32']['nll'] >= .010 and
        primary['k32']['auroc'] - primary['k0']['auroc'] >= .020 and
        all_metrics['k32']['nll'] - all_metrics['k0']['nll'] <= .010
    )
    result = {
        'query_scoring_started_unix': time.time(), 'prediction_lock_sha256': lock['logits_sha256'],
        'reporting_matrix': matrix, 'primary_k32_minus_k0_common_early': contrast,
        'paired_contrasts_vs_k0_common_early': contrasts,
        'continue_to_larger_study': bool(gate),
        'common_early_questions': int(early.sum()),
        'completed_at_k': {str(k): int((lengths[test] <= k).sum()) for k in P['prefix_tokens']},
        'novelty': 'Previously viewed categories; replay regression, not prospective confirmation',
    }
    write(R / 'results.json', result)
    commit()
    return result


def verify(commit):
    check()
    extraction = read(R / 'extract.json')
    lock = read(R / 'fit.json')
    results = read(R / 'results.json')
    checks = {
        'features_unchanged': extraction['features_sha256'] == sha(R / 'features.npz'),
        'predictions_unchanged': lock['logits_sha256'] == sha(R / 'logits.npz'),
        'results_use_locked_predictions': results['prediction_lock_sha256'] == lock['logits_sha256'],
        'registered_before_extraction': read(R / 'register.json')['registered_unix'] < extraction['completed_unix'],
        'extraction_before_fit': extraction['completed_unix'] <= lock['locked_unix'],
        'fit_before_query_scoring': lock['locked_unix'] < results['query_scoring_started_unix'],
        'no_new_rollouts': extraction['new_rollouts'] == 0,
        'prefill_replication': lock['source_baseline_max_abs_logit_difference'] < .05,
        'causality': extraction['causality_smoke_cosine'] > .995,
        'source_features_match': extraction['source_prefill_cosine_mean'] > .999,
        'common_early_size': results['common_early_questions'] == extraction['common_early_counts']['test'],
    }
    assert all(checks.values()), checks
    result = {'all_passed': True, 'checks': checks, 'summary': {'passed': len(checks), 'all_passed': True}}
    write(R / 'verification.json', result)
    commit()
    return result
