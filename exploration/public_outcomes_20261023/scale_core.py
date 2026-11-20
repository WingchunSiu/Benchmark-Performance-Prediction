"""CPU-only data, grading, convex anchors, and proper-score evaluation."""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False)); temporary.replace(path)


def read_jsonl(path):
    # JSON strings may contain U+2028/U+0085. str.splitlines() incorrectly
    # treats these valid in-string characters as record separators.
    with Path(path).open() as stream:
        return [json.loads(s) for s in stream if s.strip()]


def final_option(text):
    starts = list(re.finditer(r'\\boxed\s*\{', text))
    if starts:
        begin = starts[-1].end(); depth = 1; end = begin
        while end < len(text) and depth:
            depth += (text[end] == '{') - (text[end] == '}'); end += 1
        value = text[begin:end - 1] if depth == 0 else ''
        for _ in range(5):
            value = re.sub(r'\\(?:text|mathrm|mathbf|mathsf|operatorname)\s*\{([^{}]*)\}', r'\1', value)
        value = re.sub(r'[\s{}()\[\]$\\]', '', value)
        if re.fullmatch('[A-J]', value):
            return value
    matches = re.findall(r'(?:final\s+answer|correct\s+answer|answer)\s*(?:is|:|=)\s*(?:option\s*)?[\(\[]?([A-J])\b', text, re.I)
    return matches[-1].upper() if matches else None


def grade_sample(sample, gold):
    if sample['finish_reason'] == 'length':
        return {'label': 0, 'method': 'generation_limit', 'option': None}
    if '</think>' not in sample['text']:
        return {'label': 0, 'method': 'no_completed_thinking', 'option': None}
    option = final_option(sample['text'].rsplit('</think>', 1)[1])
    return {'label': int(option == gold), 'method': 'parsed_option' if option else 'unparsed', 'option': option}


def grade_split(root, split):
    import numpy as np
    root = Path(root); manifest = json.loads((root / 'manifest.json').read_text())
    records = {r['index']: r for r in read_jsonl(root / 'records.jsonl') if r['split'] == split}
    rows = []; seen = set()
    for chunk in manifest['chunks']:
        if chunk['split'] != split: continue
        path = root / 'rollouts' / (chunk['key'] + '.jsonl')
        meta = json.loads(path.with_suffix('.json').read_text()); assert sha(path) == meta['sha256']
        for raw in read_jsonl(path):
            i = raw['index']; assert i in records and i not in seen; seen.add(i)
            record = records[i]; assert len(raw['samples']) == record['samples']
            samples = [{**grade_sample(s, record['gold']), 'finish_reason': s['finish_reason'], 'tokens': s['output_tokens']} for s in raw['samples']]
            rows.append({'index': i, 'split': split, 'subject': record['subject'], 'rate': float(np.mean([s['label'] for s in samples])), 'samples': samples})
    assert seen == set(records)
    samples = [s for row in rows for s in row['samples']]
    result = {'rows': sorted(rows, key=lambda r: r['index']), 'questions': len(rows), 'answers': len(samples),
              'question_mean_success': float(np.mean([r['rate'] for r in rows])),
              'truncated': sum(s['finish_reason'] == 'length' for s in samples),
              'unparsed': sum(s['method'] == 'unparsed' for s in samples)}
    write_json(root / f'labels_{split}.json', result); return {k: v for k, v in result.items() if k != 'rows'}


def scores(prediction, rate):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    p = np.clip(np.asarray(prediction, dtype=np.float64), 1e-7, 1 - 1e-7); q = np.asarray(rate)
    order = np.argsort(p)
    return {'nll': float(np.mean(-q*np.log(p) - (1-q)*np.log1p(-p))),
            'brier': float(np.mean(q*(1-p)**2 + (1-q)*p**2)),
            'auroc': float(roc_auc_score(np.r_[np.ones(len(q)), np.zeros(len(q))], np.r_[p, p], sample_weight=np.r_[q, 1-q])) if 0 < q.mean() < 1 else None,
            'accuracy_at_0_5': float(np.mean(np.where(p >= .5, q, 1-q))),
            'mean_prediction': float(p.mean()), 'question_mean_success': float(q.mean()),
            'quartiles': [{'questions': len(g), 'prediction': float(p[g].mean()), 'success': float(q[g].mean())} for g in np.array_split(order, 4) if len(g)]}


def softlogistic(X, q, C):
    import numpy as np
    from scipy import sparse
    from sklearn.linear_model import LogisticRegression
    xx = sparse.vstack([X, X]) if sparse.issparse(X) else np.concatenate([X, X])
    model = LogisticRegression(C=C, solver='lbfgs', max_iter=500, tol=1e-5)
    model.fit(xx, np.r_[np.ones(len(q)), np.zeros(len(q))], sample_weight=np.r_[q, 1-q])
    return model


def calibration(pred, q):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit, logit
    z = logit(np.clip(pred, 1e-6, 1-1e-6))
    fit = minimize(lambda v: scores_nll(expit(v[0]*z+v[1]), q), [1., 0.], bounds=[(.1, 5.), (-5., 5.)], method='L-BFGS-B')
    return fit.x.tolist()


def scores_nll(p, q):
    import numpy as np
    p = np.clip(p, 1e-7, 1-1e-7)
    return float(np.mean(-q*np.log(p)-(1-q)*np.log1p(-p)))


def calibrate(pred, params):
    import numpy as np
    from scipy.special import expit, logit
    return expit(params[0]*logit(np.clip(pred, 1e-6, 1-1e-6))+params[1])


def fit_baselines(root, protocol):
    import joblib
    import numpy as np
    from scipy.special import expit
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    threadpool_limits(6); root = Path(root)
    if (root / 'baselines.json').exists(): return json.loads((root / 'baselines.json').read_text())
    records = {r['index']: r for r in read_jsonl(root / 'records.jsonl')}
    labels = {r['index']: r for split in ['train', 'validation'] for r in json.loads((root / f'labels_{split}.json').read_text())['rows']}
    with np.load(root / 'features_fit.npz') as f: ids = f['ids'].copy(); raw = f['h'].astype(np.float32)
    train = np.array([records[int(i)]['split'] == 'train' for i in ids]); q = np.array([labels[int(i)]['rate'] for i in ids])
    scaler = StandardScaler().fit(raw[train]); X = scaler.transform(raw[train]); V = scaler.transform(raw[~train])
    trials = []; best = None
    for C in protocol['baseline_C']:
        model = softlogistic(X, q[train], C); pred = model.predict_proba(V)[:, 1]; metric = scores(pred, q[~train]); trials.append({'C': C, 'validation': metric, 'iterations': model.n_iter_.tolist()})
        if best is None or metric['nll'] < best[0]: best = (metric['nll'], model, pred, C)
    model = best[1]
    np.savez(root / 'frozen_head.npz', mean=scaler.mean_, scale=scaler.scale_, w=model.coef_[0], b=model.intercept_[0], C=best[3])
    prior = float(q[train].mean()); dev = {'frozen': best[2], 'constant': np.full((~train).sum(), prior)}
    texts = [records[int(i)]['problem'] for i in ids]; vector = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True).fit(np.array(texts)[train])
    tx, tv = vector.transform(np.array(texts)[train]), vector.transform(np.array(texts)[~train]); text_best = None
    for C in protocol['baseline_C']:
        lm = softlogistic(tx, q[train], C); pred = lm.predict_proba(tv)[:, 1]; value = scores_nll(pred, q[~train])
        if text_best is None or value < text_best[0]: text_best = (value, lm, pred, C)
    joblib.dump({'vector': vector, 'model': text_best[1]}, root / 'text_baseline.joblib'); dev['tfidf'] = text_best[2]
    curve = []
    for n in protocol['nested_train_sizes']:
        n = min(n, int(train.sum())); subset = raw[train][:n]; sc = StandardScaler().fit(subset)
        m = softlogistic(sc.transform(subset), q[train][:n], best[3]); pred = m.predict_proba(sc.transform(raw[~train]))[:, 1]
        curve.append({'train_questions': n, 'training_answers': sum(records[int(i)]['samples'] for i in ids[train][:n]),
                      'C': best[3], 'validation': scores(pred, q[~train])})
    np.savez(root / 'validation_baselines.npz', ids=ids[~train], q=q[~train], **dev)
    result = {'primary_selection': 'minimum validation NLL', 'selected_C': best[3], 'trials': trials, 'prior': prior,
              'validation': {k: scores(v, q[~train]) for k, v in dev.items()}, 'linear_data_curve': curve,
              'feature_scope': 'full final-RMS-normalized last prompt token, fixed training standardization, no PCA', 'train_questions': int(train.sum())}
    write_json(root / 'baselines.json', result); return result


def evaluate(root, protocol):
    import numpy as np
    root = Path(root); lock = json.loads((root / 'PREDICTIONS_LOCK.json').read_text())
    assert sha(root / 'test_predictions.npz') == lock['sha256']
    labels = {r['index']: r for r in json.loads((root / 'labels_test.json').read_text())['rows']}
    with np.load(root / 'test_predictions.npz') as f: saved = {k: f[k].copy() for k in f.files}
    ids = saved.pop('ids'); q = np.array([labels[int(i)]['rate'] for i in ids]); methods = {k: scores(v, q) for k, v in saved.items()}
    rng = np.random.default_rng(protocol['seed']); comparisons = {}
    for candidate, baseline in [('lora', 'frozen'), ('lora', 'constant'), ('lora', 'tfidf'), ('lora_calibrated', 'frozen_calibrated')]:
        for metric in ['nll', 'brier']:
            def items(v):
                v = np.clip(v, 1e-7, 1-1e-7)
                return -q*np.log(v)-(1-q)*np.log1p(-v) if metric == 'nll' else q*(1-v)**2+(1-q)*v**2
            delta = items(saved[candidate])-items(saved[baseline]); boot = [delta[rng.integers(0, len(q), len(q))].mean() for _ in range(2000)]
            comparisons[f'{candidate}_minus_{baseline}_{metric}'] = {'difference': float(delta.mean()), 'question_bootstrap_ci95': np.percentile(boot, [2.5, 97.5]).tolist()}
    counts = np.array([len(labels[int(i)]['samples']) for i in ids]); s = q*counts; floor = float(np.mean(s*(counts-s)/(counts*(counts-1))))
    manifest = json.loads((root / 'manifest.json').read_text()); records = read_jsonl(root / 'records.jsonl')
    assert len({re.sub(r'\s+', ' ', r['raw_question']).strip().lower() for r in records}) == len(records)
    assert len({r['source_index'] for r in records}) == len(records)
    for c in manifest['chunks']:
        if c['split'] != 'test': continue
        meta = json.loads((root / 'rollouts' / (c['key']+'.json')).read_text())
        assert lock['created_utc'] < meta['started_utc']
    result = {'questions': len(q), 'answers': int(counts.sum()), 'methods': methods, 'comparisons': comparisons,
              'estimated_irreducible_brier': floor, 'primary': 'raw Bernoulli NLL', 'test_predictions_before_test_generation': True,
              'scope': 'One fixed solver policy; reference-checker acceptance. Question bootstrap holds fitted models fixed; exploratory unadjusted intervals.'}
    write_json(root / 'metrics.json', result)
    lines = ['# Scaled Qwen3 success forecasting', '', 'Primary objective: equal-question Bernoulli NLL. Fixed solver; question-only predictor.', '',
             '| Method | NLL | Brier | AUROC | Accuracy at .5 |', '|---|---:|---:|---:|---:|']
    for k, m in methods.items(): lines.append(f"| {k} | {m['nll']:.5f} | {m['brier']:.5f} | {m['auroc']:.3f} | {m['accuracy_at_0_5']:.3%} |")
    lines += ['', '## Prediction quartiles', '', '| Method | Quartile (low to high) | Predicted | Observed |', '|---|---:|---:|---:|']
    for name in ['frozen', 'lora']:
        for j, v in enumerate(methods[name]['quartiles']): lines.append(f"| {name} | {j+1} | {v['prediction']:.3%} | {v['success']:.3%} |")
    lines += ['', 'Checkpoints, optimizer/RNG state, feature arrays and exact trajectories remain on the Modal volume. Full comparisons: metrics.json.']
    (root / 'REPORT.md').write_text('\n'.join(lines)+'\n'); return result
