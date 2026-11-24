"""No decode: record hidden states from deterministic input tokens, then fit and score separately."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

CODE = Path(__file__).resolve().parent
P = json.loads((CODE / 'protocol.json').read_text())
R, S = Path(P['output']), Path(P['input'])
VIEWS = ('plain', 'anchor', 'post8', 'post64', 'pre64')
PANELS = {'mmlu': tuple(k for k in P['suites'] if k.startswith('mmlu_')),
          'if': ('ifeval_queries', 'ifbench_queries')}


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def code_hashes():
    return {name: sha(CODE / name) for name in ['runner.py', 'study.py', 'protocol.json']}


def catalog():
    return [json.loads(s) for s in (S / 'records.jsonl').read_text().splitlines()]


def task(row):
    return row['payload']['task']


def register(commit):
    old = read(S / 'manifest.json')
    rows = catalog()
    assert [r['index'] for r in rows] == list(range(len(rows)))
    assert sha(S / 'records.jsonl') == old['records_sha256']
    assert sha(S / 'fit_labels.npy') == old['fit_labels_sha256']
    assert sha(S / 'solver.npy') == old['solver_sha256']
    assert sha(S / 'baseline_predictions.npz') == read(S / 'baseline_lock.json')['predictions_sha256']
    qq = [r for r in rows if r['role'] == 'query']
    assert dict(Counter(r['suite'] for r in qq)) == P['suites']
    ids = {role: {task(r)['id'] for r in rows if r['role'] == role}
           for role in ('train', 'dev', 'support', 'query')}
    from itertools import combinations
    assert all(not ids[a] & ids[b] for a, b in combinations(ids, 2))
    for r in rows:
        pl = r['payload']
        assert set(pl) == {'task', 'solver_revision', 'generation_policy', 'history', 'solver_prefill'}
        assert pl['history'] == [] and set(task(r)) == {'id', 'text', 'sha256'}
        assert task(r)['text'] and text_sha(task(r)['text']) == task(r)['sha256']
        assert pl['solver_revision'] == P['readers']['target']['revision']
        assert pl['solver_prefill']['complete_prompt'] and pl['solver_prefill']['generated_tokens'] == 0
        assert pl['solver_prefill']['prompt_sha256'] == task(r)['sha256']
    y = np.load(S / 'fit_labels.npy')
    is_query = np.array([r['role'] == 'query' for r in rows])
    assert np.isnan(y[is_query]).all() and np.isin(y[~is_query], [0, 1]).all()
    assert dict(Counter(r['role'] for r in rows)) == {'train': 2015, 'dev': 168, 'support': 256, 'query': 3157}
    R.mkdir(parents=True, exist_ok=True)
    path = R / 'register.json'
    if path.exists():
        return check()
    sample = {family: next(r for r in rows if r['family'] == family and r['role'] != 'query')
              for family in ('mmlu', 'ifeval', 'ifbench')}
    # Human-inspectable payloads are remote only. No labels, verifier objects or gold are copied.
    write(R / 'payload_examples.json', {k: r['payload'] for k, r in sample.items()})
    inputs = ['records.jsonl', 'fit_labels.npy', 'solver.npy', 'baseline_predictions.npz']
    result = {'registered_unix': time.time(), 'inputs_sha256': {k: sha(S / k) for k in inputs},
              'code_sha256': code_hashes(), 'samples': {k: {'index': r['index'], 'sha256': task(r)['sha256'],
                'characters': len(task(r)['text']), 'policy': r['payload']['generation_policy']} for k, r in sample.items()},
              'summary': {'records': len(rows), 'query_suites': P['suites'], 'canonical_roles_disjoint': True,
                          'full_prompt_hashes_match': True, 'query_labels_read': False}}
    write(path, result)
    commit()
    return result


def check():
    m = read(R / 'register.json')
    assert m['code_sha256'] == code_hashes(), 'Registered code changed'
    for name, digest in m['inputs_sha256'].items():
        assert sha(S / name) == digest, name
    return m


def intervention(ids, dot, k):
    return ids + [dot] * k, [dot] * (k - 1) + ids + [dot]


def extract(reader, commit):
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3ForCausalLM, Qwen3_5ForConditionalGeneration

    check()
    path = R / ('extraction_' + reader + '.json')
    if path.exists():
        return read(path)
    started = time.monotonic()
    opts = P['readers'][reader]
    model_name, rev = opts['model'], opts['revision']
    tok = AutoTokenizer.from_pretrained(model_name, revision=rev, local_files_only=True)
    cls = Qwen3_5ForConditionalGeneration if reader == 'scout' else Qwen3ForCausalLM
    wrapped = cls.from_pretrained(model_name, revision=rev, dtype=torch.bfloat16,
                                  device_map='cuda', attn_implementation='sdpa', local_files_only=True).eval()
    core = wrapped.model.language_model if reader == 'scout' else wrapped.model
    dot_ids = tok.encode(P['filler'], add_special_tokens=False)
    assert len(dot_ids) == 1
    dot, k = dot_ids[0], P['filler_length']
    assert dot not in tok.all_special_ids and tok.pad_token_id is not None
    rows = catalog()
    texts = [task(r)['text'] for r in rows]
    enc = tok(texts, add_special_tokens=False, truncation=False, return_attention_mask=False)['input_ids']
    lengths = np.array([len(x) for x in enc])
    assert lengths.min() >= 1 and lengths.max() + k < core.config.max_position_embeddings
    print(json.dumps({'reader': reader, 'max_task_tokens': int(lengths.max()), 'dot_id': dot}), flush=True)
    outputs = {view: np.empty((len(rows), core.config.hidden_size), np.float32) for view in VIEWS}

    def forward(seqs):
        width = max(map(len, seqs))
        tokens = torch.full((len(seqs), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(tokens)
        for j, seq in enumerate(seqs):
            tokens[j, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[j, :len(seq)] = 1
        return core(input_ids=tokens.to('cuda'), attention_mask=mask.to('cuda'), use_cache=False,
                    return_dict=True).last_hidden_state

    extraction_started = time.monotonic()
    ordered = np.argsort(lengths, kind='stable').tolist()
    processed = padded = batches = 0
    with torch.inference_mode():
        # Standalone prefix and suffix-padded views should agree to BF16 tolerance by causality.
        example = ordered[len(ordered) // 2]
        original = enc[example]
        extended, pre = intervention(original, dot, k)
        assert extended[:-k] == pre[k - 1:-1] == original
        assert len(extended) == len(pre) and extended[-1] == pre[-1] == dot
        prefix_check = float(torch.nn.functional.cosine_similarity(
            forward([original])[0, -1].float(), forward([extended])[0, len(original) - 1].float(), dim=0))
        assert prefix_check >= .995, prefix_check
        for left in range(0, len(ordered), 16):
            idx = ordered[left:left + 16]
            variants = [intervention(enc[i], dot, k) for i in idx]
            post_inputs, pre_inputs = zip(*variants)
            lens = torch.tensor(lengths[idx], device='cuda')
            b = torch.arange(len(idx), device='cuda')
            h = forward(post_inputs)
            for view, offset in zip(VIEWS[:4], (-1, 0, 7, k - 1)):
                outputs[view][idx] = h[b, lens + offset].float().cpu().numpy()
            del h
            h = forward(pre_inputs)
            outputs['pre64'][idx] = h[b, lens + k - 1].float().cpu().numpy()
            del h
            processed += int(2 * (lengths[idx] + k).sum())
            padded += int(2 * len(idx) * (lengths[idx].max() + k))
            batches += 1
            if batches % 64 == 0:
                print(json.dumps({'reader': reader, 'done': left + len(idx),
                                  'seconds': round(time.monotonic() - extraction_started, 1)}), flush=True)
    for v in outputs.values():
        assert np.isfinite(v).all()
    feats = R / ('features_' + reader + '.npz')
    np.savez(feats, **outputs)
    result = {'reader': opts, 'features_sha256': sha(feats), 'rows': len(rows), 'hidden_size': core.config.hidden_size,
              'dot_token_id': dot, 'no_decode': True, 'generated_tokens': 0, 'query_labels_read': False,
              'prefix_causality_cosine_smoke': prefix_check, 'torch': torch.__version__, 'transformers': transformers.__version__,
              'device': torch.cuda.get_device_name(), 'raw_tokens': int(lengths.sum()), 'processed_tokens': processed,
              'processed_tokens_including_batch_padding': padded, 'max_task_tokens': int(lengths.max()),
              'forward_and_transfer_seconds': time.monotonic() - extraction_started,
              'total_seconds': time.monotonic() - started}
    write(path, result)
    commit()
    return result


def losses(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def masked_mean(values, labels):
    return float(np.mean([values[labels == k].mean() for k in sorted(set(labels))]))


def features():
    yield 'cached_target', np.load(S / 'solver.npy')
    for reader in P['readers']:
        m = read(R / ('extraction_' + reader + '.json'))
        path = R / ('features_' + reader + '.npz')
        assert m['features_sha256'] == sha(path) and m['no_decode']
        with np.load(path) as z:
            for view in VIEWS:
                yield reader + '_' + view, z[view]
            for view in ('post64', 'pre64'):
                yield reader + '_fused_' + view, np.column_stack([z['plain'], z[view]])


def fit(commit):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    from scipy.special import expit

    check()
    if (R / 'fit.json').exists():
        return read(R / 'fit.json')
    started = time.monotonic()
    rows = catalog()
    y = np.load(S / 'fit_labels.npy')
    q = np.array([r['index'] for r in rows if r['role'] == 'query'])
    d = np.array([r['index'] for r in rows if r['role'] == 'dev'])
    assert np.isnan(y[q]).all()
    dev_groups = np.array([rows[i]['group'] for i in d])
    families = np.array([r['family'] for r in rows])
    fit_eligible = np.array([r['role'] in ('train', 'support') for r in rows])
    policies = [r['payload']['generation_policy'] for r in rows]
    cov = np.asarray([[p['temperature'], np.log2(p['max_new_tokens']) / 13, float(p['thinking'])]
                      for p in policies], dtype=np.float32)
    cond = {case: np.flatnonzero(fit_eligible & np.isin(families, fam))
            for case, fam in P['conditions'].items()}
    predictions, parameters, trials = {}, {}, {}
    case_labels = {}
    cached_names = {'mmlu_only': 'mmlu_only', 'leave_ifeval': 'leave_ifeval_n0',
                    'leave_ifbench': 'leave_ifbench_n0', 'mixed128': 'mixed128'}
    with np.load(S / 'baseline_predictions.npz') as old:
        for case, idx in cond.items():
            hist = Counter(families[idx].tolist())
            w = np.array([len(idx) / (len(hist) * hist[k]) for k in families[idx]])
            case_labels[case] = {'label_counts': hist, 'train_index_sha256': text_sha(json.dumps(idx.tolist())),
                                 'source_dev_labels': len(d)}
            predictions[case + '__rate'] = np.full(len(q), (w @ y[idx] + .5) / (w.sum() + 1))
            for prev in ['full_task_tfidf', 'solver_linear']:
                predictions[case + '__historical_' + prev] = old[f'{cached_names[case]}__s467__{prev}']
    with threadpool_limits(limits=6):
        for method, raw in features():
            assert raw.shape[0] == len(rows)
            for case, idx in cond.items():
                key = case + '__' + method
                hist = case_labels[case]['label_counts']
                w = np.array([len(idx) / (len(hist) * hist[k]) for k in families[idx]])
                scaler = StandardScaler().fit(raw[idx])
                x = np.column_stack([scaler.transform(raw), cov]).astype(np.float64)
                xt, xd = x[idx], x[d]
                fits = []
                for c in P['c_grid']:
                    m = LogisticRegression(C=c * P['reference_n'] / len(idx), max_iter=2500, tol=1e-5)
                    m.fit(xt, y[idx], sample_weight=w)
                    pv = m.predict_proba(xd)[:, 1]
                    fits.append((masked_mean(losses(y[d], pv), dev_groups), c, m))
                score, c, m = min(fits, key=lambda f: f[:2])
                predictions[key] = expit(x[q] @ m.coef_[0] + m.intercept_[0])
                parameters[key + '__linear'] = np.r_[m.coef_[0], m.intercept_[0]]
                parameters[key + '__mean'] = scaler.mean_
                parameters[key + '__scale'] = scaler.scale_
                trials[key] = {'C_reference': c, 'source_dev_macro_nll': score,
                               'grid_dev_nll': {str(v): s for s, v, _ in fits}}
            print(json.dumps({'fit_method': method, 'seconds': round(time.monotonic() - started)}), flush=True)
    assert len(predictions) == 72 and all(p.shape == (len(q),) and np.isfinite(p).all() for p in predictions.values())
    np.savez(R / 'predictions.npz', **predictions)
    np.savez(R / 'parameters.npz', **parameters)
    result = {'locked_unix': time.time(), 'predictions_sha256': sha(R / 'predictions.npz'),
              'parameters_sha256': sha(R / 'parameters.npz'), 'query_index_sha256': text_sha(json.dumps(q.tolist())),
              'query_labels_read': False, 'trials': trials, 'cases': case_labels,
              'summary': {'prediction_vectors': len(predictions), 'seconds': time.monotonic() - started}}
    write(R / 'fit.json', result)
    commit()
    return result


def metrics(y, p, groups):
    from sklearn.metrics import roc_auc_score
    nll = losses(y, p)
    brier = y * (1 - p) ** 2 + (1 - y) * p**2
    detailed = {}
    for g in sorted(set(groups)):
        mask = groups == g
        a, z = y[mask], p[mask]
        auc = (float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(a))], np.r_[z, z], sample_weight=np.r_[a, 1-a]))
               if 0 < a.sum() < len(a) else None)
        detailed[g] = {'n': len(a), 'actual': float(a.mean()), 'predicted': float(z.mean()),
                       'bias_pp': float(100 * (z - a).mean()), 'nll': float(nll[mask].mean()),
                       'brier': float(brier[mask].mean()), 'auroc': auc}
    aucs = [v['auroc'] for v in detailed.values() if v['auroc'] is not None]
    return {'n': len(y), 'nll': masked_mean(nll, groups), 'brier': masked_mean(brier, groups),
            'auroc': float(np.mean(aucs)) if aucs else None, 'bias_pp': float(100 * (p - y).mean()),
            'score_mae_pp': float(np.mean([abs(v['bias_pp']) for v in detailed.values()])), 'groups': detailed}


def bootstrap_deltas(y, values, ids, suites, groups, panels):
    # Multiplier bootstrap: tasks copied between suites use the same weight in each draw.
    # Renormalize by group in every draw to preserve official macro weighting.
    canonical, inv = np.unique(ids, return_inverse=True)
    rng = np.random.default_rng(P['seed'])
    names = list(panels)
    masses = rng.exponential(1., (P['bootstrap_reps'], len(canonical)))
    deltas = np.column_stack([losses(y, a) - losses(y, b) for a, b in values.values()])
    draws, points = {}, {}
    for s in sorted(set(suites)):
        gg = sorted(set(groups[suites == s]))
        draws[s] = sum((lambda w, d: (w @ d) / w.sum(1)[:, None])(
            masses[:, inv[idx]], deltas[idx]) for g in gg
            if (idx := np.flatnonzero((suites == s) & (groups == g))).size) / len(gg)
        points[s] = np.mean([deltas[(suites == s) & (groups == g)].mean(0) for g in gg], axis=0)
    result = {}
    for panel in names:
        ss = panels[panel]
        lo, hi = np.quantile(np.mean([draws[s] for s in ss], axis=0), [.025, .975], axis=0)
        point = np.mean([points[s] for s in ss], axis=0)
        result[panel] = {key: {'delta_nll': float(point[i]), 'ci95': [float(lo[i]), float(hi[i])]}
                         for i, key in enumerate(values)}
    return result


def evaluate(commit):
    check()
    locked = read(R / 'fit.json')
    pred_path = R / 'predictions.npz'
    assert not locked['query_labels_read'] and sha(pred_path) == locked['predictions_sha256']
    if (R / 'results.json').exists():
        return read(R / 'results.json')
    qq = [r for r in catalog() if r['role'] == 'query']
    assert text_sha(json.dumps([r['index'] for r in qq])) == locked['query_index_sha256']
    started = time.time()
    assert locked['locked_unix'] < started
    data_path = S / 'query_outcomes.npz'
    assert sha(data_path) == read(S / 'evaluation.json')['query_outcomes_sha256']
    with np.load(data_path) as labels, np.load(pred_path) as file:
        y, samples = labels['y'], labels['samples']
        ps = dict(file)
    suites = np.array([r['suite'] for r in qq])
    groups = np.array([r['group'] for r in qq])
    ids = np.array([task(r)['id'] for r in qq])
    assert y.shape == samples.shape == suites.shape and np.isin(y[suites != 'legacy_four_groups'], [0, 1]).all()
    matrix = {key: {s: metrics(y[a], p[a], groups[a]) for s in P['suites'] if (a := suites == s).any()}
              for key, p in ps.items()}
    cb = {c: {} for c in P['conditions']}
    comparison = [('post_vs_control', 'post64', 'pre64'), ('post_vs_plain', 'post64', 'plain'),
                  ('post_vs_anchor', 'post64', 'anchor'), ('fused_vs_control', 'fused_post64', 'fused_pre64')]
    for c in cb:
        for r in P['readers']:
            for name, a, b in comparison:
                cb[c][r + '_' + name] = (ps[f'{c}__{r}_{a}'], ps[f'{c}__{r}_{b}'])
        cb[c]['scout_plain_vs_cached_target'] = (ps[f'{c}__scout_plain'], ps[f'{c}__cached_target'])
    contrasts = bootstrap_deltas(y, {c + '__' + n: p for c, pairs in cb.items() for n, p in pairs.items()},
                                 ids, suites, groups, PANELS | {s: (s,) for s in P['suites']})
    primary = {k: contrasts[k]['mmlu_only__scout_post_vs_control'] for k in PANELS}
    guard = {s: contrasts[s]['mmlu_only__scout_post_vs_plain']['delta_nll']
             for s in P['suites'] if s != 'legacy_four_groups'}
    gate = all(v['delta_nll'] <= -.010 and v['ci95'][1] < 0 for v in primary.values()) and max(guard.values()) <= .010
    out = {'query_scoring_started_unix': started, 'prediction_sha256': locked['predictions_sha256'],
           'query_outcomes_sha256': sha(data_path), 'n_answer_samples': int(samples.sum()),
           'reporting_matrix': matrix, 'paired_nll_contrasts': contrasts,
           'summary': {'primary_post_vs_control': primary, 'scout_post_vs_plain_guardrail': guard,
                       'continue_filler': gate, 'suite_condition_method_cells': len(matrix) * len(P['suites']),
                       'novelty': 'previously viewed regressions'}}
    write(R / 'results.json', out)
    commit()
    return out
