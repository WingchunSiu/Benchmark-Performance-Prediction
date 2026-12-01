"""Bounded pre/post-answer diagnostic; row-level artifacts remain on Modal."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import modal

LOCAL = Path(__file__).resolve().parent
REMOTE = Path('/root/answer_state')
FILES = ['answer_state.py', 'answer_state_core.py', 'answer_state_protocol.json', 'stability_core.py']
app = modal.App('cs467-1b-answer-state-diagnostic')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
cache = modal.Volume.from_name('cs467-self-success-cache')
base = (modal.Image.debian_slim(python_version='3.11')
        .pip_install('numpy==1.26.4', 'scipy==1.15.2', 'scikit-learn==1.6.1', 'joblib==1.4.2')
        .env({'OPENBLAS_NUM_THREADS': '4', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
              'HF_HOME': '/cache/hf', 'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'}))
gpu_image = base.pip_install('torch==2.6.0', 'transformers==4.51.3', 'accelerate==1.6.0',
                            'safetensors==0.5.3', 'huggingface-hub==0.30.2')
for name in FILES:
    base = base.add_local_file(LOCAL / name, str(REMOTE / name))
    gpu_image = gpu_image.add_local_file(LOCAL / name, str(REMOTE / name))


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(s) for s in Path(path).open()]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def code_hashes():
    return {n: sha(REMOTE / n) for n in FILES}


def setup():
    p = read(REMOTE / 'answer_state_protocol.json')
    return p, Path(p['source']), Path(p['destination'])


def check():
    p, source, dest = setup()
    result = read(dest / 'prepare.json')
    assert result['code_sha256'] == code_hashes(), 'Registered code changed'
    assert all(sha(Path(n)) == h for n, h in result['source_sha256'].items())
    assert all(sha(dest / n) == h for n, h in result['artifacts_sha256'].items())
    return p, source, dest, result


def prepare():
    import numpy as np
    from transformers import AutoTokenizer

    p, source, dest = setup()
    if (dest / 'prepare.json').exists():
        return check()[-1]
    start = time.time()
    hashes = {}

    def keep(path):
        hashes[str(path)] = sha(path)
        return path

    manifest = read(keep(source / 'manifest.json'))
    rr = rows(keep(source / 'records.jsonl'))
    y = np.load(keep(source / 'fit_labels.npy'))
    raw = np.load(keep(source / 'solver.npy'))
    old_lock = read(keep(source / 'baseline_lock.json'))
    keep(source / 'baseline_predictions.npz')
    assert hashes[str(source / 'baseline_predictions.npz')] == old_lock['predictions_sha256']
    for name in ['records', 'fit_labels', 'solver']:
        suffix = '.jsonl' if name == 'records' else '.npy'
        assert hashes[str(source / (name + suffix))] == manifest[name + '_sha256']
    assert all(r['index'] == i for i, r in enumerate(rr))
    selected = [r for r in rr if r['role'] in ('train', 'dev') or r['suite'] == 'mmlu_covered']
    indices = np.array([r['index'] for r in selected])
    assert dict(Counter(r['role'] for r in selected)) == {'train': 2015, 'dev': 168, 'query': 600}
    protected = {r['payload']['task']['id'] for r in rr if r['role'] == 'query'}
    roles = np.array([r['role'] for r in selected])
    assert np.isnan(y[indices[roles == 'query']]).all()
    assert np.isin(y[indices[roles != 'query']], [0, 1]).all()
    fit_ids = {r['payload']['task']['id'] for r in selected if r['role'] != 'query'}
    assert not fit_ids & protected
    assert len({r['payload']['task']['id'] for r in selected}) == len(selected)
    info = Path('/runs/cs467-information-channels-20261113-v1')
    old = rows(keep(info / 'records.jsonl'))
    old_prompts = rows(keep(info / 'prompts.jsonl'))
    locations = {'official': Path('/runs/cs467-official-coverage-20261107-v1'),
                 'fresh': Path('/runs/cs467-sample-scale-20261107-v1/fresh'),
                 'domain_test': Path('/runs/cs467-domain-experts-20261107-v1')}
    native, prompts, answers = {}, {}, {}
    for origin in sorted({old[r['source_index']]['source'] for r in selected}):
        root = locations[origin]
        native[origin] = rows(keep(root / 'records.jsonl'))
        prompts[origin] = rows(keep(root / 'qwen17/prompts.jsonl'))
        for group in p['data']['subjects']:
            path = root / 'qwen17/answers' / (group + '.json')
            meta = read(keep(root / 'qwen17/categories' / (group + '.json')))
            items = read(keep(path))
            assert hashes[str(path)] == meta['answers_sha256']
            cat_ids = [r['index'] for r in native[origin] if r['official']['category'] == group]
            assert len(cat_ids) == len(items)
            answers[(origin, group)] = dict(zip(cat_ids, items))
    tok = AutoTokenizer.from_pretrained(p['solver']['model'], revision=p['solver']['revision'], local_files_only=True)
    payloads = []
    policy = []
    for r in selected:
        payload = r['payload']
        task = payload['task']
        assert r['source'] == 'mmlu' and payload['solver_revision'] == p['solver']['revision']
        assert hashlib.sha256(task['text'].encode()).hexdigest() == task['sha256']
        assert not payload['history'] and payload['solver_prefill']['generated_tokens'] == 0
        prev = old[r['source_index']]
        origin, j = prev['source'], prev['source_index']
        a = answers[(origin, r['group'])][j]
        prompt = prompts[origin][j]
        for key in ['question', 'question_id', 'options', 'category']:
            assert a[key] == prev['official'][key] == native[origin][j]['official'][key]
        assert prompt == old_prompts[r['source_index']]
        assert prompt['text'] == task['text']
        assert tok.encode(task['text'], add_special_tokens=False) == prompt['tokens']
        assert isinstance(a['model_outputs'], str)
        response_tokens = tok.encode(a['model_outputs'], add_special_tokens=False)
        assert 0 < len(prompt['tokens']) + len(response_tokens) <= p['resources']['max_replay_tokens']
        # Only this allowlist is serialized for GPU extraction; no labels/gold/scorer fields.
        payloads.append({'index': r['index'], 'task_id': task['id'], 'role': r['role'], 'group': r['group'],
                         'prompt_tokens': prompt['tokens'], 'response_tokens': response_tokens,
                         'prompt_sha256': task['sha256'],
                         'response_sha256': hashlib.sha256(a['model_outputs'].encode()).hexdigest()})
        pol = payload['generation_policy']
        assert pol == {'temperature': 0, 'max_new_tokens': 2048, 'max_context_tokens': 4096,
                       'top_p': 1, 'thinking': False, 'stop': ['Question:']}
        policy.append([pol['temperature'], np.log2(pol['max_new_tokens'])/13, int(pol['thinking'])])
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'code').mkdir(exist_ok=True)
    for name in FILES:
        (dest / 'code' / name).write_bytes((REMOTE / name).read_bytes())
    (dest / 'inputs.jsonl').write_text(''.join(json.dumps(v) + '\n' for v in payloads))
    np.savez(dest / 'source_arrays.npz', indices=indices, prefill=raw[indices], labels=y[indices],
             policy=np.asarray(policy, dtype=np.float32))
    lengths = np.array([len(v['response_tokens']) for v in payloads])
    prompt_lengths = np.array([len(v['prompt_tokens']) for v in payloads])
    result = {'registered_unix': start, 'completed_unix': time.time(), 'code_sha256': code_hashes(),
              'source_sha256': hashes, 'artifacts_sha256': {n: sha(dest / n) for n in ['inputs.jsonl', 'source_arrays.npz']},
              'counts': dict(Counter(roles)), 'subject_counts': {role: dict(Counter(v['group'] for v in payloads if v['role'] == role)) for role in set(roles)},
              'response_length_quantiles': np.quantile(lengths, [0, .1, .5, .9, 1]).tolist(),
              'max_replay_tokens': int((lengths + prompt_lengths).max()), 'empty_responses': int((lengths == 0).sum()),
              'gpu_payload_fields': sorted(payloads[0]), 'all_prompts_exact': True, 'all_responses_exact': True,
              'fit_query_disjoint': True, 'query_outcome_array_read': False, 'new_solver_answers': 0,
              'scope': 'Saved query responses are used only in privileged diagnostic arms.'}
    write(dest / 'prepare.json', result)
    data.commit()
    return result


def extract():
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer
    from answer_state_core import positions

    p, source, dest, registration = check()
    if (dest / 'extract.json').exists():
        result = read(dest / 'extract.json')
        assert result['features_sha256'] == sha(dest / 'features.npz')
        return result
    start = time.time()
    inputs = rows(dest / 'inputs.jsonl')
    sequences = [v['prompt_tokens'] + v['response_tokens'] for v in inputs]
    spec = p['solver']
    tok = AutoTokenizer.from_pretrained(spec['model'], revision=spec['revision'], local_files_only=True)
    model = AutoModel.from_pretrained(spec['model'], revision=spec['revision'], torch_dtype=torch.bfloat16,
                                    attn_implementation='sdpa', device_map='cuda', local_files_only=True).eval()
    assert len(model.layers) == spec['layers'] and model.config.hidden_size == spec['hidden_size']
    pre, post = (np.empty((len(inputs), spec['hidden_size']), dtype=np.float32) for _ in range(2))

    def forward(seqs):
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, sequence in enumerate(seqs):
            ids[j, -len(sequence):] = torch.tensor(sequence)
            mask[j, -len(sequence):] = 1
        return model(input_ids=ids.cuda(), attention_mask=mask.cuda(),
                     position_ids=(mask.cumsum(-1)-1).clamp_min(0).cuda(), use_cache=False).last_hidden_state

    with torch.inference_mode():
        smoke = next(i for i, v in enumerate(inputs) if v['response_tokens'])
        prompt = inputs[smoke]['prompt_tokens']
        full = forward([sequences[smoke]])
        altered = forward([prompt + [tok.encode('.', add_special_tokens=False)[0]]*len(inputs[smoke]['response_tokens'])])
        causal_equal = bool(torch.equal(full[0, len(prompt)-1], altered[0, len(prompt)-1]))
        assert causal_equal, 'Future tokens affected prompt-boundary state'
        prompt_only = forward([prompt])
        smoke_cos = float(torch.nn.functional.cosine_similarity(full[0, len(prompt)-1].float(), prompt_only[0, -1].float(), dim=0))
        assert smoke_cos > .999
        del full, altered, prompt_only
        order = sorted(range(len(inputs)), key=lambda i: len(sequences[i]))
        batches, batch = [], []
        for i in order:
            if batch and (len(batch) >= p['resources']['batch_size'] or (len(batch)+1)*len(sequences[i]) > p['resources']['max_batch_tokens']):
                batches.append(batch)
                batch = []
            batch.append(i)
        if batch:
            batches.append(batch)
        completed = 0
        for batch in batches:
            hidden = forward([sequences[i] for i in batch])
            for j, i in enumerate(batch):
                offset = hidden.shape[1]-len(sequences[i])
                a, b = positions(len(inputs[i]['prompt_tokens']), len(inputs[i]['response_tokens']))
                pre[i] = hidden[j, offset+a].float().cpu().numpy()
                post[i] = hidden[j, offset+b].float().cpu().numpy()
            completed += len(batch)
            if completed % 200 < len(batch) or completed == len(inputs):
                print(json.dumps({'extracted': completed, 'total': len(inputs)}), flush=True)
            del hidden
    assert np.isfinite(pre).all() and np.isfinite(post).all()
    original = np.load(dest / 'source_arrays.npz')['prefill'].astype(np.float64)
    replay = pre.astype(np.float64)
    cosine = np.sum(original*replay, axis=1) / np.sqrt(np.sum(original**2, axis=1)*np.sum(replay**2, axis=1))
    assert cosine.mean() > .999 and cosine.min() > .995, 'Prefill replay mismatch'
    np.savez(dest / 'features.npz', prefill_replayed=pre, post_answer=post)
    result = {'completed_unix': time.time(), 'seconds': time.time()-start, 'features_sha256': sha(dest / 'features.npz'),
              'causal_suffix_replacement_exact': causal_equal, 'prompt_only_cosine': smoke_cos,
              'cached_prefill_cosine_min': float(cosine.min()), 'cached_prefill_cosine_mean': float(cosine.mean()),
              'shape': list(pre.shape), 'processed_tokens': sum(map(len, sequences)),
              'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__), 'transformers': str(transformers.__version__),
              'peak_gpu_gib': torch.cuda.max_memory_allocated()/1024**3, 'new_solver_answers': 0, 'query_outcome_array_read': False}
    write(dest / 'extract.json', result)
    data.commit()
    return result


def fit():
    import warnings
    import joblib
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    from stability_core import log_loss
    from answer_state_core import combine

    p, source, dest, registration = check()
    if (dest / 'fit_lock.json').exists():
        return read(dest / 'fit_lock.json')
    start = time.time()
    extracted = read(dest / 'extract.json')
    assert sha(dest / 'features.npz') == extracted['features_sha256']
    inputs = rows(dest / 'inputs.jsonl')
    source_arrays = np.load(dest / 'source_arrays.npz')
    raw = dict(np.load(dest / 'features.npz'))
    raw['prefill_cached'] = source_arrays['prefill']
    raw['length_only'] = np.log1p([len(r['response_tokens']) for r in inputs]).reshape(-1, 1)
    roles = np.array([r['role'] for r in inputs])
    groups = np.array([r['group'] for r in inputs])
    tr, dev, query = (np.flatnonzero(roles == role) for role in ['train', 'dev', 'query'])
    y = source_arrays['labels']
    assert np.isnan(y[query]).all()
    scalers, scaled = {}, {}
    for name, x in raw.items():
        scalers[name] = StandardScaler().fit(x[tr])
        scaled[name] = scalers[name].transform(x).astype(np.float32)
    scaled.update(combine(scaled['prefill_cached'], scaled['post_answer'], scaled['length_only']))
    dev_weights = np.array([1/(3*np.sum(groups[dev] == g)) for g in groups[dev]])
    predictions, grids, scores, choices, train_scores, iterations, models = {}, {}, {}, {}, {}, {}, {}
    query_mask = np.array([r['suite'] == 'mmlu_covered' for r in rows(source / 'records.jsonl') if r['role'] == 'query'])
    cached_pred = np.load(source / 'baseline_predictions.npz')['mmlu_only__s467__solver_linear'][query_mask]
    for name in p['arms']:
        x = np.column_stack([scaled[name], source_arrays['policy']])
        grid = p['fit']['length_C_reference_grid' if name == 'length_only' else 'state_C_reference_grid']
        trial_pred, trial_dev, trial_train, trial_iterations, trial_models = [], [], [], [], []
        for c in grid:
            model = LogisticRegression(C=c*p['fit']['reference_n']/len(tr), max_iter=3000, tol=1e-5)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                model.fit(x[tr], y[tr], sample_weight=np.ones(len(tr), dtype=np.float32))
            assert not any(issubclass(v.category, ConvergenceWarning) for v in caught)
            pp = model.predict_proba(x)[:, 1]
            trial_pred.append(pp)
            trial_dev.append(float(log_loss(y[dev], pp[dev]) @ dev_weights))
            trial_train.append(float(log_loss(y[tr], pp[tr]).mean()))
            trial_iterations.append(int(model.n_iter_.max()))
            trial_models.append(model)
        best = int(np.argmin(trial_dev))
        grids[name] = grid
        scores[name], choices[name], train_scores[name], iterations[name] = trial_dev, best, trial_train, trial_iterations
        predictions[name] = trial_pred[best][query]
        predictions['grid__' + name] = np.asarray(trial_pred)[:, query]
        predictions['dev_grid__' + name] = np.asarray(trial_pred)[:, dev]
        models[name] = trial_models
        print(json.dumps({'arm': name, 'dev_nll': trial_dev[best], 'C_reference': grid[best]}), flush=True)
    replay_error = float(np.max(abs(predictions['prefill_cached']-cached_pred)))
    assert replay_error < 1e-6, replay_error
    old_dev = read(source / 'baseline_lock.json')['cases']['mmlu_only__s467']['models']['solver_linear']['source_dev_macro_nll']
    assert abs(scores['prefill_cached'][choices['prefill_cached']]-old_dev) < 1e-6
    predictions['query_mask'] = query_mask
    np.savez(dest / 'predictions.npz', **predictions)
    joblib.dump({'scalers': scalers, 'models': models, 'choices': choices}, dest / 'fits.joblib')
    result = {'locked_unix': time.time(), 'query_outcome_array_read': False, 'code_sha256': code_hashes(),
              'artifacts_sha256': {n: sha(dest / n) for n in ['prepare.json', 'extract.json', 'features.npz', 'predictions.npz', 'fits.joblib']},
              'source_sha256': registration['source_sha256'], 'grids': grids, 'selected_indices': choices,
              'dev_nll': scores, 'train_nll': train_scores, 'iterations': iterations,
              'baseline_prediction_max_error': replay_error, 'seconds': time.time()-start, 'fits': sum(map(len, grids.values()))}
    write(dest / 'fit_lock.json', result)
    data.commit()
    return result


def evaluate():
    import numpy as np
    from stability_core import matrix_metrics, weighted_auc
    from answer_state_core import binary_metrics

    p, source, dest, registration = check()
    start = time.time()
    lock = read(dest / 'fit_lock.json')
    assert not lock['query_outcome_array_read'] and lock['locked_unix'] < start
    assert lock['code_sha256'] == code_hashes()
    assert all(sha(dest / n) == h for n, h in lock['artifacts_sha256'].items())
    pp = np.load(dest / 'predictions.npz')
    inputs = rows(dest / 'inputs.jsonl')
    groups = np.array([r['group'] for r in inputs if r['role'] == 'query'])
    outcome_hash = sha(source / 'query_outcomes.npz')
    assert outcome_hash == read(source / 'evaluation.json')['query_outcomes_sha256']
    y = np.load(source / 'query_outcomes.npz')['y'][pp['query_mask']]
    assert len(y) == 600 and np.isin(y, [0, 1]).all()
    source_arrays = np.load(dest / 'source_arrays.npz')
    constants = np.empty(len(y))
    for g in p['data']['subjects']:
        at = [i for i, r in enumerate(inputs) if r['role'] == 'train' and r['group'] == g]
        constants[groups == g] = (source_arrays['labels'][at].sum()+.5)/(len(at)+1)
    preds = {name: pp[name] for name in p['arms']}
    preds['training_subject_constant'] = constants
    rng = np.random.default_rng(p['evaluation']['bootstrap_seed'])
    count = p['evaluation']['bootstrap_draws']
    draws = {g: rng.multinomial(int(np.sum(groups == g)), np.full(np.sum(groups == g), 1/np.sum(groups == g)), size=count)
             for g in p['data']['subjects']}

    def summary(pred):
        result, by_group = matrix_metrics(y, pred, groups)
        result = {k: float(v) for k, v in result.items()}
        details, boots = {}, []
        for g in p['data']['subjects']:
            at = groups == g
            yy, prob = y[at], pred[at]
            metrics = binary_metrics(yy, prob)
            bb = {k: draws[g] @ v/len(yy) for k, v in metrics.items()}
            bb['auroc'] = weighted_auc(yy, prob, draws[g])
            bb['score_mae_pp'] = 100*abs(draws[g]@(prob-yy)/len(yy))
            bb['bias_pp'] = 100*(draws[g]@(prob-yy)/len(yy))
            boots.append(bb)
            bins = []
            assignments = np.minimum(9, (prob*10).astype(int))
            for k in range(10):
                mask = assignments == k
                bins.append({'lo': k/10, 'hi': (k+1)/10, 'n': int(mask.sum()),
                             'predicted': float(prob[mask].mean()) if mask.any() else None,
                             'observed': float(yy[mask].mean()) if mask.any() else None})
            details[g] = {**{k: float(v) for k, v in by_group[g].items()},
                          'accuracy': float(metrics['accuracy'].mean()), 'observed': float(yy.mean()),
                          'predicted': float(prob.mean()), 'calibration_bins': bins}
        result['accuracy'] = float(np.mean([v['accuracy'] for v in details.values()]))
        return result, details, {k: np.mean([b[k] for b in boots], axis=0) for k in boots[0]}

    arms, boot = {}, {}
    for name, pred in preds.items():
        metrics, by_group, boot[name] = summary(pred)
        arms[name] = {'metrics': metrics, 'groups': by_group}
    assert abs(arms['prefill_cached']['metrics']['nll']-.6178282130695114) < 1e-6
    contrasts = {}
    comparisons = [(name, 'prefill_cached') for name in preds if name != 'prefill_cached']
    comparisons += [('post_answer', 'prefill_plus_length'), ('prefill_plus_post', 'prefill_plus_length')]
    for a, b in comparisons:
        contrasts[a + '__minus__' + b] = {
            'delta': {k: arms[a]['metrics'][k]-arms[b]['metrics'][k] for k in boot[a]},
            'ci95': {k: np.quantile(boot[a][k]-boot[b][k], [.025, .975]).tolist() for k in boot[a]}}
    candidates = {}
    for name in p['arms']:
        candidates[name] = []
        dev_roles = np.array([r['group'] for r in inputs if r['role'] == 'dev'])
        dev_y = source_arrays['labels'][[r['role'] == 'dev' for r in inputs]]
        for j, c in enumerate(lock['grids'][name]):
            metrics, _ = matrix_metrics(y, pp['grid__'+name][j], groups)
            replay_dev = np.mean([binary_metrics(dev_y[dev_roles == g], pp['dev_grid__'+name][j][dev_roles == g])['nll'].mean() for g in p['data']['subjects']])
            assert abs(replay_dev-lock['dev_nll'][name][j]) < 1e-12
            candidates[name].append({'C_reference': c, 'train_nll': lock['train_nll'][name][j],
                                     'dev_nll': float(replay_dev), 'query': {k: float(v) for k, v in metrics.items()}})
        assert lock['selected_indices'][name] == int(np.argmin(lock['dev_nll'][name]))
        assert np.array_equal(pp[name], pp['grid__'+name][lock['selected_indices'][name]])
    primary = contrasts['post_answer__minus__prefill_cached']
    checks = {'baseline_reproduced': True, 'source_hashes_unchanged': all(sha(Path(n)) == h for n, h in registration['source_sha256'].items()),
              'artifacts_unchanged': all(sha(dest / n) == h for n, h in lock['artifacts_sha256'].items()),
              'all_arms_present': set(preds) == set(p['arms']) | {'training_subject_constant'},
              'prediction_lock_precedes_outcome_array': lock['locked_unix'] < start,
              'all_dev_selections_replayed': True, 'fit_query_disjoint': registration['fit_query_disjoint'],
              'all_fits_converged': max(max(v) for v in lock['iterations'].values()) < 3000,
              'causal_prefix_check': read(dest / 'extract.json')['causal_suffix_replacement_exact']}
    assert all(checks.values())
    result = {'protocol': p, 'arms': arms, 'contrasts': contrasts, 'candidate_grid': candidates,
              'constant_relative_nll': {k: 1-v['metrics']['nll']/arms['training_subject_constant']['metrics']['nll'] for k, v in arms.items()},
              'primary_support_rule_met': bool(primary['delta']['nll'] <= -.010 and primary['ci95']['nll'][1] < 0 and primary['delta']['brier'] < 0),
              'query_outcomes_sha256': outcome_hash, 'fit_lock_sha256': sha(dest / 'fit_lock.json'),
              'checks': checks, 'execution': {'extract': read(dest / 'extract.json'), 'fit_seconds': lock['seconds'], 'score_seconds': time.time()-start},
              'scope': 'Full-answer observations are privileged diagnostics, not improved pre-answer predictions. Existing official labels and queries are unchanged.'}
    write(dest / 'results.json', result)
    data.commit()
    return result


@app.function(image=gpu_image, cpu=4, memory=16384, timeout=1200, max_containers=1,
              volumes={'/runs': data, '/cache': cache}, retries=0, scaledown_window=5)
def preflight():
    import sys
    sys.path.insert(0, str(REMOTE))
    data.reload()
    return prepare()


@app.function(image=gpu_image, gpu='A100-80GB', cpu=8, memory=32768, timeout=3600,
              max_containers=1, volumes={'/runs': data, '/cache': cache}, retries=0, scaledown_window=5)
def extraction():
    import sys
    sys.path.insert(0, str(REMOTE))
    data.reload()
    return extract()


@app.function(image=base, cpu=4, memory=16384, timeout=1200, max_containers=1,
              volumes={'/runs': data}, retries=0, scaledown_window=5)
def cpu(stage):
    import sys
    sys.path.insert(0, str(REMOTE))
    data.reload()
    return {'fit': fit, 'evaluate': evaluate}[stage]()


def export(stage, value):
    write(LOCAL / ('answer_state_' + stage + '.json'), value)
    print(json.dumps({'stage': stage, 'completed': True,
                      'metrics': {k: v['metrics'] for k, v in value.get('arms', {}).items()}}, allow_nan=False), flush=True)


@app.local_entrypoint()
def main(stage: str = 'pipeline'):
    if stage == 'pipeline':
        export('prepare', preflight.remote())
        export('extract', extraction.remote())
        export('fit', cpu.remote('fit'))
        export('results', cpu.remote('evaluate'))
    elif stage == 'prepare':
        export(stage, preflight.remote())
    elif stage == 'extract':
        export(stage, extraction.remote())
    else:
        export('results' if stage == 'evaluate' else stage, cpu.remote(stage))
