"""Registered 1.7B partial-execution comparison; raw artifacts stay on Modal."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import modal

LOCAL = Path(__file__).resolve().parent
REMOTE = Path('/root/partial_execution')
FILES = ['partial_execution.py', 'partial_execution_core.py', 'partial_execution_protocol.json',
         'answer_state_core.py', 'stability_core.py']
app = modal.App('cs467-1b-partial-execution')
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
    return [json.loads(line) for line in Path(path).open()]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def code_hashes():
    return {name: sha(REMOTE / name) for name in FILES}


def setup():
    p = read(REMOTE / 'partial_execution_protocol.json')
    return p, Path(p['source']), Path(p['parent']), Path(p['destination'])


def check():
    p, source, parent, dest = setup()
    registered = read(dest / 'prepare.json')
    assert registered['code_sha256'] == code_hashes(), 'Registered code changed'
    assert all(sha(Path(n)) == h for n, h in registered['source_sha256'].items())
    assert all(sha(dest / n) == h for n, h in registered['artifacts_sha256'].items())
    return p, source, parent, dest, registered


def prepare():
    import numpy as np
    from partial_execution_core import prefix_payload

    p, source, parent, dest = setup()
    if (dest / 'prepare.json').exists():
        return check()[-1]
    start = time.time()
    old = read(parent / 'prepare.json')
    assert all(sha(parent / n) == h for n, h in old['artifacts_sha256'].items())
    old_protocol = read(parent / 'code/answer_state_protocol.json')
    assert p['solver'] == old_protocol['solver']
    assert all(sha(Path(n)) == h for n, h in old['source_sha256'].items())
    rr = rows(parent / 'inputs.jsonl')
    arrays = np.load(parent / 'source_arrays.npz')
    assert len(rr) == 2783 and np.array_equal(arrays['indices'], [r['index'] for r in rr])
    assert np.isnan(arrays['labels'][[r['role'] == 'query' for r in rr]]).all()
    for role, n in [('train', 2015), ('dev', 168), ('query', 600)]:
        assert sum(r['role'] == role for r in rr) == n
    ids = {role: {r['task_id'] for r in rr if r['role'] == role} for role in ['train', 'dev', 'query']}
    assert not ids['train'] & ids['dev'] and not ids['train'] & ids['query'] and not ids['dev'] & ids['query']
    all_original = rows(source / 'records.jsonl')
    original_query = [r for r in all_original if r['role'] == 'query']
    query_mask = np.array([r['suite'] == 'mmlu_covered' for r in original_query])
    assert [r['index'] for r in original_query if r['suite'] == 'mmlu_covered'] == [r['index'] for r in rr if r['role'] == 'query']
    meta, payloads, counts = [], [], {}
    for i, row in enumerate(rr):
        meta.append({k: row[k] for k in ['index', 'task_id', 'role', 'group']})
        meta[-1].update(prompt_length=len(row['prompt_tokens']), response_length=len(row['response_tokens']))
        for k in p['data']['checkpoints']:
            payload = prefix_payload(row, i, k)
            if payload is not None:
                payloads.append(payload)
    for k in p['data']['checkpoints']:
        selected = [r for r in meta if r['response_length'] > k]
        counts[str(k)] = {role: dict(Counter(r['group'] for r in selected if r['role'] == role)) for role in ids}
        assert {role: sum(groups.values()) for role, groups in counts[str(k)].items()} == p['data']['expected_eligible'][str(k)]
    assert all(set(v) == {'position', 'checkpoint', 'prompt_tokens', 'prefix_tokens'} and len(v['prefix_tokens']) == v['checkpoint'] for v in payloads)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'code').mkdir(exist_ok=True)
    for name in FILES:
        (dest / 'code' / name).write_bytes((REMOTE / name).read_bytes())
    write(dest / 'metadata.json', meta)
    (dest / 'prefix_inputs.jsonl').write_text(''.join(json.dumps(v) + '\n' for v in payloads))
    np.save(dest / 'query_mask.npy', query_mask)
    sources = {str(parent / n): sha(parent / n) for n in ['prepare.json', 'inputs.jsonl', 'source_arrays.npz', 'fit_lock.json', 'predictions.npz']}
    sources[str(source / 'records.jsonl')] = sha(source / 'records.jsonl')
    result = {'registered_unix': start, 'completed_unix': time.time(), 'code_sha256': code_hashes(),
              'source_sha256': sources, 'artifacts_sha256': {n: sha(dest / n) for n in ['metadata.json', 'prefix_inputs.jsonl', 'query_mask.npy']},
              'eligible_counts': counts, 'payloads': len(payloads), 'gpu_payload_fields': sorted(payloads[0]),
              'max_prefix_replay_tokens': max(len(v['prompt_tokens'])+v['checkpoint'] for v in payloads),
              'original_prompts_and_splits_verified': True, 'fit_dev_query_disjoint': True,
              'query_outcomes_read': False, 'full_suffix_in_gpu_payload': False, 'new_solver_answers': 0}
    write(dest / 'prepare.json', result)
    data.commit()
    return result


def extract():
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    p, source, parent, dest, registration = check()
    if (dest / 'extract.json').exists():
        result = read(dest / 'extract.json')
        assert result['features_sha256'] == sha(dest / 'features.npz')
        return result
    start = time.time()
    meta, payloads = read(dest / 'metadata.json'), rows(dest / 'prefix_inputs.jsonl')
    spec = p['solver']
    tok = AutoTokenizer.from_pretrained(spec['model'], revision=spec['revision'], local_files_only=True)
    model = AutoModel.from_pretrained(spec['model'], revision=spec['revision'], torch_dtype=torch.bfloat16,
                                    attn_implementation='sdpa', device_map='cuda', local_files_only=True).eval()
    assert len(model.layers) == spec['layers'] and model.config.hidden_size == spec['hidden_size']
    features = {f'{name}_{k}': np.full((len(meta), spec['hidden_size']), np.nan, dtype=np.float32)
                for k in p['data']['checkpoints'] for name in ['prefill_replayed', 'current']}

    def forward(sequences):
        width = max(map(len, sequences))
        ids = torch.full((len(sequences), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, seq in enumerate(sequences):
            ids[j, -len(seq):] = torch.tensor(seq)
            mask[j, -len(seq):] = 1
        return model(input_ids=ids.cuda(), attention_mask=mask.cuda(),
                     position_ids=(mask.cumsum(-1)-1).clamp_min(0).cuda(), use_cache=False).last_hidden_state

    causal_checks = []
    with torch.inference_mode():
        for group in p['data']['subjects']:
            v = next(v for v in payloads if v['checkpoint'] == 128 and meta[v['position']]['group'] == group)
            prompt, prefix = v['prompt_tokens'], v['prefix_tokens']
            short = forward([prompt + prefix[:64]])[0, -1].float()
            long = forward([prompt + prefix])[0, len(prompt)+63].float()
            changed = forward([prompt + prefix[:64] + [tok.encode('.', add_special_tokens=False)[0]]*64])[0, len(prompt)+63].float()
            cosine = float(torch.nn.functional.cosine_similarity(short, long, dim=0))
            equal = bool(torch.equal(long, changed))
            assert cosine > .999 and equal
            causal_checks.append({'subject': group, 'short_long_cosine': cosine, 'suffix_replacement_exact': equal})
        del short, long, changed
        order = sorted(payloads, key=lambda v: len(v['prompt_tokens'])+v['checkpoint'])
        batches, batch = [], []
        for v in order:
            length = len(v['prompt_tokens'])+v['checkpoint']
            if batch and (len(batch) >= p['resources']['batch_size'] or (len(batch)+1)*length > p['resources']['max_batch_tokens']):
                batches.append(batch)
                batch = []
            batch.append(v)
        if batch:
            batches.append(batch)
        completed = 0
        for batch in batches:
            hidden = forward([v['prompt_tokens']+v['prefix_tokens'] for v in batch])
            for j, v in enumerate(batch):
                i, k = v['position'], v['checkpoint']
                features[f'current_{k}'][i] = hidden[j, -1].float().cpu().numpy()
                features[f'prefill_replayed_{k}'][i] = hidden[j, -k-1].float().cpu().numpy()
            completed += len(batch)
            if completed % 250 < len(batch) or completed == len(order):
                print(json.dumps({'extracted': completed, 'total': len(order)}), flush=True)
            del hidden
    original = np.load(parent / 'source_arrays.npz')['prefill'].astype(np.float64)
    alignment = {}
    for k in p['data']['checkpoints']:
        eligible = np.array([r['response_length'] > k for r in meta])
        for name in ['current', 'prefill_replayed']:
            assert np.isfinite(features[f'{name}_{k}'][eligible]).all()
            assert np.isnan(features[f'{name}_{k}'][~eligible]).all()
        a, b = original[eligible], features[f'prefill_replayed_{k}'][eligible].astype(np.float64)
        cos = np.sum(a*b, axis=1)/np.sqrt(np.sum(a*a, axis=1)*np.sum(b*b, axis=1))
        assert cos.mean() > .999 and cos.min() > .995
        alignment[str(k)] = {'mean': float(cos.mean()), 'min': float(cos.min())}
    np.savez(dest / 'features.npz', **features)
    result = {'completed_unix': time.time(), 'seconds': time.time()-start, 'features_sha256': sha(dest / 'features.npz'),
              'causal_checks': causal_checks, 'prefill_alignment': alignment, 'payloads': len(payloads),
              'processed_tokens': sum(len(v['prompt_tokens'])+v['checkpoint'] for v in payloads),
              'gpu': torch.cuda.get_device_name(), 'peak_gpu_gib': torch.cuda.max_memory_allocated()/1024**3,
              'torch': str(torch.__version__), 'transformers': str(transformers.__version__),
              'query_outcomes_read': False, 'new_solver_answers': 0, 'all_feature_forwards_end_at_checkpoint': True}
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
    from partial_execution_core import cohort, macro_weights
    from stability_core import log_loss

    p, source, parent, dest, registration = check()
    if (dest / 'fit_lock.json').exists():
        return read(dest / 'fit_lock.json')
    start = time.time()
    assert sha(dest / 'features.npz') == read(dest / 'extract.json')['features_sha256']
    meta, raw, feat = read(dest / 'metadata.json'), np.load(parent / 'source_arrays.npz'), np.load(dest / 'features.npz')
    roles, groups, lengths = (np.array([r[name] for r in meta]) for name in ['role', 'group', 'response_length'])
    q = np.flatnonzero(roles == 'query')
    y = raw['labels']
    assert np.isnan(y[q]).all()
    predictions, trials, choices, scalers, models, counts = {}, {}, {}, {}, {}, {}
    for k in p['data']['checkpoints']:
        tr, dev, query = [cohort(roles, lengths, k, role) for role in ['train', 'dev', 'query']]
        eligible = np.flatnonzero(lengths > k)
        counts[str(k)] = {'train': len(tr), 'dev': len(dev), 'query': len(query)}
        scaled = {}
        for name, values in [('prefill_matched', raw['prefill']), ('current', feat[f'current_{k}'])]:
            scaler = StandardScaler().fit(values[tr])
            z = np.full(values.shape, np.nan, dtype=np.float32)
            z[eligible] = scaler.transform(values[eligible]).astype(np.float32)
            scaled[name] = z
            scalers[f'k{k}__{name}'] = scaler
        scaled['prefill_plus_current'] = np.column_stack([scaled['prefill_matched'], scaled['current']])/np.sqrt(2)
        dw, tw = macro_weights(groups[dev]), macro_weights(groups[tr])
        for name in p['arms']:
            key = f'k{k}__{name}'
            x = np.column_stack([scaled[name], raw['policy']])
            pp, dd, tt, mm, logs = [], [], [], [], []
            for c in p['fit']['C_reference_grid']:
                model = LogisticRegression(C=c*p['fit']['reference_n']/len(tr), max_iter=3000, tol=1e-5)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always', ConvergenceWarning)
                    model.fit(x[tr], y[tr], sample_weight=np.ones(len(tr), dtype=np.float32))
                assert not any(issubclass(v.category, ConvergenceWarning) for v in caught)
                pred = np.full(len(meta), np.nan)
                pred[eligible] = model.predict_proba(x[eligible])[:, 1]
                pp.append(pred[q]); dd.append(pred[dev]); tt.append(pred[tr]); mm.append(model)
                logs.append({'C_reference': c, 'C_actual': model.C,
                             'train_macro_nll': float(log_loss(y[tr], pred[tr]) @ tw),
                             'dev_macro_nll': float(log_loss(y[dev], pred[dev]) @ dw),
                             'iterations': int(model.n_iter_.max())})
            best = int(np.argmin([v['dev_macro_nll'] for v in logs]))
            predictions[key] = pp[best]
            predictions[key+'__grid'] = np.asarray(pp)
            predictions[key+'__dev_grid'] = np.asarray(dd)
            predictions[key+'__train_grid'] = np.asarray(tt)
            choices[key], trials[key], models[key] = best, logs, mm
            print(json.dumps({'arm': key, 'selected': logs[best]}), flush=True)
        constants = np.full(len(q), np.nan)
        for g in p['data']['subjects']:
            at = tr[groups[tr] == g]
            constants[(groups[q] == g) & (lengths[q] > k)] = (y[at].sum()+.5)/(len(at)+1)
        predictions[f'k{k}__constant'] = constants
    np.savez(dest / 'predictions.npz', **predictions)
    joblib.dump({'scalers': scalers, 'models': models, 'choices': choices}, dest / 'fits.joblib')
    result = {'locked_unix': time.time(), 'seconds': time.time()-start, 'fits': sum(len(v) for v in trials.values()),
              'query_outcomes_read': False, 'code_sha256': code_hashes(), 'trials': trials, 'selected_indices': choices,
              'counts': counts, 'artifacts_sha256': {n: sha(dest / n) for n in ['prepare.json', 'extract.json', 'features.npz', 'predictions.npz', 'fits.joblib']}}
    assert result['fits'] == p['fit']['fits']
    write(dest / 'fit_lock.json', result)
    data.commit()
    return result


def summarize_cohort(y, groups, predictions, comparisons, seed, count):
    import numpy as np
    from partial_execution_core import metrics
    from answer_state_core import binary_metrics
    from stability_core import weighted_auc

    rng = np.random.default_rng(seed)
    draws = {g: rng.multinomial(int(np.sum(groups == g)), np.full(np.sum(groups == g), 1/np.sum(groups == g)), size=count)
             for g in sorted(set(groups))}
    arms, boot = {}, {}
    for name, pred in predictions.items():
        assert np.isfinite(pred).all() and np.all((pred >= 0) & (pred <= 1))
        arms[name] = metrics(y, pred, groups)
        parts = []
        for g in draws:
            at = groups == g
            yy, pp = y[at], pred[at]
            vals = binary_metrics(yy, pp)
            bb = {key: draws[g] @ v/len(yy) for key, v in vals.items()}
            bb['score_mae_pp'] = 100*abs(draws[g]@(pp-yy)/len(yy))
            bb['bias_pp'] = 100*(draws[g]@(pp-yy)/len(yy))
            bb['auroc'] = weighted_auc(yy, pp, draws[g])
            parts.append(bb)
        boot[name] = {key: np.mean([b[key] for b in parts], axis=0) for key in parts[0]}
    contrasts = {}
    for a, b in comparisons:
        differences, intervals = {}, {}
        for key in boot[a]:
            va, vb = arms[a]['metrics'][key], arms[b]['metrics'][key]
            differences[key] = va-vb if va is not None and vb is not None else None
            samples = boot[a][key]-boot[b][key]
            finite = samples[np.isfinite(samples)]
            intervals[key] = np.quantile(finite, [.025, .975]).tolist() if len(finite) else None
        contrasts[a+'__minus__'+b] = {'delta': differences, 'ci95': intervals}
    return {'questions': len(y), 'counts': dict(Counter(groups)), 'arms': arms, 'contrasts': contrasts}


def evaluate():
    import numpy as np
    from partial_execution_core import cohort, macro_weights, metrics
    from stability_core import log_loss

    p, source, parent, dest, registration = check()
    start = time.time()
    lock = read(dest / 'fit_lock.json')
    assert not lock['query_outcomes_read'] and lock['locked_unix'] < start
    assert lock['code_sha256'] == code_hashes()
    assert all(sha(dest / n) == h for n, h in lock['artifacts_sha256'].items())
    pp, meta = np.load(dest / 'predictions.npz'), read(dest / 'metadata.json')
    roles, groups, lengths = (np.array([r[name] for r in meta]) for name in ['role', 'group', 'response_length'])
    q = np.flatnonzero(roles == 'query')
    qg, ql = groups[q], lengths[q]
    outcome_hash = sha(source / 'query_outcomes.npz')
    assert outcome_hash == read(source / 'evaluation.json')['query_outcomes_sha256']
    y = np.load(source / 'query_outcomes.npz')['y'][np.load(dest / 'query_mask.npy')]
    assert len(y) == len(q) == 600 and np.isin(y, [0, 1]).all()
    raw = np.load(parent / 'source_arrays.npz')
    parent_lock = read(parent / 'fit_lock.json')
    assert sha(parent / 'predictions.npz') == parent_lock['artifacts_sha256']['predictions.npz']
    old_pred = np.load(parent / 'predictions.npz')
    full_prefill = old_pred['prefill_cached']
    endpoint = old_pred['prefill_plus_post']
    original = metrics(y, full_prefill, qg)
    assert abs(original['metrics']['nll']-.6178282130695114) < 1e-6
    comparisons = [(name, 'prefill_matched') for name in ['current', 'prefill_plus_current']]
    comparisons += [(name, 'prefill_full_training') for name in p['arms']]
    comparisons += [('prefill_plus_current', 'current')]
    comparisons += [(name, 'constant') for name in p['arms']+['prefill_full_training']]
    results, cost, grids = {}, {}, {}
    prompt_tokens = sum(meta[i]['prompt_length'] for i in q)
    for k in p['data']['checkpoints']:
        use = ql > k
        predictions = {name: pp[f'k{k}__{name}'][use] for name in p['arms']}
        predictions.update(constant=pp[f'k{k}__constant'][use], prefill_full_training=full_prefill[use], privileged_endpoint_full_training=endpoint[use])
        out = summarize_cohort(y[use], qg[use], predictions, comparisons,
                               p['evaluation']['bootstrap_seed']+k, p['evaluation']['bootstrap_draws'])
        out['relative_nll_gain_vs_constant'] = {name: 1-v['metrics']['nll']/out['arms']['constant']['metrics']['nll'] for name, v in out['arms'].items()}
        out['completed_separately'] = {'questions': int((~use).sum()), 'official_success_rate': float(y[~use].mean()),
                                      'prefill_full_training': metrics(y[~use], full_prefill[~use], qg[~use])}
        results[str(k)] = out
        tr, dev = [cohort(roles, lengths, k, role) for role in ['train', 'dev']]
        for name in p['arms']:
            key = f'k{k}__{name}'
            trials = lock['trials'][key]
            best = int(np.argmin([v['dev_macro_nll'] for v in trials]))
            assert lock['selected_indices'][key] == best
            assert np.array_equal(pp[key][use], pp[key+'__grid'][best, use])
            assert np.isnan(pp[key][~use]).all()
            grids[key] = []
            for j, trial in enumerate(trials):
                dd = float(log_loss(raw['labels'][dev], pp[key+'__dev_grid'][j]) @ macro_weights(groups[dev]))
                tt = float(log_loss(raw['labels'][tr], pp[key+'__train_grid'][j]) @ macro_weights(groups[tr]))
                assert abs(dd-trial['dev_macro_nll']) < 1e-12 and abs(tt-trial['train_macro_nll']) < 1e-12
                grids[key].append({**trial, 'selected': j == best, 'query': metrics(y[use], pp[key+'__grid'][j, use], qg[use])['metrics']})
        remaining = int(np.maximum(ql-k, 0).sum())
        cost[str(k)] = {'queries': len(q), 'unfinished': int(use.sum()), 'completed': int((~use).sum()),
                        'prompt_tokens': prompt_tokens, 'total_response_tokens': int(ql.sum()),
                        'consumed_response_tokens': int(np.minimum(ql, k).sum()), 'remaining_response_tokens': remaining,
                        'remaining_response_fraction': remaining/float(ql.sum()),
                        'mean_remaining_per_unfinished': float((ql[use]-k).mean())}
    common_use = ql > 128
    common_preds = {f'k{k}__{name}': pp[f'k{k}__{name}'][common_use] for k in p['data']['checkpoints'] for name in p['arms']}
    common_preds['prefill_full_training'] = full_prefill[common_use]
    common_pairs = [(f'k128__{name}', f'k64__{name}') for name in p['arms']]
    common = summarize_cohort(y[common_use], qg[common_use], common_preds, common_pairs,
                              p['evaluation']['bootstrap_seed']+512, p['evaluation']['bootstrap_draws'])
    primary = results['128']['contrasts']['prefill_plus_current__minus__prefill_matched']
    practical = results['128']['contrasts']['prefill_plus_current__minus__prefill_full_training']
    checks = {'parent_artifacts_unchanged': True, 'source_hashes_unchanged': all(sha(Path(n)) == h for n, h in registration['source_sha256'].items()),
              'all_fits_converged': all(v['iterations'] < 3000 for vv in lock['trials'].values() for v in vv),
              'all_grid_selections_replayed': True, 'query_predictions_locked_before_outcomes': True,
              'full_prefill_baseline_reproduced': True, 'fit_dev_query_disjoint': registration['fit_dev_query_disjoint'],
              'no_suffix_in_gpu_payload': not registration['full_suffix_in_gpu_payload'],
              'all_feature_forwards_end_at_checkpoint': read(dest / 'extract.json')['all_feature_forwards_end_at_checkpoint'],
              'causal_checks_pass': all(v['suffix_replacement_exact'] for v in read(dest / 'extract.json')['causal_checks']),
              'counts_match_registered': lock['counts'] == p['data']['expected_eligible'],
              'completed_excluded_from_forecast_metrics': True}
    assert all(checks.values())
    result = {'protocol': p, 'by_checkpoint': results, 'common_unfinished_128': common, 'candidate_grid': grids,
              'original_full_query_prefill': original, 'cost': cost, 'checks': checks,
              'primary_support_rule_met': bool(primary['delta']['nll'] <= -.010 and primary['ci95']['nll'][1] < 0 and primary['delta']['brier'] < 0),
              'practical_nll_and_brier_improve': bool(practical['delta']['nll'] < 0 and practical['delta']['brier'] < 0),
              'practical_nll_ci_below_zero': bool(practical['ci95']['nll'][1] < 0),
              'query_outcomes_sha256': outcome_hash, 'fit_lock_sha256': sha(dest / 'fit_lock.json'),
              'execution': {'extract': read(dest / 'extract.json'), 'fit_seconds': lock['seconds'], 'score_seconds': time.time()-start},
              'scope': 'Replay of existing official answers. Partial states read only observed prefixes. No new benchmark score or certified stopping policy.'}
    write(dest / 'results.json', result)
    data.commit()
    return result


@app.function(image=base, cpu=4, memory=16384, timeout=1200, max_containers=1,
              volumes={'/runs': data}, retries=0, scaledown_window=5)
def cpu(stage):
    import sys
    sys.path.insert(0, str(REMOTE))
    data.reload()
    return {'prepare': prepare, 'fit': fit, 'evaluate': evaluate}[stage]()


@app.function(image=gpu_image, gpu='A100-80GB', cpu=8, memory=32768, timeout=1800,
              max_containers=1, volumes={'/runs': data, '/cache': cache}, retries=0, scaledown_window=5)
def gpu():
    import sys
    sys.path.insert(0, str(REMOTE))
    data.reload()
    return extract()


def export(stage, value):
    write(LOCAL / ('partial_execution_' + stage + '.json'), value)
    brief = {key: value[key] for key in ['seconds', 'eligible_counts', 'primary_support_rule_met'] if key in value}
    if stage == 'results':
        brief['metrics'] = {k: {name: v['metrics'] for name, v in out['arms'].items()} for k, out in value['by_checkpoint'].items()}
    print(json.dumps({'stage': stage, 'completed': True, **brief}), flush=True)


@app.local_entrypoint()
def main(stage: str = 'pipeline'):
    if stage == 'pipeline':
        export('prepare', cpu.remote('prepare'))
        export('extract', gpu.remote())
        export('fit', cpu.remote('fit'))
        export('results', cpu.remote('evaluate'))
    elif stage == 'extract':
        export(stage, gpu.remote())
    else:
        export('results' if stage == 'evaluate' else stage, cpu.remote(stage))
