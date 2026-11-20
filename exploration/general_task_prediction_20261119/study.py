"""Complete-task difficulty prediction. Raw data and learned artifacts stay on Modal."""
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from contracts import text_hash, validate_payload, validate_design, validate_claim_report
from inventory import canonical

CODE = Path('/root/task_prediction')
INFO = Path('/runs/cs467-information-channels-20261113-v1')
SCALE = Path('/runs/cs467-sample-scale-20261107-v1')
BEHAVIOR = Path('/runs/cs467-behavior-methods-20261119-v1')
INSTRUCTION = Path('/runs/cs467-instruction-transfer-20261118-v1')
LEGACY = Path('/runs/cs467-smaller-solver-20261106-v1')
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
CODE_FILES = ['study.py', 'models.py', 'scoring.py', 'contracts.py', 'runner.py', 'protocol.json']


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(s) for s in Path(path).open()]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan():
    return read(CODE / 'protocol.json')


def config():
    return plan()['execution_round']


def root():
    return Path(plan()['run']) / config()['root_subdirectory']


def hashes():
    return {name: sha(CODE / name) for name in CODE_FILES}


def check():
    manifest = read(root() / 'manifest.json')
    assert manifest['code_sha256'] == hashes(), 'Registered execution source changed'
    assert sha(root() / 'records.jsonl') == manifest['records_sha256']
    assert sha(root() / 'fit_labels.npy') == manifest['fit_labels_sha256']
    return manifest


def register_execution(commit):
    """Finish code registration after data preparation and before the first fit."""
    R = root()
    m = read(R / 'manifest.json')
    assert not (R / 'text_lock.json').exists() and not (R / 'outcome_encoder.pt').exists()
    assert not (R / 'baseline_lock.json').exists() and not list(R.glob('neural_s*'))
    assert sha(R / 'records.jsonl') == m['records_sha256']
    assert sha(R / 'fit_labels.npy') == m['fit_labels_sha256']
    m['pre_fit_code_completion'] = {'registered_unix': time.time(), 'previous_code_sha256': m['code_sha256'],
                                   'reason': 'Complete runner, scoring and self-exclusion checks before any fit.'}
    m['code_sha256'] = hashes()
    for name in CODE_FILES:
        (R / 'code' / name).write_bytes((CODE / name).read_bytes())
    write(R / 'manifest.json', m)
    commit()
    return check()


def policy(family):
    if family == 'mmlu':
        return {'temperature': 0, 'max_new_tokens': 2048, 'max_context_tokens': 4096,
                'top_p': 1, 'thinking': False, 'stop': ['Question:']}
    if family in ['ifeval', 'ifbench']:
        return {'temperature': 0, 'max_new_tokens': 4096, 'max_context_tokens': 8192,
                'top_p': 1, 'thinking': False, 'stop': []}
    p = read(LEGACY / 'protocol.json')
    s = p['sampling']
    return {'temperature': s['temperature'], 'top_p': s['top_p'], 'top_k': s['top_k'],
            'min_p': s['min_p'], 'max_new_tokens': s['max_tokens'], 'thinking': p['thinking']}


def mmlu_labels(requested):
    locations = {'official': Path('/runs/cs467-official-coverage-20261107-v1'),
                 'domain_test': Path('/runs/cs467-domain-experts-20261107-v1'),
                 'fresh': SCALE / 'fresh', 'confirmation': INFO / 'confirmation'}
    result = {}
    grouped = {}
    for source_index, row in requested:
        key = (row['source'], row['official']['category'])
        if key not in grouped:
            obj = read(locations[key[0]] / 'qwen17/labels' / (key[1] + '.json'))
            grouped[key] = dict(zip(obj['indices'], obj['labels']))
        result[source_index] = int(grouped[key][row['source_index']])
    return result


def instruction_labels(requested):
    """Parse outcome fields only for the requested (fit or evaluation) rows."""
    rr = rows(BEHAVIOR / 'records.jsonl')
    result = {}
    needed = set(requested)
    for family in ['ifeval', 'ifbench']:
        source_rows = [r for r in rr if r['benchmark'] == family]
        with (INSTRUCTION / family / 'official_strict.jsonl').open() as stream:
            for local, line in enumerate(stream):
                row = source_rows[local]
                if row['index'] in needed:
                    value = json.loads(line)
                    assert value['prompt'] == row['prompt']
                    result[row['index']] = int(value['follow_all_instructions'])
    assert set(result) == needed
    return result


def prepare_execution(commit):
    P = plan()
    validate_design(P)
    R = root()
    R.mkdir(parents=True, exist_ok=True)
    if (R / 'manifest.json').exists():
        return check()
    audit = read(Path(P['run']) / 'design/data_manifest.json')
    for path, value in audit['source_sha256'].items():
        assert sha(path) == value, path
    global_queries = {r['canonical_task_id'] for r in audit['queries']}
    eligible = {key: {r['source_index'] for r in value} for key, value in audit['eligible_fit_records'].items()}
    M = rows(INFO / 'records.jsonl')
    MP = rows(INFO / 'prompts.jsonl')
    I = rows(BEHAVIOR / 'records.jsonl')
    IP = rows(INSTRUCTION / 'prompts.jsonl')
    L = rows(LEGACY / 'records.jsonl')
    source_features = {'mmlu': np.load(INFO / 'solver.npy', mmap_mode='r'),
                       'instruction': np.load(INSTRUCTION / 'features.npy', mmap_mode='r'),
                       'legacy': np.load(LEGACY / 'features_17.npy', mmap_mode='r')}
    catalog = []
    vectors = []
    authoritative = {}

    def add(source, row, text, role, family, suite, group):
        cid = canonical(row)
        task = {'id': cid, 'text': text, 'sha256': text_hash(text)}
        payload = {'task': task, 'solver_revision': REVISION, 'generation_policy': policy(family), 'history': [],
                   'solver_prefill': {'reference': source + ':' + str(row['index']),
                                      'prompt_sha256': task['sha256'], 'solver_revision': REVISION,
                                      'generated_tokens': 0, 'complete_prompt': True}}
        validate_payload(payload, task, {}, global_queries)
        index = len(catalog)
        catalog.append({'index': index, 'source': source, 'source_index': row['index'], 'role': role,
                        'family': family, 'suite': suite, 'group': group, 'payload': payload})
        vectors.append(source_features[source][row['index']])
        authoritative[index] = task

    for row, prompt in zip(M, MP):
        role = row['role']
        if role == 'train' and row['index'] not in eligible['mmlu_train']:
            continue
        if role == 'dev' and row['index'] not in eligible['mmlu_dev']:
            continue
        suite = {'test': 'mmlu_covered', 'shift': 'mmlu_subject_shift', 'fresh': 'mmlu_eight_subjects'}.get(role)
        add('mmlu', row, prompt['text'], 'query' if suite else role, 'mmlu', suite,
            row['official']['category'])
    for row in I:
        add('instruction', row, IP[row['index']]['text'], 'support' if row['role'] == 'support' else 'query',
            row['benchmark'], row['benchmark'] + '_queries' if row['role'] == 'query' else None, row['benchmark'])
    for row in L:
        if row['role'] == 'test':
            add('legacy', row, row['prompt'], 'query', 'legacy', 'legacy_four_groups', row['group'])
    train_ids = {r['payload']['task']['id'] for r in catalog if r['role'] in ['train', 'support']}
    dev_ids = {r['payload']['task']['id'] for r in catalog if r['role'] == 'dev'}
    assert not train_ids & global_queries and not dev_ids & global_queries and not train_ids & dev_ids
    query_identity = {(r['suite'], r['index']): r for r in audit['queries'] if r['solver_revision'] == REVISION}
    for row in catalog:
        if row['role'] == 'query':
            frozen = query_identity[(row['suite'], row['source_index'])]
            assert frozen['full_prompt_sha256'] == row['payload']['task']['sha256']
    assert sum(r['role'] == 'query' for r in catalog) == 3157
    fit = [r for r in catalog if r['role'] != 'query']
    # Read only the allowed fit labels. No query outcome array is created here.
    my = mmlu_labels([(r['source_index'], M[r['source_index']]) for r in fit if r['source'] == 'mmlu'])
    iy = instruction_labels([r['source_index'] for r in fit if r['source'] == 'instruction'])
    y = np.full(len(catalog), np.nan, dtype=np.float32)
    for r in fit:
        y[r['index']] = my[r['source_index']] if r['source'] == 'mmlu' else iy[r['source_index']]
    assert np.isnan(y[[r['role'] == 'query' for r in catalog]]).all()
    assert np.isin(y[[r['role'] != 'query' for r in catalog]], [0, 1]).all()
    (R / 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in catalog))
    np.save(R / 'solver.npy', np.asarray(vectors, dtype=np.float32))
    np.save(R / 'fit_labels.npy', y)
    # All future support identities are fixed before fitting.
    ss = read(BEHAVIOR / 'splits.json')
    mapping = {r['source_index']: r['index'] for r in catalog if r['source'] == 'instruction'}
    orders = {family: {str(seed): [mapping[i] for i in ss[family]['orders'][str(seed)]]
                       for seed in config()['seeds']} for family in ['ifeval', 'ifbench']}
    write(R / 'support_orders.json', orders)
    for name in CODE_FILES:
        path = R / 'code' / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes((CODE / name).read_bytes())
    source_hashes = dict(audit['source_sha256'])
    source_hashes.update({str(p): sha(p) for p in [INFO / 'solver.npy', INSTRUCTION / 'features.npy',
                                                  LEGACY / 'features_17.npy', BEHAVIOR / 'splits.json']})
    manifest = {'registered_unix': time.time(), 'code_sha256': hashes(), 'source_sha256': source_hashes,
                'data_preflight_manifest_sha256': sha(Path(P['run']) / 'design/data_manifest.json'),
                'records_sha256': sha(R / 'records.jsonl'), 'fit_labels_sha256': sha(R / 'fit_labels.npy'),
                'solver_sha256': sha(R / 'solver.npy'), 'support_orders_sha256': sha(R / 'support_orders.json'),
                'query_labels_read': False, 'new_solver_rollouts': False,
                'summary': {'records': len(catalog), 'roles': dict(Counter(r['role'] for r in catalog)),
                            'query_suites': dict(Counter(r['suite'] for r in catalog if r['role'] == 'query')),
                            'global_train_dev_query_disjoint': True, 'full_prompt_matches_preflight': True,
                            'old_8b_results': 'retained separately; no new 8B fit in this round',
                            'novelty': 'previously inspected regression suites'}}
    write(R / 'manifest.json', manifest)
    commit()
    return manifest


def catalog():
    return rows(root() / 'records.jsonl')


def fit_data():
    rr = catalog()
    y = np.load(root() / 'fit_labels.npy')
    assert np.isnan(y[[r['role'] == 'query' for r in rr]]).all()
    return rr, y


def nll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def dev_score(y, p, groups):
    values = nll(y, p)
    return float(np.mean([values[groups == g].mean() for g in sorted(set(groups))]))


def extract_text(commit):
    import torch
    from transformers import AutoTokenizer
    from models import FullTaskEncoder, encoder_predict, token_batch, trainable_state, load_trainable
    check()
    R = root()
    if (R / 'text_lock.json').exists():
        return read(R / 'text_lock.json')
    c = config()
    rr, y = fit_data()
    tokenizer = AutoTokenizer.from_pretrained(c['encoder']['model'], revision=c['encoder']['revision'])
    texts = [r['payload']['task']['text'] for r in rr]
    tokens = tokenizer(texts, truncation=False)['input_ids']
    assert max(map(len, tokens)) <= c['encoder']['max_tokens'], 'No silent truncation'
    write(R / 'tokens.json', tokens)
    torch.manual_seed(c['outcome_encoder']['seed'])
    torch.set_num_threads(4)
    model = FullTaskEncoder(c['encoder']).cuda().eval()
    order = sorted(range(len(rr)), key=lambda i: len(tokens[i]))
    start = time.monotonic()
    features = encoder_predict(model, tokens, order, tokenizer.pad_token_id, features=True)
    generic = np.empty_like(features)
    generic[order] = features
    np.save(R / 'generic_text.npy', generic)
    del model
    torch.cuda.empty_cache()
    torch.manual_seed(c['outcome_encoder']['seed'])
    model = FullTaskEncoder(c['encoder'], c['outcome_encoder']).cuda()
    train = np.array([r['index'] for r in rr if r['role'] == 'train'])
    dev = np.array([r['index'] for r in rr if r['role'] == 'dev'])
    groups = np.array([rr[i]['group'] for i in dev])
    yy = torch.as_tensor(y, device='cuda')
    nc = c['outcome_encoder']
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=nc['learning_rate'], weight_decay=nc['weight_decay'])
    best = float('inf')
    trace = []
    rng = np.random.default_rng(nc['seed'])
    fit_start = time.monotonic()
    for epoch in range(nc['epochs']):
        model.train()
        order_train = rng.permutation(train)
        losses = []
        for off in range(0, len(train), nc['batch_size']):
            ii = order_train[off:off + nc['batch_size']].tolist()
            optimizer.zero_grad(set_to_none=True)
            z = model(token_batch(tokens, ii, tokenizer.pad_token_id))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yy[ii])
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], nc['gradient_clip'])
            optimizer.step()
            losses.append(float(loss.detach()))
        p = expit(encoder_predict(model, tokens, dev.tolist(), tokenizer.pad_token_id))
        score = dev_score(y[dev], p, groups)
        trace.append({'epoch': epoch + 1, 'train_nll': float(np.mean(losses)), 'source_dev_macro_nll': score})
        if score < best:
            best = score
            best_epoch = epoch + 1
            torch.save(trainable_state(model), R / 'outcome_encoder.pt')
        print(json.dumps({'encoder_epoch': epoch + 1, 'source_dev_nll': score}), flush=True)
    fit_seconds = time.monotonic() - fit_start
    load_trainable(model, torch.load(R / 'outcome_encoder.pt', weights_only=True))
    features = encoder_predict(model, tokens, order, tokenizer.pad_token_id, features=True)
    outcome = np.empty_like(features)
    outcome[order] = features
    np.save(R / 'outcome_text.npy', outcome)
    # Warm encoder component timing on the same 64 training tasks, independent of query outcomes.
    fixed = train[:64].tolist()
    encoder_predict(model, tokens, fixed, tokenizer.pad_token_id, features=True)
    torch.cuda.synchronize()
    timing = time.perf_counter()
    encoder_predict(model, tokens, fixed, tokenizer.pad_token_id, features=True)
    torch.cuda.synchronize()
    warm_ms = 1000 * (time.perf_counter() - timing) / len(fixed)
    result = {'locked_unix': time.time(), 'query_labels_read': False,
              'feature_sha256': {n: sha(R / n) for n in ['generic_text.npy', 'outcome_text.npy', 'tokens.json', 'outcome_encoder.pt']},
              'encoder_training_trace': trace,
              'summary': {'shape': list(outcome.shape), 'max_prompt_tokens': max(map(len, tokens)),
                          'selected_epoch': best_epoch, 'source_dev_macro_nll': best,
                          'source_training_labels': len(train), 'source_selection_labels': len(dev),
                          'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                          'fit_seconds': fit_seconds, 'total_seconds': time.monotonic() - start,
                          'warm_ms_per_question': warm_ms, 'target_label_encoder_adaptation': False}}
    write(R / 'text_lock.json', result)
    commit()
    return result


def conditions(seed):
    rr = catalog()
    source = [r['index'] for r in rr if r['role'] == 'train']
    order = read(root() / 'support_orders.json')
    pools = {b: order[b][str(seed)] for b in ['ifeval', 'ifbench']}
    yield 'mmlu_only', np.array(source, dtype=int)
    yield 'mixed128', np.array(source + pools['ifeval'] + pools['ifbench'], dtype=int)
    for target, other in [('ifeval', 'ifbench'), ('ifbench', 'ifeval')]:
        for n in [0, 8, 32]:
            yield f'leave_{target}_n{n}', np.array(source + pools[other] + pools[target][:n], dtype=int)


def weights_for(rr, train):
    family = [rr[i]['family'] for i in train]
    counts = Counter(family)
    return np.array([len(train) / (len(counts) * counts[b]) for b in family], dtype=np.float32)


def policy_features(rr):
    return np.array([[r['payload']['generation_policy']['temperature'],
                      np.log2(r['payload']['generation_policy']['max_new_tokens']) / 13,
                      int(r['payload']['generation_policy']['thinking'])] for r in rr], dtype=np.float32)


def case_features(seed, name, train, rr):
    R = root()
    D = R / 'cases' / (name + '_s' + str(seed))
    D.mkdir(parents=True, exist_ok=True)
    if (D / 'features.joblib').exists():
        bundle = joblib.load(D / 'features.joblib')
    else:
        tc = config()['tfidf']
        tf = TfidfVectorizer(ngram_range=tuple(tc['ngram_range']), min_df=tc['min_df'],
                            max_features=tc['max_features'], sublinear_tf=True, token_pattern=r'(?u)\b\w+\b')
        tf.fit([rr[i]['payload']['task']['text'] for i in train])
        rng = np.random.default_rng(tc['projection_seed'])
        projection = rng.normal(size=(len(tf.vocabulary_), tc['memory_lexical_projection'])).astype(np.float32)
        projection /= np.sqrt(tc['memory_lexical_projection'])
        bundle = {'tfidf': tf, 'lexical_projection': projection}
        joblib.dump(bundle, D / 'features.joblib')
    text = bundle['tfidf'].transform([r['payload']['task']['text'] for r in rr])
    lexical = np.asarray(text @ bundle['lexical_projection'], dtype=np.float32)
    raw_task = np.column_stack([np.load(R / 'outcome_text.npy'), lexical])
    ss = StandardScaler().fit(raw_task[train])
    task = ss.transform(raw_task).astype(np.float32)
    solver = np.load(R / 'solver.npy')
    solver_scaler = StandardScaler().fit(solver[train])
    solver = solver_scaler.transform(solver).astype(np.float32)
    policy = policy_features(rr)
    bundle.update({'task_scaler': ss, 'solver_scaler': solver_scaler, 'train': train})
    joblib.dump(bundle, D / 'features.joblib')
    return D, bundle, text, task, solver, policy


def fit_baselines(commit):
    check()
    R = root()
    if (R / 'baseline_lock.json').exists():
        return read(R / 'baseline_lock.json')
    rr, y = fit_data()
    dev = np.array([r['index'] for r in rr if r['role'] == 'dev'])
    query = np.array([r['index'] for r in rr if r['role'] == 'query'])
    groups = np.array([rr[i]['group'] for i in dev])
    generic = np.load(R / 'generic_text.npy')
    outcome = np.load(R / 'outcome_text.npy')
    predictions = {}
    summaries = {}
    started = time.monotonic()
    for seed in config()['seeds']:
        for name, train in conditions(seed):
            D, bundle, text, task, solver, policy = case_features(seed, name, train, rr)
            weights = weights_for(rr, train)
            base = float((weights @ y[train] + .5) / (weights.sum() + 1))
            predictions[f'{name}__s{seed}__rate'] = np.full(len(query), base)
            sources = {'solver_linear': np.column_stack([solver, policy]),
                       'full_task_tfidf': sparse.hstack([text, sparse.csr_matrix(policy)], format='csr')}
            for method, x in [('generic_text_linear', generic), ('outcome_text_linear', outcome)]:
                scale = StandardScaler().fit(x[train])
                sources[method] = np.column_stack([scale.transform(x), policy])
                joblib.dump(scale, D / (method + '_scale.joblib'))
            trials = {}
            for method, x in sources.items():
                c = config()['tfidf'] if method == 'full_task_tfidf' else config()['linear']
                fits = []
                for C in c['C_grid']:
                    model = LogisticRegression(C=C * c['reference_n'] / len(train), max_iter=3000, tol=1e-5)
                    model.fit(x[train], y[train], sample_weight=weights)
                    score = dev_score(y[dev], model.predict_proba(x[dev])[:, 1], groups)
                    fits.append((score, C, model))
                score, C, model = min(fits, key=lambda x: x[0])
                joblib.dump(model, D / (method + '.joblib'))
                predictions[f'{name}__s{seed}__{method}'] = model.predict_proba(x[query])[:, 1]
                trials[method] = {'selected_C_reference': C, 'source_dev_macro_nll': score,
                                  'trials': [{'C_reference': v[1], 'source_dev_macro_nll': v[0]} for v in fits]}
            summaries[f'{name}__s{seed}'] = {'train_questions': len(train), 'family_counts': dict(Counter(rr[i]['family'] for i in train)),
                                            'train_sha256': text_hash(json.dumps(sorted(train.tolist()))), 'models': trials}
            print(json.dumps({'baselines': name, 'seed': seed, 'train_questions': len(train)}), flush=True)
    np.savez(R / 'baseline_predictions.npz', **predictions)
    result = {'locked_unix': time.time(), 'query_labels_read': False,
              'predictions_sha256': sha(R / 'baseline_predictions.npz'), 'cases': summaries,
              'summary': {'prediction_vectors': len(predictions), 'fit_conditions': len(summaries),
                          'seconds': time.monotonic() - started}}
    write(R / 'baseline_lock.json', result)
    commit()
    return result


def fit_neural(seed, commit):
    import torch
    from models import DifficultyReader, fit_reader
    check()
    R = root()
    D = R / ('neural_s' + str(seed))
    D.mkdir(exist_ok=True)
    if (D / 'lock.json').exists():
        return read(D / 'lock.json')
    torch.set_num_threads(4)
    rr, y = fit_data()
    dev = np.array([r['index'] for r in rr if r['role'] == 'dev'])
    query = np.array([r['index'] for r in rr if r['role'] == 'query'])
    groups = np.array([rr[i]['group'] for i in dev])
    unique = {key: i for i, key in enumerate(sorted({r['payload']['task']['id'] for r in rr}))}
    task_ids = np.array([unique[r['payload']['task']['id']] for r in rr])
    known_history = {str(r['index']): {'record_id': str(r['index']), 'task_id': r['payload']['task']['id'],
                     'text': r['payload']['task']['text'], 'outcome': int(y[r['index']]), 'solver_revision': REVISION,
                     'generation_policy': r['payload']['generation_policy']}
                     for r in rr if r['role'] in ['train', 'support']}
    query_ids = {r['payload']['task']['id'] for r in rr if r['role'] == 'query'}
    predictions = {}
    fits = {}
    for name, train in conditions(seed):
        _, _, _, task, solver, policy = case_features(seed, name, train, rr)
        history_records = [known_history[str(i)] for i in train]
        # A full source-authoritative query payload plus its exact permitted history.
        payload = copy.deepcopy(rr[int(query[0])]['payload'])
        payload['history'] = history_records
        validate_payload(payload, rr[int(query[0])]['payload']['task'], known_history, query_ids)
        assert not set(task_ids[train]) & set(task_ids[query]) and not set(train) & set(dev)
        x = torch.as_tensor(task, device='cuda')
        s = torch.as_tensor(solver, device='cuda')
        p = torch.as_tensor(policy, device='cuda')
        yy = torch.as_tensor(y, device='cuda')
        weights = torch.as_tensor(weights_for(rr, train), device='cuda')
        prior = float((weights.cpu().numpy() @ y[train] + .5) / (len(train) + 1))
        for method in ['task_mlp', 'task_history', 'task_history_solver']:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            fusion = method == 'task_history_solver'
            model = DifficultyReader(x.shape[1], p.shape[1], config()['neural'],
                                     memory=method != 'task_mlp', solver_dimension=s.shape[1] if fusion else 0,
                                     prior=prior).cuda()
            key = f'{name}__s{seed}__{method}'
            result = fit_reader(model, x, p, s if fusion else None, yy, train, dev, groups,
                                task_ids, weights, config()['neural'], seed)
            torch.save(model.state_dict(), D / (key + '.pt'))
            with torch.inference_mode():
                history = (x[train], p[train], s[train] if fusion else None, yy[train], weights)
                def predict_with(h):
                    chunks = []
                    for off in range(0, len(query), 128):
                        ii = query[off:off + 128]
                        chunks.append(model(x[ii], p[ii], s[ii] if fusion else None,
                                            history=h if model.memory else None).sigmoid().cpu().numpy())
                    return np.concatenate(chunks)
                predictions[key] = predict_with(history)
                if model.memory:
                    rng = np.random.default_rng(seed)
                    permuted = y[train].copy()
                    family = np.array([rr[i]['family'] for i in train])
                    for f in sorted(set(family)):
                        at = np.flatnonzero(family == f)
                        permuted[at] = rng.permutation(permuted[at])
                    for f in sorted(set(family)):
                        assert permuted[family == f].sum() == y[train][family == f].sum()
                    permuted_history = history[:3] + (torch.as_tensor(permuted, device='cuda'), weights)
                    predictions[key + '_history_permuted'] = predict_with(permuted_history)
            fits[key] = result
            print(json.dumps({'reader': key, 'epoch': result['selected_epoch'],
                              'source_dev_nll': result['source_dev_macro_nll']}), flush=True)
    np.savez(D / 'predictions.npz', **predictions)
    result = {'locked_unix': time.time(), 'query_labels_read': False, 'predictions_sha256': sha(D / 'predictions.npz'),
              'fits': fits, 'summary': {'fits': len(fits), 'prediction_vectors': len(predictions),
                                       'seconds': sum(v['seconds'] for v in fits.values())}}
    write(D / 'lock.json', result)
    commit()
    return result


def evaluate(commit):
    import scoring
    return scoring.evaluate(commit)


def verify_execution(commit):
    import scoring
    return scoring.verify(commit)
