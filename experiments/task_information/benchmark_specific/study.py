"""Registered data, scoring and verification for benchmark-specific predictors."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from metrics import nll, suite_metric

CODE = Path(__file__).resolve().parent
P = json.loads((CODE / 'protocol.json').read_text())
R = Path(P['run'])
S = Path(P['source']['run'])
SEEDS = P['neural_training']['seeds']
METHODS = [method['id'] for method in P['methods']]
OFFICIAL = P['evaluation']['primary_suites']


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


def code_hashes():
    return {name: sha(CODE / name) for name in ['study.py', 'fit.py', 'models.py', 'metrics.py', 'runner.py', 'protocol.json']}


def source_hashes():
    return {name: sha(S / name) for name in ['records.jsonl', 'solver.npy', 'fit_labels.npy',
                                             'support_orders.json', 'query_outcomes.npz', 'manifest.json']}


def catalog():
    return rows(S / 'records.jsonl')


def scope_for_suite(suite):
    if suite.startswith('mmlu_'):
        return 'mmlu'
    if suite == 'ifeval_queries':
        return 'ifeval'
    if suite == 'ifbench_queries':
        return 'ifbench'
    return None


def make_scopes(records, orders, seed):
    mmlu_train = np.array([row['index'] for row in records if row['role'] == 'train'], dtype=np.int64)
    mmlu_dev = np.array([row['index'] for row in records if row['role'] == 'dev'], dtype=np.int64)
    result = {}
    for family in ['ifeval', 'ifbench']:
        pool = np.asarray(orders[family][str(seed)], dtype=np.int64)
        assert len(pool) == 128 and len(set(pool)) == 128
        result[family] = (pool[:96], pool[96:])
    result['mmlu'] = (mmlu_train, mmlu_dev)
    result['global'] = (np.concatenate([mmlu_train, result['ifeval'][0], result['ifbench'][0]]),
                        np.concatenate([mmlu_dev, result['ifeval'][1], result['ifbench'][1]]))
    return result


def choose_config(trials):
    return min(trials, key=lambda item: (item[0], item[1].get('weight_decay', 0), item[1].get('alpha', 0)))[1]


def fit_weights(records, train, scope):
    weights = np.zeros(len(records), dtype=np.float32)
    if scope != 'global':
        weights[train] = 1
        return weights
    families = [records[index]['family'] for index in train]
    counts = Counter(families)
    weights[train] = [len(train) / (len(counts) * counts[family]) for family in families]
    return weights


def dev_groups(records, dev, scope):
    if scope == 'global':
        return np.array([records[index]['family'] for index in dev])
    return np.array([records[index]['group'] for index in dev])


def register(commit):
    if (R / 'register.json').exists():
        return check()
    records = catalog()
    orders = read(S / 'support_orders.json')
    source_manifest = read(S / 'manifest.json')
    assert source_manifest['query_labels_read'] is False
    assert source_manifest['new_solver_rollouts'] is False
    assert source_manifest['summary']['global_train_dev_query_disjoint'] is True
    assert source_manifest['summary']['full_prompt_matches_preflight'] is True
    counts = dict(Counter(row['suite'] for row in records if row['role'] == 'query'))
    expected = {'mmlu_covered': 600, 'mmlu_subject_shift': 512, 'mmlu_eight_subjects': 660,
                'ifeval_queries': 413, 'ifbench_queries': 172, 'legacy_four_groups': 800}
    assert counts == expected
    for seed in SEEDS:
        scopes = make_scopes(records, orders, seed)
        assert len(scopes['global'][0]) == 2207 and len(scopes['global'][1]) == 232
        assert len(scopes['mmlu'][0]) == 2015 and len(scopes['mmlu'][1]) == 168
    features = np.load(S / 'solver.npy', mmap_mode='r')
    assert features.shape == (len(records), 2048)
    del features
    labels = np.load(S / 'fit_labels.npy')
    assert len(labels) == len(records)
    assert np.isnan(labels[[row['role'] == 'query' for row in records]]).all()
    assert np.isin(labels[[row['role'] != 'query' for row in records]], [0, 1]).all()
    result = {'registered_unix': time.time(), 'protocol_sha256': sha(CODE / 'protocol.json'),
              'code_sha256': code_hashes(), 'source_sha256': source_hashes(),
              'query_counts': counts, 'query_outcomes_read_in_this_run': False,
              'new_solver_rollouts': 0, 'target_answer_generation': 0,
              'summary': {'records': len(records), 'global_train': 2207, 'global_dev': 232,
                          'mmlu_train': 2015, 'if_train_per_benchmark': 96,
                          'methods': METHODS, 'fit_scopes': len(P['fit_scopes'])}}
    write(R / 'register.json', result)
    commit()
    return result


def check():
    manifest = read(R / 'register.json')
    assert manifest['protocol_sha256'] == sha(CODE / 'protocol.json'), 'Registered protocol changed'
    assert manifest['code_sha256'] == code_hashes(), 'Registered code changed'
    assert manifest['source_sha256'] == source_hashes(), 'Source artifacts changed'
    return manifest


def prediction_lock():
    lock = read(R / 'fit.json')
    assert lock['query_labels_read'] is False
    assert sha(R / 'predictions.npz') == lock['predictions_sha256']
    return lock


def load_predictions():
    lock = prediction_lock()
    with np.load(R / 'predictions.npz') as source:
        predictions = {key: source[key].astype(np.float64) for key in source.files}
    expected = {f'{scope["id"]}__s{seed}__{method}' for scope in P['fit_scopes']
                for seed in SEEDS for method in METHODS}
    assert set(predictions) == expected
    return lock, predictions


def mean_metrics(repetitions):
    keys = ['nll', 'brier', 'auroc', 'actual', 'predicted', 'bias_pp', 'score_mae_pp']
    return {key: float(np.mean([rep[key] for rep in repetitions if rep[key] is not None])) for key in keys}


def bootstrap_delta(y, first, second, groups, draws, rng):
    parts = []
    for group in sorted(set(groups)):
        indices = np.flatnonzero(groups == group)
        sampled = rng.choice(indices, size=(draws, len(indices)), replace=True)
        parts.append((nll(y[sampled], first[sampled]) - nll(y[sampled], second[sampled])).mean(axis=1))
    values = np.mean(parts, axis=0)
    point = float(np.mean([(nll(y[groups == group], first[groups == group])
                            - nll(y[groups == group], second[groups == group])).mean()
                           for group in sorted(set(groups))]))
    return {'delta_nll': point, 'ci95': np.quantile(values, [.025, .975]).tolist()}


def evaluate(commit):
    check()
    if (R / 'results.json').exists():
        return read(R / 'results.json')
    lock, predictions = load_predictions()
    records = catalog()
    query_indices = np.array([row['index'] for row in records if row['role'] == 'query'], dtype=np.int64)
    query = [records[index] for index in query_indices]
    with np.load(S / 'query_outcomes.npz') as outcomes:
        y = outcomes['y'].astype(np.float64)
    assert len(y) == len(query)
    suites = np.array([row['suite'] for row in query])
    groups = np.array([row['group'] for row in query])
    entries = {}
    means = {}
    for method in METHODS:
        entries[method] = {}
        means[method] = {}
        for suite in OFFICIAL:
            entries[method][suite] = {}
            means[method][suite] = {}
            mask = suites == suite
            scope = scope_for_suite(suite)
            reps = []
            for seed in SEEDS:
                p = predictions[f'{scope}__s{seed}__{method}']
                assert np.isfinite(p[mask]).all(), (scope, method, suite)
                reps.append({'seed': seed, **suite_metric(y[mask], p[mask], groups[mask])})
            entries[method][suite]['specific'] = reps
            means[method][suite]['specific'] = mean_metrics(reps)
    refinement_intervals = {}
    rng = np.random.default_rng(467112201)
    for suite in OFFICIAL:
        mask = suites == suite
        scope = scope_for_suite(suite)
        refinement_intervals[suite] = {}
        for mode in ['specific']:
            refinement_intervals[suite][mode] = []
            for seed in SEEDS:
                rdrop = predictions[f'{scope}__s{seed}__rdrop_mlp'][mask]
                mlp = predictions[f'{scope}__s{seed}__mlp'][mask]
                refinement_intervals[suite][mode].append({
                    'seed': seed, **bootstrap_delta(y[mask], rdrop, mlp, groups[mask], 2000, rng)})
    candidates = []
    for method in METHODS:
        per_seed = []
        for seed_index in range(len(SEEDS)):
            values = [entries[method][suite]['specific'][seed_index] for suite in OFFICIAL]
            per_seed.append({'nll': float(np.mean([value['nll'] for value in values])),
                             'score_mae_pp': float(np.mean([value['score_mae_pp'] for value in values]))})
        candidates.append({'method': method, 'mode': 'specific',
                           'macro_official_nll': float(np.mean([value['nll'] for value in per_seed])),
                           'macro_official_score_mae_pp': float(np.mean([value['score_mae_pp'] for value in per_seed]))})
    nonlinear = sorted([entry for entry in candidates if entry['method'] != 'logistic'],
                       key=lambda entry: (entry['macro_official_nll'], entry['macro_official_score_mae_pp']))
    result = {'completed_unix': time.time(), 'query_label_read_after_prediction_lock': lock['completed_unix'],
              'protocol_sha256': sha(CODE / 'protocol.json'), 'source_sha256': source_hashes(),
              'scope': 'Previously inspected regression/development evidence; no new rollouts or fresh confirmation',
              'metrics': entries, 'means': means,
              'rdrop_minus_mlp_intervals': refinement_intervals, 'candidate_macro': candidates,
              'selected_nonlinear_for_development': nonlinear[0],
              'summary': {'methods': METHODS, 'query_questions': len(query), 'official_suites': len(OFFICIAL),
                          'new_solver_rollouts': 0}}
    write(R / 'results.json', result)
    commit()
    return result


def verify(commit):
    check()
    lock, predictions = load_predictions()
    result = read(R / 'results.json')
    records = catalog()
    query = [row for row in records if row['role'] == 'query']
    with np.load(S / 'query_outcomes.npz') as outcomes:
        y = outcomes['y'].astype(np.float64)
    checks = {'registered_protocol_unchanged': result['protocol_sha256'] == sha(CODE / 'protocol.json'),
              'sources_unchanged': result['source_sha256'] == source_hashes(),
              'all_predictions_locked_before_scoring': lock['query_labels_read'] is False,
              'all_36_prediction_vectors': len(predictions) == 36,
              'no_new_rollouts': result['summary']['new_solver_rollouts'] == 0,
              'all_methods_and_suites': set(result['metrics']) == set(METHODS) and len(result['metrics']) == 4,
              'nonlinear_candidate_selected': result['selected_nonlinear_for_development']['method'] != 'logistic'}
    for key, prediction in predictions.items():
        scope = key.split('__')[0]
        allowed_suites = next(item['queries'] for item in P['fit_scopes'] if item['id'] == scope)
        allowed = np.array([row['suite'] in allowed_suites for row in query])
        checks[f'valid_{key}'] = bool((np.isfinite(prediction) == allowed).all()
                                      and ((prediction[allowed] >= 0) & (prediction[allowed] <= 1)).all())
    mask = np.array([row['suite'] == 'mmlu_covered' for row in query])
    groups = np.array([row['group'] for row in query])
    replay = suite_metric(y[mask], predictions['mmlu__s467__rdrop_mlp'][mask], groups[mask])
    old = next(rep for rep in result['metrics']['rdrop_mlp']['mmlu_covered']['specific'] if rep['seed'] == 467)
    checks['metric_replay'] = abs(replay['nll'] - old['nll']) < 1e-12 and abs(replay['brier'] - old['brier']) < 1e-12
    assert all(checks.values()), checks
    answer = {'all_passed': True, 'checks': checks,
              'summary': {'checks_passed': len(checks), 'prediction_vectors': len(predictions),
                          'new_solver_rollouts': 0}}
    write(R / 'verification.json', answer)
    commit()
    return answer
