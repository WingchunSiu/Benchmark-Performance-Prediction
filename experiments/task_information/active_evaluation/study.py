"""Finite-benchmark active-evaluation replay. Raw predictions and outcomes stay on Modal."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

CODE = Path(__file__).resolve().parent
P = json.loads((CODE / 'protocol.json').read_text())
R = Path(P['run'])
S = Path(P['source']['run'])
METHODS = [m['id'] for m in P['estimators']]
CONTRASTS = [('adaptive_corrected', 'stratified_corrected'),
             ('random_corrected', 'random_raw'),
             ('stratified_corrected', 'stratified_raw')]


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
    return {name: sha(CODE / name) for name in ['study.py', 'runner.py', 'protocol.json']}


def source_hashes():
    return {name: sha(S / name) for name in ['records.jsonl', 'baseline_predictions.npz',
                                             'query_outcomes.npz', 'evaluation.json', 'baseline_lock.json']}


def allocate(total, weights, minima, capacities):
    weights = np.asarray(weights, dtype=np.float64)
    counts = np.asarray(minima, dtype=np.int64).copy()
    capacities = np.asarray(capacities, dtype=np.int64)
    assert len(weights) == len(counts) == len(capacities)
    assert np.isfinite(weights).all() and (weights >= 0).all()
    assert (counts >= 0).all() and (counts <= capacities).all()
    assert counts.sum() <= total <= capacities.sum()
    remaining = int(total - counts.sum())
    while remaining:
        active = np.flatnonzero(counts < capacities)
        assert len(active)
        w = weights[active].astype(np.float64)
        if w.sum() == 0:
            w = np.ones(len(active), dtype=np.float64)
        ideal = remaining * w / w.sum()
        floors = np.floor(ideal).astype(np.int64)
        additions = np.minimum(floors, capacities[active] - counts[active])
        additions = np.minimum(additions, remaining)
        if additions.sum():
            counts[active] += additions
            remaining -= int(additions.sum())
            continue
        fractions = ideal - floors
        chosen = active[int(np.argmax(fractions))]
        counts[chosen] += 1
        remaining -= 1
    assert counts.sum() == total and (counts <= capacities).all()
    return counts


def prediction_strata(prediction, count=4):
    ordered = np.argsort(prediction, kind='stable')
    return [part.astype(np.int64) for part in np.array_split(ordered, count)]


def draw_groups(groups, counts, rng, excluded=None):
    draws = []
    excluded = [None] * len(groups) if excluded is None else excluded
    for group, count, old in zip(groups, counts, excluded):
        eligible = group if old is None else np.setdiff1d(group, old, assume_unique=False)
        assert len(eligible) >= count
        draws.append(rng.choice(eligible, int(count), replace=False) if count else np.array([], dtype=np.int64))
    return draws


def weighted_group_mean(values, groups, draws):
    return float(sum(len(group) * values[draw].mean() for group, draw in zip(groups, draws)
                     if len(draw)) / len(values))


def shrink_variances(residual, groups, draws, pseudo_count):
    sampled = np.concatenate([residual[draw] for draw in draws])
    global_variance = float(sampled.var(ddof=1))
    variances = []
    for draw in draws:
        local = residual[draw]
        variances.append((len(draw) * float(local.var(ddof=1)) + pseudo_count * global_variance)
                         / (len(draw) + pseudo_count))
    return np.asarray(variances)


def simulate(y, prediction, budget, repetitions, seed, config=None):
    config = P if config is None else config
    y = np.asarray(y, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    assert len(y) == len(prediction) and budget <= len(y)
    groups = prediction_strata(prediction, config['adaptive_details']['strata'])
    sizes = np.array([len(group) for group in groups], dtype=np.int64)
    residual = y - prediction
    prediction_mean = float(prediction.mean())
    estimates = {method: np.empty(repetitions, dtype=np.float64) for method in METHODS}
    pilot_min = 2
    second_min = 1
    for repetition in range(repetitions):
        rng = np.random.default_rng(seed + repetition)
        indices = rng.choice(len(y), budget, replace=False)
        estimates['random_raw'][repetition] = y[indices].mean()
        estimates['random_corrected'][repetition] = prediction_mean + residual[indices].mean()

        counts = allocate(budget, sizes, np.ones(len(groups), dtype=np.int64), sizes)
        draws = draw_groups(groups, counts, rng)
        estimates['stratified_raw'][repetition] = weighted_group_mean(y, groups, draws)
        estimates['stratified_corrected'][repetition] = prediction_mean + weighted_group_mean(residual, groups, draws)

        first_budget = budget // 2
        second_budget = budget - first_budget
        first_counts = allocate(first_budget, sizes, np.full(len(groups), pilot_min), sizes)
        first = draw_groups(groups, first_counts, rng)
        first_residual = weighted_group_mean(residual, groups, first)
        variances = shrink_variances(residual, groups, first,
                                     config['adaptive_details']['variance_shrinkage_pseudo_observations'])
        neyman_weights = sizes * np.sqrt(variances)
        if neyman_weights.sum() == 0:
            neyman_weights = sizes.copy()
        second_counts = allocate(second_budget, neyman_weights,
                                 np.full(len(groups), second_min), sizes - first_counts)
        second = draw_groups(groups, second_counts, rng, first)
        second_residual = weighted_group_mean(residual, groups, second)
        estimates['adaptive_corrected'][repetition] = prediction_mean + .5 * (first_residual + second_residual)
    return estimates


def difference_summary(differences):
    differences = np.asarray(differences)
    standard_error = float(differences.std(ddof=1) / np.sqrt(len(differences)))
    return {
        'delta_mse_pp2': float(10000 * differences.mean()),
        'monte_carlo_ci95_delta_mse_pp2': [float(10000 * (differences.mean() - 1.96 * standard_error)),
                                           float(10000 * (differences.mean() + 1.96 * standard_error))],
    }


def contrast(errors_a, errors_b):
    return {'rmse_ratio': float(np.sqrt(np.mean(errors_a**2) / np.mean(errors_b**2))),
            **difference_summary(errors_a**2 - errors_b**2)}


def summarize(errors, truth, outcome_variance, population_size):
    mse = float(np.mean(errors**2))
    equivalent = None if outcome_variance == 0 else float(1 / (mse / outcome_variance + 1 / population_size))
    return {
        'bias_pp': float(100 * errors.mean()),
        'rmse_pp': float(100 * np.sqrt(mse)),
        'mae_pp': float(100 * np.mean(np.abs(errors))),
        'p90_absolute_error_pp': float(100 * np.quantile(np.abs(errors), .9)),
        'equivalent_random_sample_n': equivalent,
    }


def register(commit):
    if (R / 'register.json').exists():
        return check()
    catalog = rows(S / 'records.jsonl')
    query = [row for row in catalog if row['role'] == 'query']
    counts = dict(Counter(row['suite'] for row in query))
    expected = dict(P['suites']['primary']) | dict(P['suites']['secondary'])
    assert counts == expected, (counts, expected)
    evaluation = read(S / 'evaluation.json')
    lock = read(S / 'baseline_lock.json')
    assert lock['query_labels_read'] is False
    assert sha(S / 'query_outcomes.npz') == evaluation['query_outcomes_sha256']
    assert sha(S / 'baseline_predictions.npz') == lock['predictions_sha256']
    with np.load(S / 'baseline_predictions.npz') as predictions:
        for predictor in P['predictors']:
            for seed in predictor['seeds']:
                key = f"{predictor['condition']}__s{seed}__{predictor['method']}"
                assert key in predictions and len(predictions[key]) == len(query)
                assert np.isfinite(predictions[key]).all()
                assert ((predictions[key] >= 0) & (predictions[key] <= 1)).all()
    result = {
        'registered_unix': time.time(),
        'protocol_sha256': sha(CODE / 'protocol.json'),
        'code_sha256': code_hashes(),
        'source_sha256': source_hashes(),
        'query_counts': counts,
        'query_outcomes_read_in_this_run': False,
        'historical_outcomes_reused': True,
        'new_solver_rollouts': 0,
        'predictor_fitting': False,
        'summary': {'query_questions': len(query), 'official_suites': len(P['suites']['primary']),
                    'predictor_settings': len(P['predictors'])},
    }
    write(R / 'register.json', result)
    commit()
    return result


def check():
    manifest = read(R / 'register.json')
    assert manifest['protocol_sha256'] == sha(CODE / 'protocol.json'), 'Registered protocol changed'
    assert manifest['code_sha256'] == code_hashes(), 'Registered code changed'
    assert manifest['source_sha256'] == source_hashes(), 'Source artifacts changed'
    return manifest


def load_data():
    query = [row for row in rows(S / 'records.jsonl') if row['role'] == 'query']
    with np.load(S / 'query_outcomes.npz') as outcomes:
        y = outcomes['y'].astype(np.float64)
    with np.load(S / 'baseline_predictions.npz') as source:
        predictions = {key: source[key].astype(np.float64) for key in source.files}
    assert len(y) == len(query)
    return query, y, predictions


def evaluate(commit):
    check()
    if (R / 'results.json').exists():
        return read(R / 'results.json')
    started = time.monotonic()
    query, y, predictions = load_data()
    suites = np.array([row['suite'] for row in query])
    cells = []
    macro = []
    for predictor in P['predictors']:
        for fit_seed in predictor['seeds']:
            key = f"{predictor['condition']}__s{fit_seed}__{predictor['method']}"
            for budget in P['budgets']:
                official_errors = {method: [] for method in METHODS}
                official_contrasts = {f'{a}_minus_{b}': [] for a, b in CONTRASTS}
                macro_methods = {method: [] for method in METHODS}
                for suite in P['suites']['primary'] | P['suites']['secondary']:
                    mask = suites == suite
                    local_y = y[mask]
                    local_p = predictions[key][mask]
                    cell_seed = int.from_bytes(hashlib.sha256(
                        f"{P['seed']}:{predictor['id']}:{fit_seed}:{suite}:{budget}".encode()).digest()[:4], 'big')
                    estimates = simulate(local_y, local_p, budget, P['repetitions'], cell_seed)
                    truth = float(local_y.mean())
                    errors = {method: values - truth for method, values in estimates.items()}
                    methods = {method: summarize(errors[method], truth, float(local_y.var(ddof=1)), len(local_y))
                               for method in METHODS}
                    contrasts = {f'{a}_minus_{b}': contrast(errors[a], errors[b]) for a, b in CONTRASTS}
                    cells.append({'predictor': predictor['id'], 'fit_seed': fit_seed, 'suite': suite,
                                  'n': len(local_y), 'budget': budget, 'sampling_fraction': budget / len(local_y),
                                  'true_score': truth, 'prediction_mean': float(local_p.mean()),
                                  'methods': methods, 'contrasts': contrasts})
                    if suite in P['suites']['primary']:
                        for method in METHODS:
                            official_errors[method].append(errors[method])
                            macro_methods[method].append(methods[method]['rmse_pp'])
                        for name, (a, b) in zip(official_contrasts, CONTRASTS):
                            official_contrasts[name].append(errors[a]**2 - errors[b]**2)
                macro.append({'predictor': predictor['id'], 'fit_seed': fit_seed, 'budget': budget,
                              'methods': {method: {'rmse_pp': float(np.mean(values))}
                                          for method, values in macro_methods.items()},
                              'contrasts': {name: difference_summary(np.mean(np.asarray(parts), axis=0))
                                            for name, parts in official_contrasts.items()}})
    predictor_summary = []
    for predictor in P['predictors']:
        for budget in P['budgets']:
            entries = [entry for entry in macro if entry['predictor'] == predictor['id'] and entry['budget'] == budget]
            predictor_summary.append({'predictor': predictor['id'], 'budget': budget,
                                      'fit_seeds': len(entries),
                                      'methods': {method: {'rmse_pp': float(np.mean(
                                          [entry['methods'][method]['rmse_pp'] for entry in entries]))}
                                          for method in METHODS}})
    gate_by_predictor = []
    for predictor in P['predictors']:
        primary = [entry for entry in predictor_summary
                   if entry['predictor'] == predictor['id'] and entry['budget'] in P['primary_budgets']]
        improvements = [1 - entry['methods']['adaptive_corrected']['rmse_pp']
                        / entry['methods']['stratified_corrected']['rmse_pp'] for entry in primary]
        no_worse_than_random = [entry['methods']['adaptive_corrected']['rmse_pp']
                                <= entry['methods']['random_raw']['rmse_pp'] for entry in primary]
        gate_by_predictor.append({'predictor': predictor['id'],
                                  'adaptive_rmse_reduction_over_stratified': improvements,
                                  'adaptive_no_worse_than_random': no_worse_than_random,
                                  'passed': all(value >= .05 for value in improvements) and all(no_worse_than_random)})
    result = {
        'completed_unix': time.time(),
        'protocol_sha256': sha(CODE / 'protocol.json'),
        'source_sha256': source_hashes(),
        'scope': 'Previously inspected finite-suites replay; no new target-model outcomes, fitting, GPU work, confidence-interval validation or net-cost claim',
        'repetitions': P['repetitions'],
        'cells': cells,
        'macro': macro,
        'predictor_summary': predictor_summary,
        'gate_by_predictor': gate_by_predictor,
        'continue_gate_passed': sum(entry['passed'] for entry in gate_by_predictor) >= 2,
        'summary': {'cells': len(cells), 'macro_cells': len(macro),
                    'seconds': time.monotonic() - started, 'new_solver_rollouts': 0},
    }
    write(R / 'results.json', result)
    commit()
    return result


def verify(commit):
    manifest = check()
    result = read(R / 'results.json')
    query, y, predictions = load_data()
    suites = np.array([row['suite'] for row in query])
    expected_cells = sum(len(p['seeds']) for p in P['predictors']) * len(P['suites']['primary'] | P['suites']['secondary']) * len(P['budgets'])
    checks = {
        'registered_protocol_unchanged': result['protocol_sha256'] == manifest['protocol_sha256'],
        'sources_unchanged': result['source_sha256'] == source_hashes(),
        'all_cells_present': len(result['cells']) == expected_cells,
        'all_queries_binary_or_fractional': bool(np.isfinite(y).all() and ((y >= 0) & (y <= 1)).all()),
        'no_new_rollouts': result['summary']['new_solver_rollouts'] == 0,
        'no_predictor_fitting': manifest['predictor_fitting'] is False,
        'all_estimators_reported': all(set(cell['methods']) == set(METHODS) for cell in result['cells']),
        'all_primary_budgets_present': set(P['primary_budgets']).issubset(P['budgets']),
    }
    cell = next(cell for cell in result['cells'] if cell['predictor'] == 'solver_mmlu'
                and cell['suite'] == 'ifbench_queries' and cell['budget'] == 16)
    mask = suites == cell['suite']
    replay = simulate(y[mask], predictions['mmlu_only__s467__solver_linear'][mask], 16,
                      P['repetitions'], int.from_bytes(hashlib.sha256(
                          f"{P['seed']}:solver_mmlu:467:ifbench_queries:16".encode()).digest()[:4], 'big'))
    replay_errors = replay['adaptive_corrected'] - y[mask].mean()
    checks['deterministic_replay_reproduced'] = abs(
        summarize(replay_errors, float(y[mask].mean()), float(y[mask].var(ddof=1)), int(mask.sum()))['rmse_pp']
        - cell['methods']['adaptive_corrected']['rmse_pp']) < 1e-12
    checks['gate_evaluated_for_every_predictor'] = len(result['gate_by_predictor']) == len(P['predictors'])
    assert all(checks.values()), checks
    answer = {'all_passed': True, 'checks': checks,
              'summary': {'checks_passed': len(checks), 'cells': len(result['cells']),
                          'new_solver_rollouts': 0}}
    write(R / 'verification.json', answer)
    commit()
    return answer
