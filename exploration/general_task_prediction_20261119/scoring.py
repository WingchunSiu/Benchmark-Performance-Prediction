"""Read query outcomes only after all registered prediction files are locked."""
from collections import Counter
import json
import time

import numpy as np
from sklearn.metrics import roc_auc_score

import study as S
from contracts import validate_claim_report


def outcome_data(rr):
    query = [r for r in rr if r['role'] == 'query']
    original = S.rows(S.INFO / 'records.jsonl')
    m = S.mmlu_labels([(r['source_index'], original[r['source_index']]) for r in query if r['source'] == 'mmlu'])
    instruction = S.instruction_labels([r['source_index'] for r in query if r['source'] == 'instruction'])
    legacy = {v['index']: v for v in S.read(S.LEGACY / 'grades_qwen17_test.json')}
    y, samples = [], []
    for r in query:
        if r['source'] == 'mmlu':
            y.append(m[r['source_index']]); samples.append(1)
        elif r['source'] == 'instruction':
            y.append(instruction[r['source_index']]); samples.append(1)
        else:
            value = legacy[r['source_index']]
            y.append(value['successes'] / value['n']); samples.append(value['n'])
    return np.asarray(y), np.asarray(samples)


def metric(y, p, samples):
    # Expected Brier against each recorded binary outcome, including repeated-answer fractions.
    brier = y * (1 - p) ** 2 + (1 - y) * p ** 2
    weights = np.r_[y, 1 - y]
    auc = float(roc_auc_score(np.r_[np.ones(len(y)), np.zeros(len(y))], np.r_[p, p], sample_weight=weights)) if 0 < y.sum() < len(y) else None
    bins = []
    for lo, hi in zip(np.arange(0, 1, .1), np.arange(.1, 1.1, .1)):
        use = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if use.any():
            bins.append({'lo': float(lo), 'hi': float(hi), 'n': int(use.sum()),
                         'actual': float(y[use].mean()), 'predicted': float(p[use].mean())})
    return {'n': len(y), 'status': 'complete', 'actual': float(y.mean()), 'predicted': float(p.mean()),
            'bias_pp': float(100 * np.mean(p - y)), 'score_error_pp': float(100 * abs(np.mean(p - y))),
            'nll': float(S.nll(y, p).mean()), 'brier': float(brier.mean()), 'auroc': auc,
            'answer_samples': int(samples.sum()), 'failed_answers': int(round(np.sum(samples * (1 - y)))),
            'calibration': bins}


def suite_metric(y, p, samples, groups):
    top = metric(y, p, samples)
    per = {g: metric(y[groups == g], p[groups == g], samples[groups == g]) for g in sorted(set(groups))}
    top['pooled_nll'] = top['nll']
    top['pooled_auroc'] = top['auroc']
    top['nll'] = float(np.mean([v['nll'] for v in per.values()]))
    top['brier'] = float(np.mean([v['brier'] for v in per.values()]))
    values = [v['auroc'] for v in per.values() if v['auroc'] is not None]
    top['auroc'] = float(np.mean(values)) if values else None
    top['score_mae_pp'] = float(np.mean([v['score_error_pp'] for v in per.values()]))
    top['groups'] = per
    return top


def locked_predictions():
    R = S.root()
    locks = {'baseline': S.read(R / 'baseline_lock.json'), 'text': S.read(R / 'text_lock.json')}
    files = {'baseline': R / 'baseline_predictions.npz'}
    for seed in S.config()['seeds']:
        key = 'neural_' + str(seed)
        locks[key] = S.read(R / ('neural_s' + str(seed)) / 'lock.json')
        files[key] = R / ('neural_s' + str(seed)) / 'predictions.npz'
    assert all(v['query_labels_read'] is False for v in locks.values())
    for key, path in files.items():
        assert S.sha(path) == locks[key]['predictions_sha256']
    predictions = {}
    for path in files.values():
        for key, value in dict(np.load(path)).items():
            assert key not in predictions
            assert np.isfinite(value).all() and np.all((value >= 0) & (value <= 1))
            predictions[key] = value
    return locks, predictions


def evaluate(commit):
    S.check()
    R = S.root()
    if (R / 'evaluation.json').exists():
        return S.read(R / 'evaluation.json')
    locks, pred = locked_predictions()
    query_label_read_started = time.time()
    assert max(v['locked_unix'] for v in locks.values()) < query_label_read_started
    rr = S.catalog()
    qq = [r for r in rr if r['role'] == 'query']
    y, samples = outcome_data(rr)
    np.savez(R / 'query_outcomes.npz', y=y, samples=samples)
    suites = np.array([r['suite'] for r in qq])
    groups = np.array([r['group'] for r in qq])
    entries = {}
    summaries = {}
    methods = S.config()['methods'] + ['task_history_history_permuted', 'task_history_solver_history_permuted']
    case_names = S.config()['conditions']
    for case in case_names:
        canonical_case = 'mixed128' if case.endswith('_n128') else case
        entries[case] = {}
        for method in methods:
            reps = []
            for seed in S.config()['seeds']:
                p = pred[f'{canonical_case}__s{seed}__{method}']
                assert len(p) == len(qq)
                per = {}
                for suite in sorted(set(suites)):
                    mask = suites == suite
                    per[suite] = suite_metric(y[mask], p[mask], samples[mask], groups[mask])
                validate_claim_report(S.plan(), {'claim_scope': 'overall_method_comparison', 'solver': 'qwen17',
                    'inputs_audited': True, 'label_budgets_disclosed': True, 'query_driven_fit_or_tuning': False, 'suites': per})
                reps.append({'seed': seed, 'suites': per})
            entries[case][method] = reps
        summaries[case] = {}
        for suite in sorted(set(suites)):
            summaries[case][suite] = {}
            for method in methods:
                values = [v['suites'][suite] for v in entries[case][method]]
                summaries[case][suite][method] = {k: float(np.mean([v[k] for v in values]))
                    for k in ['nll', 'brier', 'score_mae_pp', 'score_error_pp', 'actual', 'predicted', 'bias_pp']}
                summaries[case][suite][method]['auroc'] = float(np.mean([v['auroc'] for v in values if v['auroc'] is not None]))
                summaries[case][suite][method]['nll_seed_range'] = [min(v['nll'] for v in values), max(v['nll'] for v in values)]
    # Paired question-bootstrap intervals for the two main fixed-data comparisons.
    # Resampling is shared across methods/seeds; each query and its repeated answers stay together.
    intervals = {}
    rng = np.random.default_rng(467)
    for case in ['mmlu_only', 'mixed128']:
        intervals[case] = {}
        for suite in sorted(set(suites)):
            mask = suites == suite
            local_groups = groups[mask]
            draws = {g: rng.choice(np.flatnonzero(local_groups == g),
                      size=(2000, int((local_groups == g).sum())), replace=True) for g in sorted(set(local_groups))}
            intervals[case][suite] = {}
            base = [pred[f'{case}__s{seed}__solver_linear'][mask] for seed in S.config()['seeds']]
            for method in methods:
                pp = [pred[f'{case}__s{seed}__{method}'][mask] for seed in S.config()['seeds']]
                delta = np.mean([S.nll(y[mask], a) - S.nll(y[mask], b) for a, b in zip(pp, base)], axis=0)
                bs = np.mean([delta[indices].mean(1) for indices in draws.values()], axis=0)
                intervals[case][suite][method] = {'nll_minus_solver_linear': float(np.mean([delta[local_groups == g].mean() for g in draws])),
                                                 'ci95': np.quantile(bs, [.025, .975]).tolist()}
    result = {'completed_unix': time.time(), 'query_label_read_started_unix': query_label_read_started,
              'prediction_locks': {k: {'locked_unix': v['locked_unix']} for k, v in locks.items()},
              'query_outcomes_sha256': S.sha(R / 'query_outcomes.npz'),
              'scope': 'Previously inspected regression suites. No new solver rollouts or official scores. All registered 1.7B suites retained; historical 8B study remains separate.',
              'aggregation': 'Mean over three support orders/optimizer seeds, not a single ensemble with a larger support budget. Suite NLL/Brier/AUROC average within subject/group; full-suite score bias and subject-score MAE are both shown.',
              'alias_cases': {'leave_ifeval_n128': 'mixed128', 'leave_ifbench_n128': 'mixed128'},
              'summary': {'query_questions': len(qq), 'query_suites': dict(Counter(suites.tolist())),
                          'actual_scores': {s: float(y[suites == s].mean()) for s in sorted(set(suites))},
                          'normal_methods': S.config()['methods'], 'conditions': len(case_names),
                          'fitted_conditions_per_seed': 8, 'raw_prediction_vectors': len(pred)},
              'metrics': entries, 'means': summaries, 'paired_intervals': intervals}
    S.write(R / 'evaluation.json', result)
    commit()
    return result


def verify(commit):
    manifest = S.check()
    R = S.root()
    result = S.read(R / 'evaluation.json')
    locks, pred = locked_predictions()
    rr, fit_y = S.fit_data()
    qq = [r for r in rr if r['role'] == 'query']
    y, samples = outcome_data(rr)
    saved = dict(np.load(R / 'query_outcomes.npz'))
    queries = {r['payload']['task']['id'] for r in qq}
    fit_ids = {r['payload']['task']['id'] for r in rr if r['role'] != 'query'}
    checks = {'source_unchanged': all(S.sha(p) == h for p, h in manifest['source_sha256'].items()),
              'query_labels_unchanged': np.array_equal(y, saved['y']) and np.array_equal(samples, saved['samples']),
              'fit_array_query_labels_missing': bool(np.isnan(fit_y[[r['role'] == 'query' for r in rr]]).all()),
              'all_predictions_before_query_label_read': max(v['locked_unix'] for v in locks.values()) < result['query_label_read_started_unix'],
              'global_fit_query_disjoint': not fit_ids & queries,
              'all_suites_retained': len(result['summary']['query_suites']) == 6 and len(qq) == 3157,
              'all_methods_and_seeds': len(pred) == 240,
              'encoder_not_truncated': S.read(R / 'text_lock.json')['summary']['max_prompt_tokens'] <= S.config()['encoder']['max_tokens'],
              'no_new_rollouts': manifest['new_solver_rollouts'] is False}
    # Independent replay of every suite/group NLL and Brier from original saved predictions/outcomes.
    max_error = 0.0
    suite = np.array([r['suite'] for r in qq]); group = np.array([r['group'] for r in qq])
    for case, methods in result['metrics'].items():
        actual_case = result['alias_cases'].get(case, case)
        for method, repetitions in methods.items():
            for repetition in repetitions:
                p = pred[f'{actual_case}__s{repetition["seed"]}__{method}']
                for name, old in repetition['suites'].items():
                    at = suite == name
                    values = []
                    briers = []
                    for g in sorted(set(group[at])):
                        keep = at & (group == g)
                        q = np.clip(p[keep].astype(np.float64), 1e-6, 1 - 1e-6)
                        yy = y[keep]
                        values.append(float(np.mean(-yy * np.log(q) - (1 - yy) * np.log(1 - q))))
                        briers.append(float(np.mean(yy * (1 - p[keep]) ** 2 + (1 - yy) * p[keep] ** 2)))
                    max_error = max(max_error, abs(np.mean(values) - old['nll']), abs(np.mean(briers) - old['brier']))
    checks['all_metrics_reproduced'] = max_error < 1e-6
    assert all(checks.values()), checks
    answer = {'all_passed': True, 'checks': checks, 'max_metric_replay_error': max_error,
              'summary': {'checks_passed': len(checks), 'max_metric_replay_error': max_error,
                          'query_suites': 6, 'queries': len(qq), 'new_rollouts': False}}
    S.write(R / 'verification.json', answer)
    commit()
    return answer
