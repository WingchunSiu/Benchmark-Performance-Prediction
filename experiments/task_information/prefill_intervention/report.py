"""Recheck locked aggregate artifacts and print all registered suite metrics (no task data)."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIEWS = ('plain', 'anchor', 'post8', 'post64', 'pre64', 'fused_post64', 'fused_pre64')


def load(directory, stem):
    return json.loads((directory / f'{stem}.json').read_text())


def inspect(directory):
    p = load(directory, 'protocol')
    r, f, a = (load(directory, name) for name in ('register', 'fit', 'results'))
    for name, sha in r['code_sha256'].items():
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == sha, name
    assert r['summary']['query_suites'] == p['suites']
    assert r['summary']['canonical_roles_disjoint'] and r['summary']['full_prompt_hashes_match']
    assert r['registered_unix'] < f['locked_unix'] < a['query_scoring_started_unix']
    assert not r['summary']['query_labels_read'] and not f['query_labels_read']
    assert f['predictions_sha256'] == a['prediction_sha256']
    timings = {}
    for reader in p['readers']:
        x = load(directory, f'extraction_{reader}')
        assert x['reader'] == p['readers'][reader] and x['rows'] == r['summary']['records']
        assert x['generated_tokens'] == 0 and x['no_decode'] and not x['query_labels_read']
        assert x['prefix_causality_cosine_smoke'] >= .995
        assert x['processed_tokens'] == 2 * (x['raw_tokens'] + p['filler_length'] * x['rows'])
        timings[reader] = x['forward_and_transfer_seconds']
    methods = ['rate', 'historical_full_task_tfidf', 'historical_solver_linear', 'cached_target']
    methods.extend(f'{r}_{v}' for r in p['readers'] for v in VIEWS)
    expected = {f'{c}__{m}' for c in p['conditions'] for m in methods}
    matrix = a['reporting_matrix']
    assert set(matrix) == expected and f['summary']['prediction_vectors'] == len(matrix)
    for key, view in matrix.items():
        assert set(view) == p['suites'].keys(), key
        assert all(view[s]['n'] == n for s, n in p['suites'].items()), key
    s = a['summary']
    assert set(s['primary_post_vs_control']) == {'mmlu', 'if'}
    assert set(s['scout_post_vs_plain_guardrail']) == set(p['suites']) - {'legacy_four_groups'}
    for panel, effect in s['primary_post_vs_control'].items():
        assert effect == a['paired_nll_contrasts'][panel]['mmlu_only__scout_post_vs_control']
    gate = (all(d['delta_nll'] <= -.010 and d['ci95'][1] < 0 for d in s['primary_post_vs_control'].values())
            and max(s['scout_post_vs_plain_guardrail'].values()) <= .010)
    assert gate == s['continue_filler']
    assert s['suite_condition_method_cells'] == len(expected) * len(p['suites'])
    return p, a, methods, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=HERE)
    parser.add_argument('--metric', choices=['nll', 'auroc', 'brier', 'bias_pp', 'score_mae_pp'], default='nll')
    args = parser.parse_args()
    p, a, methods, timings = inspect(args.directory)
    print(json.dumps(a['summary'], indent=2))
    print('Extraction seconds (registered two-forward comparison):', timings)
    print(f'\nAll {args.metric} values:')
    print('\t'.join(['condition', 'method', *p['suites']]))
    for c in p['conditions']:
        for m in methods:
            row = a['reporting_matrix'][f'{c}__{m}']
            values = [row[s][args.metric] for s in p['suites']]
            print('\t'.join([c, m] + [f'{v:.4f}' if v is not None else 'NA' for v in values]))


if __name__ == '__main__':
    main()
