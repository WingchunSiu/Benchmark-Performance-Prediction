"""Check companion aggregate results, without opening any per-task sample artifact."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from audit import BASE, DATASET, REVISION

HERE = Path(__file__).resolve().parent


def companion(suite, sample_path):
    folder, filename = sample_path.rsplit('/', 1)
    return f'{folder}/results_{filename.removeprefix(f"samples_{suite}_").removesuffix(".jsonl")}.json'


def inspect(item):
    suite, model, sample_path, expected_rows = item
    path = companion(suite, sample_path)
    assert '/samples_' not in path
    with urlopen(f'{BASE}/datasets/{DATASET}/resolve/{REVISION}/{quote(path)}', timeout=25) as stream:
        raw = stream.read()
    report = json.loads(raw)
    scores = report['results'][suite]
    config = report['config']
    n = scores.get('num_total', scores.get('num_examples'))
    repeats = scores.get('num_repeat')
    assert n == expected_rows
    if repeats is not None:
        assert len(scores['run_stats']) == repeats
        assert all(q['num_total'] == n for q in scores['run_stats'])
    return suite, model, {
        'path': path, 'sha256': hashlib.sha256(raw).hexdigest(),
        'task_hash': report['task_hashes'][suite], 'n_tasks': n, 'reported_repeat_count': repeats,
        'aggregate_metric_names': sorted(scores), 'git_hash': report['git_hash'],
        'upper_git_hash': report['upper_git_hash'], 'context_tokens': config['max_length'],
        'max_new_tokens': config['max_tokens'], 'generation_kwargs': config['gen_kwargs'],
    }


def main():
    source = (HERE / 'identity_audit.json').read_bytes()
    identity = json.loads(source)
    assert identity['revision'] == REVISION and identity['dataset'] == DATASET
    files = [(s, m, v['path'], v['rows']) for s, q in identity['coverage'].items()
             for m, v in q['per_model'].items()]
    checks = {s: {} for s in identity['coverage']}
    with ThreadPoolExecutor(max_workers=7) as executor:
        for suite, model, evidence in executor.map(inspect, files):
            checks[suite][model] = evidence
    report = {'dataset': DATASET, 'revision': REVISION, 'identity_audit_sha256': hashlib.sha256(source).hexdigest(),
              'sample_files_opened': 0, 'companion_results_checked': len(files), 'checks': checks}
    (HERE / 'metadata_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    for s, q in checks.items():
        print(s, 'scorer task hashes:', {e['task_hash'] for e in q.values()},
              'reported repeats:', {e['reported_repeat_count'] for e in q.values()},
              'context:', sorted({e['context_tokens'] for e in q.values()}),
              'answer limits:', sorted({e['max_new_tokens'] for e in q.values()}))


if __name__ == '__main__':
    main()
