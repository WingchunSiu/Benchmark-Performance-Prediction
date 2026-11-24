"""Count verified same-task Qwen outcomes on already-eligible fit rows, never score queries."""
import json
from collections import Counter
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/core_panel')
ROOT = Path('/runs')
LATEST = ROOT / 'cs467-general-task-prediction-20261119-v1'
INFO = ROOT / 'cs467-information-channels-20261113-v1'
SCALE = ROOT / 'cs467-sample-scale-20261107-v1'
OUTPUT = ROOT / 'cs467-mmlu-core-paired-audit-20261119-v1'
LOCATIONS = {'official': ROOT / 'cs467-official-coverage-20261107-v1', 'fresh': SCALE / 'fresh'}
MODELS = ('qwen17', 'qwen8')
POLICY = {'temperature': 0, 'max_new_tokens': 2048, 'max_context_tokens': 4096,
          'top_p': 1, 'thinking': False, 'stop': ['Question:']}
app = modal.App('cs467-mmlu-core-paired-audit')
volume = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = modal.Image.debian_slim(python_version='3.11').pip_install('numpy==2.2.6')
if modal.is_local():
    image = (image.add_local_file(HERE / 'audit.py', '/root/core_panel/audit.py')
             .add_local_file(HERE.parent.parent / 'coverage_readouts' / 'training_scale' / 'collection.json',
                             '/root/scale_collection.json'))


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def load(path):
    return json.loads(path.read_text())


def verified():
    """Return only audited fit/dev rows; no outcomes or prompts leave the caller."""
    import hashlib
    import sys

    import numpy as np

    sys.path.insert(0, str(HERE))
    from audit import canonical

    provenance = {}

    def check(path, expected):
        with path.open('rb') as file:
            sha = hashlib.file_digest(file, 'sha256').hexdigest()
        assert sha == expected, str(path)
        provenance[str(path)] = sha

    fx = LATEST / 'execution'
    summary = load(fx / 'manifest.json')
    protected_path = LATEST / 'design/data_manifest.json'
    check(protected_path, summary['data_preflight_manifest_sha256'])
    manifest = load(protected_path)
    protected = {r['canonical_task_id'] for r in manifest['queries']}
    allowed = {k: {r['source_index'] for r in manifest['eligible_fit_records'][f'mmlu_{k}']}
               for k in ('train', 'dev')}
    for name, key in [('records.jsonl', 'records_sha256'), ('fit_labels.npy', 'fit_labels_sha256')]:
        check(fx / name, summary[key])
    catalog = records(fx / 'records.jsonl')
    selected = [r for r in catalog if r['family'] == 'mmlu' and r['role'] in allowed]
    assert all(r['source_index'] in allowed[r['role']] for r in selected)
    assert Counter(r['role'] for r in selected) == {'train': 2015, 'dev': 168}
    assert len({r['payload']['task']['id'] for r in selected}) == len(selected)
    assert all(r['payload']['task']['id'] not in protected for r in selected)
    assert all(r['payload']['generation_policy'] == POLICY for r in selected)
    labels0 = np.load(fx / 'fit_labels.npy', mmap_mode='r')
    assert all(np.isnan(labels0[r['index']]) for r in catalog if r['role'] == 'query')
    ip = INFO / 'records.jsonl'
    check(ip, manifest['source_sha256'][str(ip)])
    info = records(ip)
    scale = load(SCALE / 'manifest.json')
    scale_protocol = SCALE / 'code/protocol.json'
    check(scale_protocol, scale['code_sha256']['protocol.json'])
    design = load(scale_protocol)
    expected = design['official_generation']
    assert expected['ntrain'] == 5 and expected['temperature'] == POLICY['temperature']
    assert expected['max_new_tokens'] == POLICY['max_new_tokens'] and expected['stop'] == POLICY['stop']
    assert expected['max_model_length'] == POLICY['max_context_tokens']
    revisions = {model: design['solvers'][model]['revision'] for model in MODELS}
    assert all(row['payload']['solver_revision'] == revisions['qwen17'] for row in selected)
    fresh = load(Path('/root/scale_collection.json'))
    sources, texts, labels = {}, {}, {}
    for source, path in LOCATIONS.items():
        rp = path / 'records.jsonl'
        check(rp, scale['fresh_records_sha256'] if source == 'fresh' else scale['source_sha256'][str(rp)])
        sources[source] = records(rp)
        stats = scale['prompt_stats'] if source == 'fresh' else load(path / 'manifest.json')['prompts']
        for model in MODELS:
            pp = path / model / 'prompts.jsonl'
            check(pp, stats[model]['sha256'])
            texts[source, model] = records(pp)
            assert len(texts[source, model]) == len(sources[source])
    matched = []
    for row in selected:
        sr = info[row['source_index']]
        source, index = sr['source'], sr['source_index']
        assert source in LOCATIONS and sr['index'] == row['source_index']
        original = sources[source][index]
        assert original['index'] == index
        assert original['official']['question_id'] == sr['official']['question_id']
        assert canonical(original['official']['question']) == row['payload']['task']['id']
        prompts = [texts[source, model][index] for model in MODELS]
        assert prompts[0]['text'] == prompts[1]['text'] == row['payload']['task']['text']
        assert prompts[0]['tokens'] == prompts[1]['tokens'] and len(prompts[0]['tokens']) <= 2048
        matched.append((row, source, index, sr['official']['category']))
    for source, category in sorted({(source, cat) for _, source, _, cat in matched}):
        ids = {i for _, s, i, c in matched if s == source and c == category}
        for model in MODELS:
            path = LOCATIONS[source] / model / 'labels' / f'{category}.json'
            expected = (fresh[model]['generation'][category]['labels_sha256'] if source == 'fresh'
                        else scale['source_sha256'][str(path)])
            check(path, expected)
            table = load(path)  # Historical category files contain multiple roles; project onto preapproved IDs.
            subset = {i: int(y) for i, y in zip(table['indices'], table['labels'], strict=True) if i in ids}
            assert set(subset) == ids and set(subset.values()) <= {0, 1}
            labels[source, category, model] = subset
    counts = {'all': Counter(), 'train': Counter(), 'dev': Counter()}
    pairs = []
    for row, source, index, category in matched:
        a, b = (labels[source, category, model][index] for model in MODELS)
        assert a == labels0[row['index']]
        pairs.append((row['index'], row['role'], category, row['payload']['task']['id'], a, b))
        key = f'{a}{b}'
        for group in ('all', row['role'], f"{row['role']}/{category}"):
            counts.setdefault(group, Counter())[key] += 1
    report = {'models_order': MODELS, 'model_revisions': revisions,
              'official_policy': POLICY, 'unique_paired_fit_tasks': len(matched),
              'outcome_table': {g: {k: v[k] for k in ('00', '01', '10', '11')} for g, v in counts.items()},
              'provenance': provenance, 'protected_tasks': len(protected), 'protected_rows_used': 0,
              'query_split_outcomes_opened': False, 'fit_performed': False,
              'limits': 'Historical packed category files may contain other rows. Only IDs previously eligible for fit/dev were extracted into the assay. Observed one-run disagreement is not a calibrated probability difference; three MMLU subjects only, same model family.'}
    return pairs, report


@app.function(image=image, volumes={'/runs': volume}, cpu=2, memory=2048, timeout=240,
              scaledown_window=5, retries=0)
def scan():
    volume.reload()
    _, report = verified()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / 'core_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    volume.commit()
    return report


@app.local_entrypoint()
def main():
    report = scan.remote()
    (HERE / 'core_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['outcome_table'], indent=2))
