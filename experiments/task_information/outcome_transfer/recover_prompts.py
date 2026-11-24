"""Recover before-answer messages from a score-blind, pinned WILD sample."""
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

import modal

HERE = Path(__file__).resolve().parent
OUTPUT = Path('/runs/cs467-outcome-transfer-20261120-v1')
PROTECTED = Path('/runs/cs467-general-task-prediction-20261119-v1/design/data_manifest.json')
RAW_REV = '06af2cc48c351a9c67b9caec4dff7d1c43d451dd'
RAW_BASE = f'https://huggingface.co/datasets/kensho/WILD-raw/resolve/{RAW_REV}'
SHARDS = {
    0: '7deb95e8af90a8307e81c92b8eee783baaf0be4b9ced0c8dd801c0769658c031',
    7: '50a8effc21f945f3710d9e15c2ac70325056653f119836b559dc05c30a436e53',
    14: '2d017471dd9cf4c7a7850f7e47e8018f9a9537e534c69c430103b303d6c7cac8',
}
# Hold out the entire MMLU predecessor, despite partial lexical screening.
# Leave CommonsenseQA out because nearly all keys failed the table join.
EXCLUDED = {'mmlu', 'commonsense_qa'}
CAP_PER_SOURCE = 2048
KEYS = ['task', 'subtask', 'item_id']

app = modal.App('cs467-outcome-transfer-recover-prompts')
volume = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('pyarrow==20.0.0', 'numpy==2.2.6', 'scikit-learn==1.6.1')
         .env({'OPENBLAS_NUM_THREADS': '2', 'OMP_NUM_THREADS': '2'}))
if modal.is_local():
    for name in ('audit_runner.py',):
        image = image.add_local_file(HERE / name, f'/root/recovery/{name}')
    for name in ('audit.py', 'near_audit.py'):
        image = image.add_local_file(HERE.parent / 'paired_panel' / name, f'/root/recovery/{name}')
    image = image.add_local_file(HERE.parent / 'full_task_history' / 'protocol.json', '/root/protected_protocol.json')


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def fingerprint(obj):
    return hashlib.sha256(dump(obj).encode()).hexdigest()


def input_messages(raw):
    messages = json.loads(raw)
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return None
    roles = [m.get('role') for m in messages]
    if roles not in (['user', 'assistant'], ['system', 'user', 'assistant']):
        return None
    result = []
    for message in messages[:-1]:
        if not isinstance(message.get('content'), str) or not message['content'].strip():
            return None
        result.append({'role': message['role'], 'content': message['content']})
    return result


@app.function(image=image, volumes={'/runs': volume}, cpu=2, memory=8192, timeout=1200,
              retries=0, scaledown_window=5)
def recover():
    import pyarrow.parquet as pq

    sys.path.insert(0, '/root/recovery')
    from audit_runner import FILES, screen_items
    from near_audit import digest, protected_catalog

    volume.reload()
    before = json.loads((OUTPUT / 'audit.json').read_text())
    assert digest(PROTECTED) == before['protected_manifest_sha256']
    assert digest(OUTPUT / 'items.parquet') == FILES['items'][1]
    protected = protected_catalog(json.loads(PROTECTED.read_text()),
                                  json.loads(Path('/root/protected_protocol.json').read_text()))
    candidates = set(before['candidate_sources']) - EXCLUDED
    banned = {(r['task'], *r['item_id']) for r in json.loads((OUTPUT / 'quarantine.json').read_text())}
    by_source = defaultdict(list)
    for row in pq.read_table(OUTPUT / 'items.parquet', columns=KEYS).to_pylist():
        key = tuple(row[k] for k in KEYS)
        if key[0] in candidates and key not in banned:
            by_source[key[0]].append(key)
    items = {k for keys in by_source.values()
             for k in sorted(keys, key=lambda v: fingerprint(['recovery-v1', *v]))[:CAP_PER_SOURCE]}
    print(f'Score-blind pool: {len(items):,} item keys across {len(candidates)} sources', flush=True)
    cols = KEYS + ['model', 'conversation']
    variants, found = {}, defaultdict(set)
    counters = defaultdict(Counter)
    per_shard = {}
    for n, expected in SHARDS.items():
        name = f'data-{n:05d}-of-00015.parquet'
        selected_rows = 0
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / name
            with urlopen(f'{RAW_BASE}/{name}', timeout=90) as src, path.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            if digest(path) != expected:
                raise ValueError(f'Raw SHA mismatch: {name}')
            for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=cols):
                data = batch.to_pydict()
                for source, subtask, item, model, raw in zip(*(data[k] for k in cols)):
                    key = source, subtask, item
                    if key not in items:
                        continue
                    selected_rows += 1
                    c = counters[source]
                    c['sampled_observation_rows'] += 1
                    messages = input_messages(raw)
                    if messages is None:
                        c['rejected_role_or_nontext_rows'] += 1
                        continue
                    ph = fingerprint(messages)
                    variants[key, ph] = messages
                    if ph in found[key, model]:
                        c['duplicate_item_model_prompt_rows'] += 1
                    found[key, model].add(ph)
        per_shard[name] = {'sha256': expected, 'selected_observation_rows': selected_rows}
        print(f'{name}: {selected_rows:,} selected observations', flush=True)

    # Recheck actual user/system text, not only the abbreviated question field.
    checks = [(key[0], (key[1], key[2], ph), '\n'.join(m['content'] for m in messages))
              for (key, ph), messages in sorted(variants.items())]
    _, prompt_banned, _ = screen_items(checks, protected)
    # A flag on a prompt variant excludes every observation of the canonical item.
    blocked_keys = {(source, subtask, item) for source, (subtask, item, _) in prompt_banned}
    models = defaultdict(set)
    retained_items = defaultdict(set)
    destination = OUTPUT / 'candidate_inputs.jsonl'
    staging = destination.with_suffix('.part')
    with staging.open('w') as out:
        for (key, model), hashes in sorted(found.items()):
            source, _, _ = key
            if key in blocked_keys:
                counters[source]['protected_full_prompt_observations'] += 1
                continue
            if len(hashes) != 1:
                counters[source]['ambiguous_item_model_observations'] += 1
                continue
            ph, = hashes
            messages = variants[key, ph]
            retained_items[source].add(key)
            models[source].add(model)
            counters[source]['retained_item_model_keys'] += 1
            out.write(dump({'task': source, 'subtask': key[1], 'item_id': key[2], 'model': model,
                            'prompt_sha256': ph, 'messages': messages}) + '\n')
    staging.replace(destination)
    sources = {s: dict(counters[s], sampled_item_keys=sum(k[0] == s for k in items),
                       retained_item_keys=len(retained_items[s]), model_names=sorted(models[s]))
               for s in sorted(candidates)}
    result = {'raw_revision': RAW_REV, 'shards': per_shard, 'seed': 'recovery-v1',
              'cap_per_source': CAP_PER_SOURCE, 'excluded_sources': sorted(EXCLUDED),
              'sources': sources, 'candidate_inputs_sha256': digest(destination),
              'protected_manifest_sha256': before['protected_manifest_sha256'],
              'scope': 'Score-blind input recovery; no labels, no split selection, and no fit. Exact before-answer role/text messages, not model wire serialization. Source graders, run policies, and unique label joins still require verification.'}
    (OUTPUT / 'recovery.json').write_text(json.dumps(result, indent=2) + '\n')
    volume.commit()
    return result


@app.local_entrypoint()
def main():
    report = recover.remote()
    (HERE / 'recovery.json').write_text(json.dumps(report, indent=2) + '\n')
    print({source: (row['retained_item_keys'], len(row['model_names'])) for source, row in report['sources'].items()})
