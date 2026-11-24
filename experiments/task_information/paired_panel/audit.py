"""Audit exact task alignment in public Marin traces, without extracting outcomes."""
import hashlib
import json
import re
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from urllib.request import urlopen

DATASET = 'marin-community/grug-67b-a2b-snowball-post-sft-evals'
REVISION = 'ad03b3669eec9b583bb35e3790c989b4101763f4'
BASE = 'https://huggingface.co'
FIELDS = {'MATH500': ('problem', 'unique_id'), 'GPQADiamond': ('Question', 'Record ID'),
          'IFEval': ('prompt', 'key')}


def canonical(text):
    text = re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text).casefold()).strip()
    if not text:
        raise ValueError('Empty task stem')
    return hashlib.sha256(text.encode()).hexdigest()


def select(siblings):
    files = {}
    for item in siblings:
        path = item['rfilename']
        parts = path.split('/')
        if len(parts) != 8 or parts[:2] != ['v2026-07-24', 'artifacts'] or parts[3] != 'current':
            continue
        model = parts[2]
        match = re.fullmatch(r'samples_(MATH500|GPQADiamond|IFEval)_.*\.jsonl', parts[-1])
        if match:
            suite = match[1]
            if parts[5] != suite + '_0shot' or (suite, model) in files:
                raise ValueError(f'Ambiguous canonical sample file {path}')
            files[suite, model] = path
    model_sets = [{m for s, m in files if s == suite} for suite in FIELDS]
    if len(model_sets[0]) != 7 or any(models != model_sets[0] for models in model_sets):
        raise ValueError('Expected exact three-suite by seven-model artifact grid')
    return files


def scan(suite, stream):
    stem_field, native_field = FIELDS[suite]
    content_hash = hashlib.sha256()
    tasks, requests = {}, Counter()
    n = 0
    native_to_task = {}
    for line in stream:
        content_hash.update(line)
        row = json.loads(line)
        doc = row['doc']
        stem = canonical(doc[stem_field])
        native = str(doc[native_field])
        if native in native_to_task and native_to_task[native] != stem:
            raise ValueError(f'{suite}: one native ID points to multiple tasks')
        native_to_task[native] = stem
        tasks.setdefault(stem, set()).add(native)
        requests[stem] += 1
        n += 1
    if not n:
        raise ValueError(f'{suite}: empty artifact')
    return tasks, {'rows': n, 'distinct_canonical_tasks': len(tasks), 'distinct_native_ids': len(native_to_task),
                   'canonical_tasks_with_multiple_rows': sum(v > 1 for v in requests.values()),
                   'source_sha256': content_hash.hexdigest()}


def file_audit(item):
    (suite, model), path = item
    url = f'{BASE}/datasets/{DATASET}/resolve/{REVISION}/{quote(path)}'
    with urlopen(url, timeout=90) as stream:
        tasks, counts = scan(suite, stream)
    print(f'{suite}: {model}, {counts["rows"]} rows', flush=True)
    return suite, model, path, tasks, counts


def audit(protected_manifest):
    protected = {}
    for row in protected_manifest['queries']:
        protected.setdefault(row['canonical_task_id'], set()).add(row['suite'])
    with urlopen(f'{BASE}/api/datasets/{DATASET}/revision/{REVISION}', timeout=45) as response:
        dataset = json.load(response)
    if dataset['sha'] != REVISION:
        raise ValueError('Hub returned unexpected snapshot')
    files = select(dataset['siblings'])
    outputs = {s: {} for s in FIELDS}
    checks = {s: {} for s in FIELDS}
    with ThreadPoolExecutor(max_workers=6) as executor:
        for s, m, path, tasks, counts in executor.map(file_audit, sorted(files.items())):
            outputs[s][m] = tasks
            checks[s][m] = {'path': path, **counts}
    coverage = {}
    for s, by_model in outputs.items():
        sets = [set(tasks) for tasks in by_model.values()]
        shared = set.intersection(*sets)
        all_stems = set.union(*sets)
        collision = all_stems & protected.keys()
        common_collision = shared & protected.keys()
        coverage[s] = {
            'union_tasks': len(all_stems), 'seven_way_tasks': len(shared),
            'all_pairs_min_tasks': min(len(a & b) for a in sets for b in sets),
            'seven_way_native_id_inconsistencies': sum(len(set.union(*(v[x] for v in by_model.values()))) != 1 for x in shared),
            'exact_protected_union': len(collision), 'exact_protected_seven_way': len(common_collision),
            'seven_way_after_exact_exclusion_upper_bound': len(shared - common_collision),
            'protected_overlap_by_suite_non_disjoint': dict(sorted(Counter(k for x in collision for k in protected[x]).items())),
            'per_model': checks[s],
        }
    return {'dataset': DATASET, 'revision': REVISION,
            'protection_scope': 'Exact normalized task-stem identity against full_task_history design catalog only',
            'protected_unique_tasks': len(protected), 'protected_rows': len(protected_manifest['queries']),
            'outcome_labels_extracted': False, 'raw_examples_exported': False,
            'eligibility': 'Not authorized for fitting; needs full historical protection, template and near-duplicate audit, and checker/policy reconciliation',
            'coverage': coverage}
