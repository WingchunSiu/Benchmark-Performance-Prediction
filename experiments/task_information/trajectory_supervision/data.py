"""Join only eligible historical responses to the frozen full-task catalog."""

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE = Path('/runs')
EXEC = BASE / 'cs467-general-task-prediction-20261119-v1/execution'
INFO = BASE / 'cs467-information-channels-20261113-v1'
OFFICIAL = BASE / 'cs467-official-coverage-20261107-v1'
INSTRUCTION = BASE / 'cs467-instruction-transfer-20261118-v1'
FRESH = BASE / 'cs467-sample-scale-20261107-v1/fresh'
BEHAVIOR = BASE / 'cs467-behavior-methods-20261119-v1'
PARENT = EXEC.parent
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def read(path):
    return json.loads(path.read_text())


def text_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def task_id(text):
    return text_hash(re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text).casefold()).strip())


@dataclass(frozen=True)
class Trace:
    response: str
    origin: str
    prompt_tokens: tuple[int, ...]


def instruction_policy():
    return {'temperature': 0, 'max_new_tokens': 4096, 'max_context_tokens': 8192,
            'top_p': 1, 'thinking': False, 'stop': []}


def mmlu_policy():
    return {'temperature': 0, 'max_new_tokens': 2048, 'max_context_tokens': 4096,
            'top_p': 1, 'thinking': False, 'stop': ['Question:']}


def load():
    """No query outcome file is opened; only eligible fit rows are retained from shared archives."""
    sources = {}

    def remember(path):
        sources[str(path)] = sha(path)
        return path

    parent = read(remember(EXEC / 'manifest.json'))
    for name in ('records.jsonl', 'fit_labels.npy', 'solver.npy', 'support_orders.json'):
        path = remember(EXEC / name)
        assert sources[str(path)] == parent[path.stem + '_sha256']
    records = jsonl(EXEC / 'records.jsonl')
    y = np.load(EXEC / 'fit_labels.npy')
    frozen = remember(PARENT / 'design/data_manifest.json')
    assert sha(frozen) == parent['data_preflight_manifest_sha256']
    protected = {r['canonical_task_id'] for r in read(frozen)['queries']}
    ids = defaultdict(set)
    for i, row in enumerate(records):
        task = row['payload']['task']
        assert i == row['index'] and text_hash(task['text']) == task['sha256']
        assert row['payload']['solver_revision'] == REVISION
        prefill = row['payload']['solver_prefill']
        assert prefill['complete_prompt'] and not prefill['generated_tokens']
        assert prefill['prompt_sha256'] == task['sha256'] and prefill['solver_revision'] == REVISION
        assert not row['payload']['history']
        if row['role'] != 'query':
            assert task['id'] not in protected and y[i] in (0, 1)
        else:
            assert task['id'] in protected and np.isnan(y[i])
        ids[row['role']].add(task['id'])
    assert len(ids['train'] | ids['dev'] | ids['support']) == 2439
    fit = [r for r in records if r['role'] != 'query']
    info = jsonl(remember(INFO / 'records.jsonl'))
    info_prompts = jsonl(remember(INFO / 'prompts.jsonl'))
    by_origin_group = defaultdict(list)
    for row in fit:
        if row['family'] == 'mmlu':
            old = info[row['source_index']]
            assert old['index'] == row['source_index'] and old['role'] == row['role']
            assert row['group'] == old['official']['category']
            by_origin_group[(old['source'], row['group'])].append((row, old))
    traces = {}
    for origin, root in [('official', OFFICIAL), ('fresh', FRESH)]:
        native = jsonl(remember(root / 'records.jsonl'))
        path = root / 'qwen17'
        matched = jsonl(remember(path / 'prompts.jsonl'))
        for (source, group), pairs in sorted(by_origin_group.items()):
            if source != origin:
                continue
            labels_file = remember(path / 'labels' / f'{group}.json')
            response_file = remember(path / 'answers' / f'{group}.json')
            labels = read(labels_file)
            answers = read(response_file)
            category_meta = read(remember(path / 'categories' / f'{group}.json'))
            assert sources[str(labels_file)] == category_meta['labels_sha256']
            assert sources[str(response_file)] == category_meta['answers_sha256']
            source_indices = labels['indices']
            assert source_indices == [r['index'] for r in native if r['official']['category'] == group]
            assert len(source_indices) == len(labels['labels']) == len(answers)
            pos = {idx: i for i, idx in enumerate(source_indices)}
            for row, old in pairs:
                i, j = row['index'], old['source_index']
                task = row['payload']['task']
                assert row['payload']['generation_policy'] == mmlu_policy()
                assert native[j]['index'] == j
                item = answers[pos[j]]
                for k in ('question_id', 'question', 'options', 'category'):
                    assert item[k] == old['official'][k] == native[j]['official'][k]
                assert task_id(item['question']) == task['id']
                assert matched[j] == info_prompts[old['index']]
                assert matched[j]['text'] == task['text']
                assert y[i] == labels['labels'][pos[j]]
                assert i not in traces and isinstance(item['model_outputs'], str)
                traces[i] = Trace(item['model_outputs'], origin, tuple(matched[j]['tokens']))
    assert len(traces) == sum(len(pairs) for pairs in by_origin_group.values()) == 2183

    beh = jsonl(remember(BEHAVIOR / 'records.jsonl'))
    instruction_records = jsonl(remember(INSTRUCTION / 'records.jsonl'))
    instruction_prompts = jsonl(remember(INSTRUCTION / 'prompts.jsonl'))
    generation = read(remember(INSTRUCTION / 'generate.json'))
    for family in ('ifeval', 'ifbench'):
        selected = {r['source_index']: r for r in fit if r['family'] == family}
        path = remember(INSTRUCTION / family / 'responses.jsonl')
        assert sources[str(path)] == generation['summary'][family]['response_sha256']
        for response in jsonl(path):
            j = response['index']
            if j not in selected:
                continue
            row = selected[j]
            task = row['payload']['task']
            assert instruction_records[j]['benchmark'] == beh[j]['benchmark'] == family
            assert instruction_records[j]['key'] == response['key']
            assert instruction_records[j]['prompt'] == beh[j]['prompt'] == response['prompt']
            assert instruction_prompts[j]['text'] == task['text'] and task_id(response['prompt']) == task['id']
            assert row['payload']['generation_policy'] == instruction_policy()
            assert row['index'] not in traces and isinstance(response['response'], str)
            traces[row['index']] = Trace(response['response'], family, tuple(instruction_prompts[j]['tokens']))
    assert set(traces) == {r['index'] for r in fit}
    query = [r for r in records if r['role'] == 'query']
    assert set(traces).isdisjoint(r['index'] for r in query)
    fit_counts = dict(Counter((r['role'] + '/' + traces[r['index']].origin) for r in fit))
    info = {'counts': fit_counts, 'query_suites': dict(Counter(r['suite'] for r in query)),
            'fit_rows_without_target_text': 0, 'uses_peer_model': False,
            'fit_policy_gold_or_checker_fields_as_features': False,
            'protected_canonical_tasks': len(protected), 'fit_dev_support_query_disjoint': True,
            'artifact_sha256': sources}
    return records, y, traces, info
