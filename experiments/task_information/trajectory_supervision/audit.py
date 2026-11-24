"""Read-only lineage inspection. Return only schema and aggregate metadata."""
import json
from collections import Counter
from pathlib import Path

BASE = Path('/runs')
EXEC = BASE / 'cs467-general-task-prediction-20261119-v1/execution'
INFO = BASE / 'cs467-information-channels-20261113-v1'
OFFICIAL = BASE / 'cs467-official-coverage-20261107-v1'
INSTRUCTION = BASE / 'cs467-instruction-transfer-20261118-v1'


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def read(path):
    return json.loads(path.read_text())


def schema(row):
    return {key: type(value).__name__ for key, value in row.items()}


def run():
    records = jsonl(EXEC / 'records.jsonl')
    info = jsonl(INFO / 'records.jsonl')
    info_prompts = jsonl(INFO / 'prompts.jsonl')
    official = jsonl(OFFICIAL / 'records.jsonl')
    fit = [r for r in records if r['role'] != 'query']
    fit_mmlu = [r for r in fit if r['source'] == 'mmlu']
    out = {
        'counts': dict(Counter('/'.join([r['role'], r['family'], r['group']]) for r in fit)),
        'mmlu_origin': dict(Counter(info[r['source_index']]['source'] for r in fit_mmlu)),
        'info_schema': schema(info[fit_mmlu[0]['source_index']]),
        'info_prompt_schema': schema(info_prompts[fit_mmlu[0]['source_index']]),
        'official_record_schema': schema(official[0]),
        'answers': {}, 'instruction': {},
    }
    for model in ['qwen17', 'qwen8']:
        prompts = jsonl(OFFICIAL / model / 'prompts.jsonl')
        data = {}
        for category in sorted({r['group'] for r in fit_mmlu}):
            loc = OFFICIAL / model
            labels = read(loc / 'labels' / (category + '.json'))
            answers = read(loc / 'answers' / (category + '.json'))
            paths = sorted(p.name for p in loc.iterdir())
            pos = {idx: i for i, idx in enumerate(labels['indices'])}
            ridx = [info[r['source_index']]['source_index'] for r in fit_mmlu if r['group'] == category
                    and info[r['source_index']]['source'] == 'official']
            selected = [answers[pos[i]] for i in ridx if i in pos]
            match = next((i for i in ridx if i in pos), None)
            first = selected[0] if selected else {}
            data[category] = {
                'paths': paths, 'aligned_lengths': len(labels['indices']) == len(answers),
                'fit_count': len(selected), 'requested_official': len(ridx), 'answer_schema': schema(first),
                'list_entries': {k: sorted({type(e).__name__ for e in v}) for k, v in first.items() if isinstance(v, list)},
                'answer_identity_fields': [k for k in first if match is not None and k in official[match]['official'] and first[k] == official[match]['official'][k]],
                'official_prompt_schema': schema(prompts[match]) if match is not None else {},
                'prompt_equality': sum(prompts[info[r['source_index']]['source_index']].get('text') == r['payload']['task']['text'] for r in fit_mmlu if r['group'] == category and info[r['source_index']]['source'] == 'official'),
            }
        out['answers'][model] = data
    for family in ['ifeval', 'ifbench']:
        needed = {r['source_index'] for r in fit if r['family'] == family}
        response = [r for r in jsonl(INSTRUCTION / family / 'responses.jsonl') if r['index'] in needed]
        out['instruction'][family] = {'response_schema': schema(response[0]), 'fit_count': len(response),
                                      'finish_reason': dict(Counter(r['finish_reason'] for r in response))}
    return out
