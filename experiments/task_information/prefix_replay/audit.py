"""Read-only replay-data audit; only aggregate metadata leaves Modal."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/prefix_replay')
app = modal.App('cs467-prefix-replay-audit')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
cache = modal.Volume.from_name('cs467-self-success-cache')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('numpy==2.2.6', 'transformers==5.22.1')
         .env({'HF_HOME': '/cache/hf', 'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'}))
if modal.is_local():
    image = image.add_local_dir(HERE, '/root/prefix_replay', ignore=['__pycache__', '*.log'])


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).open()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@app.function(image=image, cpu=4, memory=16384, timeout=1200, max_containers=1,
              volumes={'/runs': data, '/cache': cache}, scaledown_window=5, retries=0)
def audit():
    from transformers import AutoTokenizer
    import numpy as np

    data.reload()
    root = Path('/runs/cs467-official-coverage-20261107-v1')
    records = rows(root / 'records.jsonl')
    prompts = rows(root / 'qwen17/prompts.jsonl')
    assert len(records) == len(prompts) == 1692
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-1.7B',
                                        revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
                                        local_files_only=True)
    answers = {}
    schemas = {}
    hashes = {}
    for category in sorted({r['official']['category'] for r in records}):
        path = root / 'qwen17/answers' / f'{category}.json'
        value = read(path)
        indices = [r['index'] for r in records if r['official']['category'] == category]
        assert len(value) == len(indices)
        summary = read(root / 'qwen17/categories' / f'{category}.json')
        assert sha(path) == summary['answers_sha256']
        for index, answer in zip(indices, value):
            answers[index] = answer
        schemas[category] = {
            'keys': sorted(value[0]),
            'nested_keys': {k: sorted(v) for k, v in value[0].items() if isinstance(v, dict)},
            'records': len(value), 'sha256': sha(path),
        }
        hashes[category] = summary['answers_sha256']
    assert set(answers) == set(range(len(records)))
    lengths = np.zeros(len(records), dtype=int)
    marker = np.zeros(len(records), dtype=bool)
    for i, record in enumerate(records):
        text = answers[i]['model_outputs']
        lengths[i] = len(tok.encode(text, add_special_tokens=False))
        marker[i] = 'answer is' in text.lower()
    roles = np.array([r['role'] for r in records])
    categories = np.array([r['official']['category'] for r in records])
    split = {}
    for name, mask in {
        'train_union': roles == 'train',
        'dev': roles == 'dev',
        'held_out': roles == 'test',
    }.items():
        split[name] = {
            'questions': int(mask.sum()),
            'categories': dict(Counter(categories[mask].tolist())),
            'token_length_quantiles': np.quantile(lengths[mask], [0, .1, .25, .5, .75, .9, 1]).tolist(),
            'shorter_than_16': int((lengths[mask] < 16).sum()),
            'shorter_than_64': int((lengths[mask] < 64).sum()),
            'shorter_than_256': int((lengths[mask] < 256).sum()),
            'answer_is_marker_present': int(marker[mask].sum()),
            'max_prompt_plus_256_tokens': int(max(len(prompts[i]['tokens']) for i in np.flatnonzero(mask)) + 256),
        }
    return {
        'source_run': str(root), 'records': len(records), 'responses': len(answers),
        'response_schemas': schemas, 'splits': split,
        'query_outcomes_read': False, 'response_text_exported': False,
        'prompt_rule': 'Original exact official prompt; generated text is re-tokenized without special tokens for replay.',
        'notes': [
            'Length and marker statistics are computed without reading official binary labels.',
            'The marker statistic describes the full response, not whether it occurs inside a particular prefix.',
            'Previously viewed held-out categories are regression evidence, not fresh confirmation.',
        ],
    }


@app.local_entrypoint()
def main():
    result = audit.remote()
    (HERE / 'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
