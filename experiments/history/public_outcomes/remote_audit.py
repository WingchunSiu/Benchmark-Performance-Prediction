"""Inspect pinned public outcome data on a CPU; keep records on Modal."""
import json
from pathlib import Path
import modal

LOCAL = Path(__file__).resolve().parent
app = modal.App('cs467-public-outcomes-audit-20261023')
cache = modal.Volume.from_name('cs467-self-success-cache')
data = modal.Volume.from_name('cs467-public-outcomes-20261023', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.6.0', 'transformers==4.51.3', 'numpy==2.2.6', 'safetensors==0.5.3', 'accelerate==1.6.0', 'huggingface-hub==0.30.2')
    .env({'HF_HOME': '/cache/hf', 'HF_HUB_DISABLE_XET': '1', 'TOKENIZERS_PARALLELISM': 'false'}))
SOURCES = {
    'mmlu': {'id': 'Hanqix/GCM-dataset-Qwen3-8B', 'revision': '6c2511d27d740916bfb3564c31dea162006954a5'},
    'triviaqa': {'id': 'Hanqix/GCM-dataset-TriviaQA_Qwen3-8B', 'revision': 'c423fa108c315b99e44d5641ded25faf1e4d733a'},
}

@app.function(image=image, cpu=4, memory=8192, timeout=1800, volumes={'/cache': cache, '/runs': data})
def audit():
    import hashlib, re, unicodedata
    from collections import Counter, defaultdict
    import numpy as np
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    root = Path('/runs/gcm-audit-v1'); root.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218')
    norm = lambda s: re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', s)).strip().casefold()
    result = {'sources': SOURCES, 'datasets': {}}
    for domain, source in SOURCES.items():
        path = Path(hf_hub_download(source['id'], 'graded_dataset_generations.jsonl', repo_type='dataset', revision=source['revision'], cache_dir=str(root/'raw_cache')))
        with path.open() as stream: rows = [json.loads(line) for line in stream if line.strip()]
        by_prompt, by_stem = defaultdict(list), defaultdict(list)
        splits = defaultdict(Counter); lengths = []; completions = []; invalid = []; subjects = Counter()
        for i, row in enumerate(rows):
            if not isinstance(row.get('input_prompt'), str) or not row['input_prompt'].strip() or row.get('is_correct') not in ['yes', 'no']:
                invalid.append(i); continue
            prompt = row['input_prompt']; split = row.get('split', 'MISSING'); y = row['is_correct']
            splits[split][y] += 1
            body = prompt.split('\n\n\n', 1)[-1] if domain == 'mmlu' else prompt
            body = re.sub(r'^Question:\s*', '', body).strip()
            body = re.sub(r'\s*Answer:\s*$', '', body)
            stem = re.split(r'\nA\.\s', body, maxsplit=1)[0]
            by_prompt[norm(prompt)].append((i, split, y)); by_stem[norm(stem)].append((i, split, y))
            chat = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            lengths.append(len(tokenizer.encode(chat, add_special_tokens=False)))
            completions.append(len(tokenizer.encode(row.get('cleaned_model_completion', ''), add_special_tokens=False)))
            subjects[str(row.get('subject'))] += 1
        def duplicates(groups):
            dup = [v for v in groups.values() if len(v) > 1]
            cross = [v for v in dup if len({r[1] for r in v}) > 1]
            return {'groups': len(dup), 'extra_rows': sum(len(v)-1 for v in dup), 'cross_split_groups': len(cross),
                'cross_split_rows': sum(len(v) for v in cross), 'label_conflict_groups': sum(len({r[2] for r in v}) > 1 for v in dup)}
        out = {'rows': len(rows), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'bytes': path.stat().st_size,
            'keys': sorted({k for r in rows for k in r}), 'splits': {s: dict(c) for s,c in splits.items()}, 'invalid_rows': invalid,
            'prompt_duplicates': duplicates(by_prompt), 'stem_duplicates': duplicates(by_stem),
            'prompt_token_quantiles': dict(zip(['min','p50','p90','p95','p99','max'], np.percentile(lengths,[0,50,90,95,99,100]).tolist())),
            'prompt_over_1024': sum(n>1024 for n in lengths), 'prompt_over_2048': sum(n>2048 for n in lengths),
            'completion_token_quantiles': dict(zip(['min','p50','p90','p99','max'], np.percentile(completions,[0,50,90,99,100]).tolist())),
            'empty_completions': sum(n==0 for n in completions), 'subjects': dict(subjects),
            'contains_think_tag': sum('<think>' in r.get('cleaned_model_completion','') for r in rows),
            'raw_path': str(path)}
        result['datasets'][domain] = out
    (root/'audit.json').write_text(json.dumps(result, indent=2)); data.commit(); cache.commit()
    return result

@app.local_entrypoint()
def main():
    result = audit.remote(); (LOCAL/'audit_metadata.json').write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2))
