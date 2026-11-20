"""Durable all-cloud experiment. The laptop receives small metadata only."""
import json
import sys
from pathlib import Path

import modal

LOCAL = Path(__file__).resolve().parent
app = modal.App('cs467-scaled-value-20261022')
cache = modal.Volume.from_name('cs467-self-success-cache', create_if_missing=True)
data = modal.Volume.from_name('cs467-scaled-value-20261022', create_if_missing=True)
base = (modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.6.0', 'transformers==4.51.3', 'numpy==2.2.6', 'safetensors==0.5.3', 'accelerate==1.6.0', 'huggingface-hub==0.30.2')
    .env({'HF_HOME': '/cache/hf', 'HF_HUB_DISABLE_XET': '1', 'TOKENIZERS_PARALLELISM': 'false', 'PYTHONPATH': '/root/experiment',
          'OMP_NUM_THREADS': '6', 'OPENBLAS_NUM_THREADS': '6', 'MKL_NUM_THREADS': '6'}))
cpu_base = base.pip_install('pandas==2.2.3', 'pyarrow==19.0.1', 'scikit-learn==1.6.1', 'scipy==1.15.2', 'joblib==1.4.2')
cpu_image = cpu_base.add_local_dir(LOCAL, '/root/experiment', ignore=['*.log', '*.pyc', '__pycache__', '*.partial'])
training_image = cpu_base.pip_install('peft==0.15.2').add_local_dir(LOCAL, '/root/experiment', ignore=['*.log', '*.pyc', '__pycache__', '*.partial'])
generation_image = (base.pip_install('vllm==0.8.5', 'numpy==1.26.4', 'fastapi==0.115.12', 'starlette==0.46.2')
    .env({'VLLM_USE_V1': '0', 'VLLM_WORKER_MULTIPROC_METHOD': 'spawn', 'DO_NOT_TRACK': '1'})
    .add_local_dir(LOCAL, '/root/experiment', ignore=['*.log', '*.pyc', '__pycache__', '*.partial']))
VOLUMES = {'/cache': cache, '/runs': data}


def config():
    return json.loads(Path('/root/experiment/protocol.json').read_text())


def root_for(p):
    return Path('/runs') / p['run_id']


@app.function(image=generation_image, cpu=2, memory=4096, timeout=180, volumes=VOLUMES)
def generation_preflight():
    import vllm
    from vllm import LLM, SamplingParams
    from transformers import AutoConfig
    p = config(); model_config = AutoConfig.from_pretrained(p['model']['id'], revision=p['model']['revision'])
    return {'vllm': vllm.__version__, 'model_type': model_config.model_type, 'sampling_valid': bool(SamplingParams(**p['sampling']))}


@app.function(image=cpu_image, cpu=4, memory=8192, timeout=1800, retries=0, volumes=VOLUMES)
def prepare():
    import hashlib
    import re
    import numpy as np
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from scale_core import digest, read_jsonl, sha, utc, write_json
    p = config(); root = root_for(p); data.reload(); root.mkdir(parents=True, exist_ok=True)
    protocol_hash = digest(p)
    if (root / 'manifest.json').exists():
        result = json.loads((root / 'manifest.json').read_text())
        if result['protocol_sha256'] != protocol_hash:
            previous = json.loads((root / 'protocol.json').read_text())
            old_science = {k: v for k, v in previous.items() if k != 'resources'}
            new_science = {k: v for k, v in p.items() if k != 'resources'}
            assert old_science == new_science and not (root / 'MODEL_LOCK.json').exists()
            write_json(root / 'resource_amendment.json', {'utc': utc(), 'old': previous['resources'], 'new': p['resources'],
                'reason': 'First two 64-answer chunks used 646.85s; allow headroom above the initial 10-H100-hour successful-generation ceiling. Scientific protocol and cached draws unchanged.'})
            write_json(root / 'protocol.json', p); result['protocol_sha256'] = protocol_hash
            write_json(root / 'manifest.json', result); data.commit()
        assert sha(root / 'records.jsonl') == result['records_sha256']
        assert len(read_jsonl(root / 'records.jsonl')) == result['questions']
        return result
    seed = json.loads(Path('/root/experiment/pilot_seed.json').read_text()); old = seed['records']
    normalize = lambda text: re.sub(r'\s+', ' ', text).strip().lower()
    excluded = {normalize(r['raw_question']) for r in old}; old_ids = {r['source_index'] for r in old}
    tokenizer = AutoTokenizer.from_pretrained(p['model']['id'], revision=p['model']['revision'])
    source_path = hf_hub_download(p['dataset']['id'], 'data/test-00000-of-00001.parquet', repo_type='dataset', revision=p['dataset']['revision'], cache_dir=str(root / 'dataset_cache'))
    pool = []; seen = set()
    for source in pd.read_parquet(source_path).to_dict('records'):
        identity = normalize(source['question'])
        if identity in seen: continue
        seen.add(identity)
        if identity in excluded or int(source['question_id']) in old_ids: continue
        options = '\n'.join(f'{chr(65+i)}. {v}' for i, v in enumerate(source['options']))
        problem = source['question'] + '\n\nOptions:\n' + options
        content = problem + '\n\nPlease reason step by step, then put only the letter of the correct option inside \\boxed{}, for example \\boxed{A}.'
        prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
        if tokens > p['input_limit']: continue
        assert source['answer'] == chr(65 + int(source['answer_index']))
        pool.append({'source_index': int(source['question_id']), 'raw_question': source['question'], 'subject': source['category'],
                     'problem': problem, 'gold': source['answer'], 'prompt': prompt, 'input_tokens': tokens, 'reused': False})
    order = np.random.default_rng(p['seed']).permutation(len(pool)); cursor = 0; records = []
    for split, size in p['splits'].items():
        reuse = [r for r in old if r['split'] == split] if split != 'test' else []
        for row in reuse:
            records.append({**row, 'index': len(records), 'old_index': row['index'], 'reused': True})
        for j in order[cursor:cursor+size-len(reuse)]:
            records.append({**pool[int(j)], 'index': len(records), 'split': split,
                            'samples': p['new_train_samples'] if split == 'train' else p['evaluation_samples']})
        cursor += size-len(reuse)
    assert len(records) == sum(p['splits'].values()) and len({r['source_index'] for r in records}) == len(records)
    assert len({normalize(r['raw_question']) for r in records}) == len(records)
    assert not {r['source_index'] for r in records if r['split'] == 'test'} & old_ids
    (root / 'records.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records))
    (root / 'protocol.json').write_text(json.dumps(p, indent=2)); (root / 'rollouts').mkdir(exist_ok=True)
    mapping = {r['old_index']: r for r in records if r['reused']}; chunks = []
    old_root = Path('/cache/results') / p['old_run_id']
    for source_meta in sorted(old_root.glob('*.json')):
        if not source_meta.stem.startswith(('train_', 'validation_')): continue
        original = json.loads(source_meta.read_text()); original_data = source_meta.with_suffix('.jsonl')
        assert original['model'] == p['model'] and original['sampling'] == p['sampling'] and sha(original_data) == original['sha256']
        raw = read_jsonl(original_data); assert all(r['index'] in mapping for r in raw)
        split = mapping[raw[0]['index']]['split']; key = split + '_reuse_' + source_meta.stem.split('_')[-1]
        dest = root / 'rollouts' / f'{key}.jsonl'
        dest.write_text(''.join(json.dumps({**r, 'index': mapping[r['index']]['index']}, ensure_ascii=False)+'\n' for r in raw))
        meta = {'key': key, 'split': split, 'reused': True, 'source_run': p['old_run_id'], 'source_key': source_meta.stem,
                'source_sha256': original['sha256'], 'sha256': sha(dest), 'generation_seconds': 0., 'samples': original['samples'],
                'model': p['model'], 'sampling': p['sampling'], 'output_tokens': original['output_tokens']}
        write_json(dest.with_suffix('.json'), meta)
        chunks.append({'key': key, 'split': split, 'reused': True, 'indices': [mapping[r['index']]['index'] for r in raw]})
    for split in p['splits']:
        rows = [r for r in records if r['split'] == split and not r['reused']]; width = 64 if split == 'train' else 32
        for off in range(0, len(rows), width):
            chunk = rows[off:off+width]; chunks.append({'key': f'{split}_new_{off:04d}', 'split': split, 'reused': False, 'indices': [r['index'] for r in chunk]})
    result = {'created_utc': utc(), 'protocol_sha256': protocol_hash, 'records_sha256': sha(root / 'records.jsonl'),
              'questions': len(records), 'new_generation_answers': sum(r['samples'] for r in records if not r['reused']),
              'total_answers': sum(r['samples'] for r in records), 'splits': p['splits'], 'chunks': chunks,
              'old_test_excluded': True, 'normalized_stem_duplicates': 0, 'cloud_root': str(root), 'source_pool_remaining': len(pool)}
    write_json(root / 'manifest.json', result); data.commit(); cache.commit(); return result


@app.cls(image=generation_image, gpu='H100', cpu=8, memory=49152, timeout=1800, retries=0,
         max_containers=2, scaledown_window=30, volumes=VOLUMES)
class Solver:
    @modal.enter()
    def setup(self):
        import time
        from vllm import LLM
        p = config(); start = time.monotonic()
        self.model = LLM(model=p['model']['id'], revision=p['model']['revision'], tokenizer_revision=p['model']['revision'],
            dtype='bfloat16', max_model_len=18432, gpu_memory_utilization=.88, max_num_seqs=96,
            max_num_batched_tokens=8192, enable_chunked_prefill=True, enforce_eager=False, seed=p['seed'],
            generation_config='vllm', enable_prefix_caching=False)
        self.startup = time.monotonic()-start

    @modal.method()
    def generate(self, rows, key):
        import time
        import torch
        import vllm
        from vllm import SamplingParams
        from scale_core import digest, sha, utc, write_json
        p = config(); root = root_for(p); data.reload(); dest = root / 'rollouts' / (key+'.jsonl'); meta_path = dest.with_suffix('.json')
        fingerprint = digest({'rows': rows, 'sampling': p['sampling'], 'seed': p['seed']})
        if meta_path.exists():
            meta = json.loads(meta_path.read_text()); assert meta['fingerprint'] == fingerprint; return meta
        if rows[0]['split'] == 'test': assert (root / 'PREDICTIONS_LOCK.json').exists()
        tokenizer = self.model.get_tokenizer(); inputs = [{'prompt_token_ids': tokenizer.encode(r['prompt'], add_special_tokens=False)} for r in rows]
        assert all(len(r['prompt_token_ids']) <= p['input_limit'] for r in inputs)
        params = [SamplingParams(n=r['samples'], seed=p['seed']+1009*r['index'], **p['sampling']) for r in rows]
        started_utc = utc(); start = time.monotonic(); outputs = self.model.generate(inputs, params, use_tqdm=False); elapsed = time.monotonic()-start
        raw = [{'index': r['index'], 'prompt_token_ids': x['prompt_token_ids'], 'samples': [
            {'text': s.text, 'token_ids': list(s.token_ids), 'output_tokens': len(s.token_ids), 'finish_reason': s.finish_reason} for s in out.outputs]}
            for r, x, out in zip(rows, inputs, outputs)]
        temporary = dest.with_suffix('.partial'); temporary.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in raw)); temporary.replace(dest)
        meta = {'key': key, 'split': rows[0]['split'], 'questions': len(rows), 'samples': sum(len(r['samples']) for r in raw),
                'generation_seconds': elapsed, 'output_tokens': sum(s['output_tokens'] for r in raw for s in r['samples']),
                'fingerprint': fingerprint, 'sha256': sha(dest), 'model': p['model'], 'sampling': p['sampling'], 'reused': False,
                'started_utc': started_utc, 'completed_utc': utc(), 'startup_seconds': self.startup,
                'runtime': {'torch': str(torch.__version__), 'vllm': str(vllm.__version__), 'gpu': torch.cuda.get_device_name()}}
        write_json(meta_path, meta); data.commit(); print(json.dumps(meta), flush=True); return meta


@app.function(image=training_image, gpu='H100', cpu=8, memory=49152, timeout=10800, retries=0,
              max_containers=1, scaledown_window=5, volumes=VOLUMES)
def training_stage(stage):
    from value_training import extract, predict_test, train
    p = config(); data.reload(); root = root_for(p)
    if stage == 'smoke': return train(root, p, data, smoke=True)
    if stage == 'features': result = extract(root, p, ['train', 'validation']); data.commit(); return result
    if stage == 'train': return train(root, p, data)
    if stage == 'predict': return predict_test(root, p, data)
    raise ValueError(stage)


@app.function(image=cpu_image, cpu=8, memory=16384, timeout=3600, retries=0, volumes=VOLUMES)
def cpu_stage(stage):
    from scale_core import evaluate, fit_baselines, grade_split, sha, utc, write_json
    p = config(); data.reload(); root = root_for(p)
    if stage == 'grade_fit': result = {s: grade_split(root, s) for s in ['train', 'validation']}
    elif stage == 'baseline': result = fit_baselines(root, p)
    elif stage == 'lock':
        paths = ['protocol.json', 'records.jsonl', 'frozen_head.npz', 'text_baseline.joblib', 'training/best/state.pt', 'training/best/adapter/adapter_model.safetensors']
        result = {'created_utc': utc(), 'sha256': {name: sha(root / name) for name in paths}, 'selection': 'validation NLL only; includes zero-update initialization checkpoint'}
        lock = root / 'MODEL_LOCK.json'
        if lock.exists(): assert json.loads(lock.read_text())['sha256'] == result['sha256']; result = json.loads(lock.read_text())
        else: write_json(lock, result)
    elif stage == 'evaluate': grade_split(root, 'test'); result = evaluate(root, p)
    else: raise ValueError(stage)
    data.commit(); return result


@app.function(image=cpu_image, cpu=2, memory=4096, timeout=43200, retries=0, volumes=VOLUMES)
def orchestrate():
    import time
    import traceback
    from scale_core import read_jsonl, sha, utc, write_json
    p = config(); root = root_for(p)
    def mark(phase, state='running', **extra):
        data.reload(); row = {'updated_utc': utc(), 'phase': phase, 'state': state, **extra}
        write_json(root / 'status.json', row); data.commit(); print(json.dumps(row), flush=True)
    try:
        manifest = prepare.remote(); data.reload()
        generation_preflight.remote()
        if (root / 'metrics.json').exists(): mark('complete', 'completed'); return json.loads((root / 'metrics.json').read_text())
        assert (root / 'smoke/result.json').exists(), 'Run and pass GPU training smoke first.'
        smoke = json.loads((root / 'smoke/result.json').read_text()); assert smoke['max_observed_lora_gradient_norm'] > 0
        records = {r['index']: r for r in read_jsonl(root / 'records.jsonl')}
        code_directory = root / 'code'; code_directory.mkdir(exist_ok=True)
        for name in ['remote_run.py', 'value_training.py', 'scale_core.py', 'DESIGN.md']:
            (code_directory / name).write_bytes((Path('/root/experiment') / name).read_bytes())
        write_json(root / 'code_manifest.json', {path.name: sha(path) for path in code_directory.iterdir() if path.is_file()}); data.commit()
        solver = Solver()
        def generate(splits):
            data.reload(); jobs = []; relevant = [c for c in manifest['chunks'] if c['split'] in splits]
            for chunk in relevant:
                if (root / 'rollouts' / (chunk['key']+'.json')).exists(): continue
                payload = [{k: records[i][k] for k in ['index', 'split', 'prompt', 'input_tokens', 'samples']} for i in chunk['indices']]
                jobs.append((payload, chunk['key']))
            completed = len(relevant)-len(jobs); mark('generate_'+'_'.join(splits), chunks_completed=completed, chunks_total=len(relevant))
            for meta in solver.generate.starmap(jobs, order_outputs=False):
                completed += 1; data.reload()
                spent = sum(json.loads(f.read_text())['generation_seconds'] for f in (root / 'rollouts').glob('*.json'))
                mark('generate_'+'_'.join(splits), chunks_completed=completed, chunks_total=len(relevant), last_chunk=meta['key'], generation_seconds=spent)
                if spent > p['resources']['max_successful_new_generation_seconds']: raise RuntimeError('Recorded generation-work ceiling reached; cached progress preserved.')
            if jobs: time.sleep(35)
        generate(['train', 'validation'])
        mark('grade_fit'); cpu_stage.remote('grade_fit')
        mark('features'); training_stage.remote('features')
        mark('convex_baseline'); cpu_stage.remote('baseline')
        mark('lora_training'); training_stage.remote('train')
        mark('lock'); cpu_stage.remote('lock')
        mark('predict_test_before_outcomes'); training_stage.remote('predict')
        generate(['test'])
        mark('evaluate'); result = cpu_stage.remote('evaluate'); data.reload()
        ledger = [json.loads(f.read_text()) for f in (root / 'rollouts').glob('*.json')]
        training = json.loads((root / 'training/result.json').read_text())
        completion = {'completed_utc': utc(), 'status': 'complete', 'new_generation_seconds': sum(m['generation_seconds'] for m in ledger),
                      'new_generation_answers': sum(m['samples'] for m in ledger if not m['reused']), 'training_seconds': training['seconds'],
                      'storage': p['storage'], 'metrics_sha256': sha(root / 'metrics.json')}
        write_json(root / 'completion.json', completion); data.commit(); mark('complete', 'completed', completion=completion)
        return {'completion': completion, 'methods': result['methods'], 'comparisons': result['comparisons']}
    except BaseException as error:
        mark('failed', 'failed', error=str(error), traceback=traceback.format_exc()); raise


@app.function(image=cpu_image, cpu=1, memory=2048, timeout=120, volumes={'/runs': data})
def inspect_run():
    p = config(); root = root_for(p); data.reload(); out = {'cloud_root': str(root)}
    for name in ['manifest.json', 'status.json', 'smoke/result.json', 'baselines.json', 'training/progress.json', 'training/result.json', 'completion.json', 'metrics.json']:
        path = root / name
        if path.exists():
            obj = json.loads(path.read_text())
            if name == 'manifest.json': obj = {k: v for k, v in obj.items() if k != 'chunks'}
            if name in ['smoke/result.json', 'training/progress.json', 'training/result.json']: obj = {k: v for k, v in obj.items() if k != 'history'}
            out[name] = obj
    report = root / 'REPORT.md'
    if report.exists(): out['report_markdown'] = report.read_text()
    return out


@app.local_entrypoint()
def main(stage: str = 'status'):
    if stage == 'prepare': result = prepare.remote(); result = {k: v for k, v in result.items() if k != 'chunks'}
    elif stage == 'smoke': prepare.remote(); result = training_stage.remote('smoke')
    elif stage == 'run': result = orchestrate.remote()
    elif stage == 'status': result = inspect_run.remote()
    else: raise ValueError(stage)
    # This deliberately downloads metadata only, never checkpoints or trajectories.
    (LOCAL / f'{stage}_metadata.json').write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2))
