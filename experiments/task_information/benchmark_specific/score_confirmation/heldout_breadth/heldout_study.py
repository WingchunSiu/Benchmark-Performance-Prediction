"""Prospective evaluation with fixed source heads and unchanged upstream scorers."""
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
import re
import sys
import time
import unicodedata
from unittest.mock import patch
from urllib.request import urlopen

import numpy as np

from alignment_core import predictor_text
from core import read, rows, sha, write

HERE = Path(__file__).resolve().parent
ROOT = Path('/eval/heldout')
KNOWLEDGE = Path('/runs/cs467-score-confirmation-20261128-v1')
CODE = Path('/work/nonagentic_code')
P = read(HERE / 'protocol.json')
SEED = P['solver']['seed']
SUITES = tuple(P['suites'])


def digest(data):
    return hashlib.sha256(data).hexdigest()


def download(url, expected=None):
    with urlopen(url, timeout=120) as response:
        data = response.read()
    if expected is not None:
        assert digest(data) == expected, url
    return data


def raw_url(suite, path):
    cfg = P['suites'][suite]
    return f"https://raw.githubusercontent.com/{cfg['repo']}/{cfg['revision']}/{path}"


def save_rows(path, items):
    path.write_text(''.join(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n' for item in items))


def register_files():
    files = {}
    for suite, names in {
        'drop': ['common.py', 'drop_eval.py', 'types.py'],
        'ifstruct': ['__init__.py', 'client.py', 'dataset.py', 'eval.py', 'validator.py'],
    }.items():
        base = ROOT / 'vendor' / ('simple_evals' if suite == 'drop' else 'ifstruct')
        base.mkdir(parents=True, exist_ok=True)
        for name in names:
            source = name if suite == 'drop' else f'ifstruct/{name}'
            path = base / name
            path.write_bytes(download(raw_url(suite, source)))
            files[str(path.relative_to(ROOT))] = sha(path)
    sources = read(HERE.parent / 'code_transfer/official_sources.json')['evalplus']
    assert sources['revision'] == P['suites']['humaneval_plus']['revision']
    import evalplus
    import importlib.metadata

    assert importlib.metadata.version('evalplus') == '0.3.1'
    package_root = Path(evalplus.__file__).resolve().parent.parent
    for name in [*sources['files'], 'evalplus/data/humaneval.py', 'evalplus/provider/vllm.py']:
        source = download(raw_url('humaneval_plus', name), sources['files'].get(name))
        assert (package_root / name).read_bytes().replace(b'\r\n', b'\n') == source.replace(b'\r\n', b'\n'), name
    return files


def drop_evaluate(answer_texts=None):
    # Invoke the upstream prompt factory and scorer through its sampler interface.
    from simple_evals import common
    from simple_evals.drop_eval import DropEval
    from simple_evals.types import SamplerResponse

    class Sampler:
        def __init__(self):
            self.messages = []

        @staticmethod
        def _pack_message(content, role):
            return {'role': role, 'content': content}

        def __call__(self, messages):
            i = len(self.messages)
            self.messages.append(messages)
            return SamplerResponse('' if answer_texts is None else answer_texts[i], messages, {})

    def open_local(url, binary=True):
        return io.BytesIO((ROOT / url.rsplit('/', 1)[-1]).read_bytes())

    result_rows = []

    def serial(fn, cases):
        result_rows.extend(fn(x) for x in cases)
        return result_rows

    sampler = Sampler()
    with patch.object(common, 'url_to_fileobj', open_local), patch.object(common, 'map_with_progress', serial):
        study = DropEval(num_examples=P['suites']['drop']['items'])
        aggregate = study(sampler)
    return sampler.messages, study.test_samples, result_rows, aggregate


def canon(text):
    return digest(re.sub(r'\s+', '', unicodedata.normalize('NFKC', text)).casefold().encode())


def history_ids():
    checked = [KNOWLEDGE / 'history_stems.jsonl', CODE / 'membership.jsonl']
    known = set(read(Path('/root/protected_history_hashes.json'))['stem_sha256'])
    for path in checked:
        for row in rows(path):
            known.add(canon(row['stem']))
            known.update(row[k] for k in ('sha256', 'task_id') if k in row)
    for path in Path('/runs').glob('cs467-*/reserve.jsonl'):
        for row in rows(path):
            for key in ('stem', 'question', 'problem', 'normalized'):
                if isinstance(row.get(key), str):
                    known.add(canon(row[key]))
            known.update(row[k] for k in ('sha256', 'task_id', 'canonical_task_id') if k in row)
    return known


def unique_indices(meta, suite):
    first = {}
    for item in meta:
        if item['suite'] == suite and not item['protected_overlap']:
            first.setdefault(item['task_id'], item['index'])
    return np.array(list(first.values()))


def prepare(commit):
    from code_study import mbpp_render
    from evalplus.provider.utility import EOS
    from transformers import AutoTokenizer

    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / 'prepare.json').exists():
        return check()
    start = time.monotonic()
    files = register_files()
    sys.path.insert(0, str(ROOT / 'vendor'))
    from ifstruct.dataset import load_examples

    drop = P['suites']['drop']
    for split in ('train', 'dev'):
        name = f'drop_v0_{split}.jsonl.gz'
        (ROOT / name).write_bytes(download(f'https://openaipublic.blob.core.windows.net/simple-evals/{name}', drop[f'{split}_sha256']))
    drop_messages, drop_docs, _, _ = drop_evaluate()

    human = P['suites']['humaneval_plus']
    url = f"https://github.com/evalplus/humanevalplus_release/releases/download/{human['data_version']}/HumanEvalPlus.jsonl.gz"
    (ROOT / 'humaneval.jsonl').write_bytes(gzip.decompress(download(url, human['archive_sha256'])))
    human_docs = rows(ROOT / 'humaneval.jsonl')
    assert len(human_docs) == len({r['task_id'] for r in human_docs}) == human['items']

    (ROOT / 'ifstruct.jsonl').write_bytes(download(raw_url('ifstruct', 'data/test.jsonl'), P['suites']['ifstruct']['dataset_sha256']))
    structured = load_examples(ROOT / 'ifstruct.jsonl')
    by_type = defaultdict(list)
    for i, item in enumerate(structured):
        by_type[item.entity_type, item.output_format].append((digest(f'{SEED}/{item.seed}'.encode()), i))
    assert len(structured) == 2000 and len(by_type) == 48
    structured_ids = sorted(i for values in by_type.values() for _, i in sorted(values)[:8])
    (ROOT / 'ifstruct_indices.json').write_text(json.dumps(structured_ids))

    tok = AutoTokenizer.from_pretrained(P['solver']['model'], revision=P['solver']['revision'])
    protected = history_ids()
    prompts, meta = [], []

    def add(suite, native, stem, text, reader, stops=(), group=None):
        task_id = canon(stem)
        tokens = tok.encode(text, add_special_tokens=False)
        reader_tokens = tok.encode(reader, add_special_tokens=False)
        limit = P['suites'][suite]['max_new_tokens']
        assert len(tokens) + limit <= 32768 and len(reader_tokens) <= 32768
        assert reader_tokens[-1] == 13 and task_id
        i = len(prompts)
        prompts.append({'index': i, 'suite': suite, 'text': text, 'tokens': tokens, 'reader_tokens': reader_tokens,
                        'max_new_tokens': limit, 'stop': list(stops)})
        meta.append({'index': i, 'suite': suite, 'native_id': native, 'task_id': task_id,
                     'protected_overlap': task_id in protected, 'group': group or suite})

    def render(messages):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    for i, (messages, doc) in enumerate(zip(drop_messages, drop_docs, strict=True)):
        assert len(messages) == 1 and doc['context'] in messages[0]['content']
        add('drop', i, doc['context'], render(messages), predictor_text(messages=messages))
    for doc in human_docs:
        text, reader = mbpp_render(doc['prompt'], tok)
        assert doc['prompt'].strip() in reader and doc['prompt'].strip() in text
        add('humaneval_plus', doc['task_id'], doc['prompt'], text, predictor_text(text=reader), [*EOS, '\n```\n'])
    for index in structured_ids:
        item = structured[index]
        messages = [{'role': 'user', 'content': item.prompt}]
        add('ifstruct', item.seed, item.prompt, render(messages), predictor_text(messages=messages), group=item.output_format)

    counts = dict(Counter(x['suite'] for x in meta))
    assert counts == {s: P['suites'][s]['items'] for s in SUITES}
    # Identical contexts are one identity for overlap checks; official selected rows are retained.
    counts_clean = {s: sum(m['suite'] == s and not m['protected_overlap'] for m in meta) for s in SUITES}
    assert min(counts_clean.values()) > 64
    save_rows(ROOT / 'prompts.jsonl', prompts)
    save_rows(ROOT / 'metadata.jsonl', meta)
    support = {}
    for suite in SUITES:
        eligible = unique_indices(meta, suite)
        assert len(eligible) > 64
        for budget in (32, 64):
            rng = np.random.default_rng(SEED)
            support[f'{suite}_{budget}'] = np.stack([rng.choice(eligible, budget, replace=False) for _ in range(2000)])
    np.savez_compressed(ROOT / 'support_draws.npz', **support)
    tracked = ['drop_v0_train.jsonl.gz', 'drop_v0_dev.jsonl.gz', 'humaneval.jsonl', 'ifstruct.jsonl',
               'ifstruct_indices.json', 'prompts.jsonl', 'metadata.jsonl', 'support_draws.npz']
    output = {'started_before_generation': time.time(), 'counts': counts, 'query_counts': counts_clean,
              'exact_protected_overlaps': {s: counts[s] - counts_clean[s] for s in SUITES},
              'code_sha256': {n: sha(HERE / n) for n in ('heldout_study.py', 'run.py', 'protocol.json')},
              'artifacts_sha256': files | {n: sha(ROOT / n) for n in tracked}, 'seconds': time.monotonic() - start}
    write(ROOT / 'prepare.json', output)
    commit()
    return output


def check():
    manifest = read(ROOT / 'prepare.json')
    expected = dict(manifest['code_sha256'])
    for name in ('implementation_amendment.json', 'generation_amendment.json', 'grading_amendment.json'):
        amendment_path = HERE / name
        if amendment_path.exists():
            amendment = read(amendment_path)
            assert amendment['previous_study_sha256'] == expected['heldout_study.py']
            expected['heldout_study.py'] = amendment['revised_study_sha256']
    assert all(sha(HERE / n) == h for n, h in expected.items())
    assert all(sha(ROOT / n) == h for n, h in manifest['artifacts_sha256'].items())
    return manifest


def head_paths():
    knowledge = read(KNOWLEDGE / 'fit.json')
    code = read(CODE / 'fit_code.json')
    c_knowledge = knowledge['selections']['2183']['logistic']['nll']['config_value']
    c_code = code['choices']['pooled']['c']
    specs = {
        'knowledge': (KNOWLEDGE, knowledge, 'weights/2183/scaler.joblib', f'weights/2183/logistic_{c_knowledge}.joblib'),
        'code': (CODE, code, 'code_heads/scaler.joblib', f'code_heads/pooled_{c_code}.joblib'),
    }
    paths = {}
    for name, (path, fit, scaler, weights) in specs.items():
        expected = fit['weights_sha256']
        for file in (scaler, weights):
            assert sha(path / file) == expected[file]
        paths[name] = path / scaler, path / weights
    return paths


def predict(commit):
    import joblib
    import torch
    from transformers import AutoModel

    check()
    result_path = ROOT / 'predict.json'
    if result_path.exists():
        return read(result_path)
    start = time.monotonic()
    ps = rows(ROOT / 'prompts.jsonl')
    settings = P['solver']
    model = AutoModel.from_pretrained(settings['model'], revision=settings['revision'],
                                      torch_dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
    model.requires_grad_(False)

    def forward(batch):
        width = max(map(len, batch))
        ids = torch.full((len(batch), width), 151643, device='cuda', dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, tokens in enumerate(batch):
            ids[i, -len(tokens):] = torch.tensor(tokens, device='cuda')
            mask[i, -len(tokens):] = 1
        with torch.inference_mode():
            out = model(input_ids=ids, attention_mask=mask,
                        position_ids=(mask.cumsum(-1) - 1).clamp_min(0), use_cache=False)
        return out.last_hidden_state[:, -1].float().cpu().numpy()

    anchors = read(KNOWLEDGE / 'anchors.json')
    replay = forward([a['tokens'] for a in anchors])
    with np.load(KNOWLEDGE / 'source_arrays.npz') as source:
        ref = source['features'][[a['position'] for a in anchors]]
    cos = (replay * ref).sum(1) / np.sqrt((replay ** 2).sum(1) * (ref ** 2).sum(1))
    assert cos.min() > .995 and cos.mean() > .999

    features = np.empty((len(ps), 2048), dtype=np.float32)
    prefill_start = time.monotonic()
    order = sorted(range(len(ps)), key=lambda i: len(ps[i]['reader_tokens']))
    for offset in range(0, len(order), 8):
        indices = order[offset:offset + 8]
        features[indices] = forward([ps[i]['reader_tokens'] for i in indices])
    prefill_seconds = time.monotonic() - prefill_start
    assert np.isfinite(features).all()
    np.save(ROOT / 'features.npy', features)
    covariates = np.array([[0., np.log2(item['max_new_tokens']) / 13, 0.] for item in ps], dtype=np.float32)
    heads = {}
    paths = head_paths()
    for name, (scaler_path, head_path) in paths.items():
        scaled = joblib.load(scaler_path).transform(features).astype(np.float32)
        x = np.column_stack((scaled, covariates))
        head = joblib.load(head_path)
        assert x.shape[1] == head.n_features_in_ == 2051, (name, x.shape, head.n_features_in_)
        heads[name] = head.predict_proba(x)[:, 1]
    routing = np.array([P['suites'][item['suite']]['head'] == 'code' for item in ps])
    source_knowledge = read(KNOWLEDGE / 'fit.json')['source_rates']['2183']['overall']
    old_code_meta = read(CODE / 'metadata.json')
    old_code_labels = read(CODE / 'support_labels.json')
    source_code = np.mean([old_code_labels[str(i)] for i, row in enumerate(old_code_meta) if row['role'] == 'train'])
    forecasts = {
        'routed_frozen': np.where(routing, heads['code'], heads['knowledge']),
        'knowledge_frozen': heads['knowledge'],
        'source_rate': np.where(routing, source_code, source_knowledge),
    }
    np.savez(ROOT / 'predictions.npz', **forecasts)
    result = {'locked_at': time.time(), 'seconds': time.monotonic() - start, 'prefill_seconds': prefill_seconds,
              'prefill_tokens': sum(len(item['reader_tokens']) for item in ps), 'prefills': len(ps),
              'anchor_cosines': cos.tolist(), 'weights_sha256': {str(path): sha(path) for pair in paths.values() for path in pair},
              'predictions_sha256': sha(ROOT / 'predictions.npz'), 'features_sha256': sha(ROOT / 'features.npy'),
              'implementation_amendment_sha256': sha(HERE / 'implementation_amendment.json'),
              'target_answers_before_lock': 0}
    assert not list(ROOT.glob('*_answers.jsonl'))
    write(result_path, result)
    commit()
    return result


def generate(commit):
    from vllm import LLM, SamplingParams

    check()
    lock = read(ROOT / 'predict.json')
    assert lock['predictions_sha256'] == sha(ROOT / 'predictions.npz')
    result_path = ROOT / 'generate.json'
    if result_path.exists():
        return read(result_path)
    settings = P['solver']
    ps = rows(ROOT / 'prompts.jsonl')
    started = time.time()
    assert started >= lock['locked_at']
    model = LLM(model=settings['model'], revision=settings['revision'], dtype=settings['dtype'],
                max_model_len=32768, gpu_memory_utilization=.86, max_num_seqs=96,
                max_num_batched_tokens=32768, enable_prefix_caching=True, seed=SEED)
    series = {}
    for suite in SUITES:
        batch = [p for p in ps if p['suite'] == suite]
        filename = ROOT / f'{suite}_answers.jsonl'
        log_path = ROOT / f'{suite}_generation.json'
        if log_path.exists():
            recorded = read(log_path)
            assert recorded['sha256'] == sha(filename)
            series[suite] = recorded
            continue
        params = [SamplingParams(temperature=settings['temperature'], top_p=1, max_tokens=p['max_new_tokens'],
                                 stop=p['stop'], seed=SEED) for p in batch]
        start = time.monotonic()
        outs = model.generate([{'prompt_token_ids': p['tokens']} for p in batch], params, use_tqdm=False)
        answers = []
        for p, output in zip(batch, outs, strict=True):
            assert output.prompt_token_ids == p['tokens'] and len(output.outputs) == 1
            response = output.outputs[0]
            answers.append({'index': p['index'], 'text': response.text, 'generated_tokens': len(response.token_ids),
                            'finish_reason': response.finish_reason})
        save_rows(filename, answers)
        series[suite] = {'sha256': sha(filename), 'n': len(answers), 'seconds': time.monotonic() - start,
                         'tokens': sum(r['generated_tokens'] for r in answers),
                         'finish_reasons': dict(Counter(r['finish_reason'] for r in answers))}
        write(log_path, series[suite])
        commit()
        print(f'{suite} generated {series[suite]["n"]} answers ({series[suite]["tokens"]} tokens)', flush=True)
    result = {'started_at': started, 'by_suite': series, 'seconds': sum(item['seconds'] for item in series.values())}
    write(result_path, result)
    commit()
    return result


def grade(commit):
    import subprocess
    from evalplus.data import get_human_eval_plus
    from evalplus.sanitize import sanitize

    check()
    gen = read(ROOT / 'generate.json')
    assert read(ROOT / 'predict.json')['locked_at'] < gen['started_at']
    result_path = ROOT / 'grade.json'
    if result_path.exists():
        return read(result_path)
    start = time.monotonic()
    meta = rows(ROOT / 'metadata.jsonl')
    prompts = rows(ROOT / 'prompts.jsonl')
    sys.path.insert(0, str(ROOT / 'vendor'))
    from ifstruct import eval as ifs
    from ifstruct.client import CompletionResult
    from ifstruct.dataset import load_examples

    y = np.full(len(meta), -1, dtype=np.int32)
    scores = {}
    diagnostics = {}

    def get_answers(suite):
        path = ROOT / f'{suite}_answers.jsonl'
        assert sha(path) == gen['by_suite'][suite]['sha256']
        result = rows(path)
        assert [r['index'] for r in result] == [m['index'] for m in meta if m['suite'] == suite]
        return result

    answers = get_answers('drop')
    from simple_evals.common import ANSWER_PATTERN

    messages, drop_docs, drop_rows, drop = drop_evaluate([r['text'] for r in answers])
    for answer, message, doc, result in zip(answers, messages, drop_docs, drop_rows, strict=True):
        i = answer['index']
        assert message[0]['content'] in prompts[i]['text']
        y[i] = int(result.score)
        first_reference = doc['ref_text'].split('|', 1)[0].strip()
        numeric = bool(re.fullmatch(r'[+-]?[\d,.]+%?', first_reference))
        diagnostics[str(i)] = {'group': 'numeric' if numeric else 'text',
                               'status': 'answer_line' if re.search(ANSWER_PATTERN, answer['text']) else 'missing_answer_line'}
    scores['drop'] = {'binary_score': float(drop.score), 'exact_match': float(drop.metrics['em_score']),
                      'f1': float(drop.metrics['f1_score'])}
    assert abs(scores['drop']['binary_score'] - y[[r['index'] for r in answers]].mean()) < 1e-12

    structured = load_examples(ROOT / 'ifstruct.jsonl')
    answers = get_answers('ifstruct')
    results = []
    for answer, i in zip(answers, read(ROOT / 'ifstruct_indices.json'), strict=True):
        item = structured[i]
        assert item.seed == meta[answer['index']]['native_id'] and item.prompt in prompts[answer['index']]['text']
        with patch.object(ifs, 'chat_completion', return_value=CompletionResult(answer['text'], 0.)):
            result = ifs.run_one(item, model=P['solver']['model'], base_url='', api_key='',
                                 max_tokens=P['suites']['ifstruct']['max_new_tokens'], temperature=P['solver']['temperature'])
        y[answer['index']] = int(result.passed)
        errors = [error.split(':', 1)[0][:80] for error in result.errors]
        diagnostics[str(answer['index'])] = {'group': item.output_format, 'status': errors[0] if errors else 'no_errors',
                                             'errors': errors[:5]}
        results.append(result)
    scores['ifstruct'] = ifs.build_summary(results)
    assert scores['ifstruct']['pass_rate'] == y[[r['index'] for r in answers]].mean()

    answers = get_answers('humaneval_plus')
    problems = get_human_eval_plus(version=P['suites']['humaneval_plus']['data_version'])
    samples = []
    for answer in answers:
        name = meta[answer['index']]['native_id']
        solution = sanitize(answer['text'].replace('\t', '    '), entrypoint=problems[name]['entry_point'])
        samples.append({'task_id': name, 'solution': solution})
    assert {s['task_id'] for s in samples} == set(problems)
    samples_path = ROOT / 'humaneval_samples.jsonl'
    human_path = ROOT / 'humaneval_samples_eval_results.json'
    log_path = ROOT / 'humaneval_grade.log'
    if human_path.exists():
        assert rows(samples_path) == samples
    else:
        save_rows(samples_path, samples)
        with log_path.open('w') as log:
            subprocess.run([sys.executable, '-m', 'evalplus.evaluate', '--dataset', 'humaneval', '--samples', str(samples_path),
                            '--parallel', '4', '--version', P['suites']['humaneval_plus']['data_version']],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    human = read(human_path)
    base_labels = []
    for answer in answers:
        row, = human['eval'][meta[answer['index']]['native_id']]
        y[answer['index']] = int(row['base_status'] == row['plus_status'] == 'pass')
        base_labels.append(row['base_status'] == 'pass')
        diagnostics[str(answer['index'])] = {'group': 'python', 'status': f'{row["base_status"]}/{row["plus_status"]}'}
    scores['humaneval_plus'] = {'pass_at_1': float(y[[r['index'] for r in answers]].mean()),
                               'base_pass_at_1': float(np.mean(base_labels))}
    log_text = re.sub(r'\x1b\[[0-9;]*m', '', log_path.read_text())
    for tag, key in [('humaneval (base tests)', 'base_pass_at_1'), ('humaneval+ (base + extra tests)', 'pass_at_1')]:
        observed, = re.findall(re.escape(tag) + r'\s*pass@1:\s*([0-9.]+)', log_text)
        assert observed == f'{scores["humaneval_plus"][key]:.3f}'
    assert np.isin(y, [0, 1]).all()
    assert len(diagnostics) == len(y)
    write(ROOT / 'item_diagnostics.json', diagnostics)
    np.save(ROOT / 'outcomes.npy', y)
    result = {'official_scores': scores, 'labels_sha256': sha(ROOT / 'outcomes.npy'),
              'item_diagnostics_sha256': sha(ROOT / 'item_diagnostics.json'), 'seconds': time.monotonic() - start,
              'evalplus_output_sha256': sha(human_path), 'evalplus_log_sha256': sha(log_path)}
    write(result_path, result)
    commit()
    return result


def evaluate(commit):
    from sklearn.metrics import roc_auc_score
    from core import score_metrics

    start = time.monotonic()
    manifest = check()
    locked = read(ROOT / 'predict.json')
    assert all(sha(Path(p)) == h for p, h in locked['weights_sha256'].items())
    assert locked['locked_at'] < read(ROOT / 'generate.json')['started_at']
    assert sha(ROOT / 'predictions.npz') == locked['predictions_sha256']
    grade_result = read(ROOT / 'grade.json')
    assert sha(ROOT / 'outcomes.npy') == grade_result['labels_sha256']
    assert sha(ROOT / 'item_diagnostics.json') == grade_result['item_diagnostics_sha256']
    diagnostics = read(ROOT / 'item_diagnostics.json')
    labels = np.load(ROOT / 'outcomes.npy')
    meta = rows(ROOT / 'metadata.jsonl')
    predictions = dict(np.load(ROOT / 'predictions.npz'))
    draws = dict(np.load(ROOT / 'support_draws.npz'))
    results, evaluated_draws = {}, {}
    for suite in SUITES:
        results[suite] = {'full': {}, 'new_identities': {}, 'few_label': {}, 'item_analysis': {}}
        ii = np.flatnonzero([m['suite'] == suite for m in meta])
        eligible = np.array([i for i in ii if not meta[i]['protected_overlap']])
        for panel, subset in [('full', ii), ('new_identities', eligible)]:
            yy = labels[subset]
            groups = np.array([meta[i]['group'] for i in subset])
            for name, p in predictions.items():
                r = score_metrics(yy, p[subset], groups)
                r['auroc'] = float(roc_auc_score(yy, p[subset])) if len(np.unique(yy)) == 2 else None
                results[suite][panel][name] = r
        p = predictions['routed_frozen']
        diagnostics_subset = {i: diagnostics[str(i)] for i in eligible}
        primary_cases = sorted((i for i in eligible if labels[i] == 0), key=lambda i: -p[i])[:8]
        by_failure = {}
        for name in sorted({d['status'] for d in diagnostics_subset.values()}):
            ix = [i for i, d in diagnostics_subset.items() if d['status'] == name]
            by_failure[name] = {'n': len(ix), 'actual': float(labels[ix].mean()), 'predicted': float(p[ix].mean())}
        by_type = {}
        for name in sorted({d['group'] for d in diagnostics_subset.values()}):
            ix = [i for i, d in diagnostics_subset.items() if d['group'] == name]
            by_type[name] = {'n': len(ix), 'actual': float(labels[ix].mean()), 'predicted': float(p[ix].mean())}
        results[suite]['item_analysis'] = {'by_type': by_type, 'by_status': by_failure, 'top_overestimates': [
            {'native_id': meta[i]['native_id'], 'predicted': float(p[i]), **diagnostics_subset[i]} for i in primary_cases]}
        eligible = unique_indices(meta, suite)
        for budget in (32, 64):
            subset = draws[f'{suite}_{budget}']
            assert set(subset.ravel()) <= set(eligible)
            residual = labels[subset] - p[subset]
            observed = (labels[eligible].sum() - labels[subset].sum(axis=1)) / (len(eligible) - budget)
            frozen_mean = (p[eligible].sum() - p[subset].sum(axis=1)) / (len(eligible) - budget)
            adjusted = np.clip(frozen_mean + residual.mean(axis=1), 0., 1.)
            sample_rate = labels[subset].mean(axis=1)
            errors = {name: 100 * np.abs(estimate - observed) for name, estimate in
                      [('direct_sample', sample_rate), ('prefill_adjusted', adjusted), ('frozen', frozen_mean)]}
            delta = errors['prefill_adjusted'] - errors['direct_sample']
            evaluated_draws[suite, budget] = errors
            results[suite]['few_label'][str(budget)] = {
                'mean_error_pp': {name: float(v.mean()) for name, v in errors.items()},
                'paired_delta_p10_p90_pp': np.quantile(delta, [.1, .9]).tolist(),
                'win_fraction': float(np.mean(delta < 0)), 'target_draws': len(delta), 'remaining': len(eligible) - budget,
            }
    macros = {name: float(np.mean([results[s]['new_identities'][name]['score_error_pp'] for s in SUITES]))
              for name in predictions}
    budget_macros = {str(b): {name: float(np.mean([evaluated_draws[s, b][name].mean() for s in SUITES]))
                             for name in ('direct_sample', 'prefill_adjusted', 'frozen')} for b in (32, 64)}
    old = read(Path('/work/joint_suite/evaluate.json'))
    old_name = 'historical_lr_nll_pooled_logistic'
    assert old_name in old['metrics']
    result = {'counts': manifest['counts'], 'query_counts': manifest['query_counts'], 'suites': results,
              'new_macro_mae_pp': macros, 'support_macro_mae_pp': budget_macros,
              'official_scores': grade_result['official_scores'],
              'historical_routed_reference': {'metrics': old['metrics'][old_name],
                                              'primary_mae_pp': old['summary']['primary_mae_pp'][old_name]},
              'seconds': time.monotonic() - start}
    write(ROOT / 'evaluate.json', result)
    commit()
    return result
