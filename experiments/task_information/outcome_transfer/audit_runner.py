"""Score-blind inventory of WILD for a cross-source outcome reader."""
import hashlib
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/outcome_transfer')
REVISION = 'fe90808058cbfe6748ce6d17f1af8e3bc087a681'
BASE = f'https://huggingface.co/datasets/kensho/WILD/resolve/{REVISION}'
FILES = {
    'items': ('items/train.parquet', '933a8d93701fbaddd33cc2a3c95bc8b85ed52d37697233e3439ca47e92f128f1'),
    'responses': ('responses/train.parquet', 'a05b82039576b994143f4fc2660dd2f2765099e0442315a18a84c3a945cd4aca'),
}
PROTECTED = Path('/runs/cs467-general-task-prediction-20261119-v1/design/data_manifest.json')
OUTPUT = Path('/runs/cs467-outcome-transfer-20261120-v1')
# These sources supply current protected evaluation tasks. Their whole source is
# excluded from consideration for archive pretraining, even if the item ID differs.
BLOCKED_SOURCES = {'mmlu_pro', 'ifeval', 'gsm8k', 'math', 'gsm_symbolic', 'aime'}
# Scope for the initial data check, not a selected training split. No code execution,
# specialized risk evaluations, or judge-dependent outcomes in the initial pool.
CANDIDATE_SOURCES = {'arc_challenge', 'arc_easy', 'bbh', 'bbeh', 'boolq', 'commonsense_qa',
                     'drop', 'hellaswag', 'mmlu', 'paws', 'piqa', 'race_h', 'squad', 'winogrande'}

app = modal.App('cs467-outcome-transfer-audit')
volume = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('pyarrow==20.0.0', 'numpy==2.2.6', 'scikit-learn==1.6.1')
         .env({'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'}))
if modal.is_local():
    image = (image.add_local_file(HERE.parent / 'paired_panel' / 'audit.py', '/root/outcome_transfer/audit.py')
             .add_local_file(HERE.parent / 'paired_panel' / 'near_audit.py', '/root/outcome_transfer/near_audit.py')
             .add_local_file(HERE.parent / 'full_task_history' / 'protocol.json', '/root/protected_protocol.json'))


def get_file(kind):
    name, checksum = FILES[kind]
    dst = OUTPUT / f'{kind}.parquet'
    candidate = dst if dst.exists() else dst.with_suffix('.part')
    if not dst.exists():
        with urlopen(f'{BASE}/{name}', timeout=90) as src, candidate.open('wb') as out:
            shutil.copyfileobj(src, out)
    with candidate.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != checksum:
            raise ValueError(f'Archive hash mismatch: {kind}')
    if candidate != dst:
        candidate.replace(dst)
    return dst


def text_views(question):
    """Keep full text; add conservative stem candidates for leakage detection only."""
    views = [question]
    pattern = r'(?i)\n\s*(?:answer choices\s*:|options\s*:|\(?A\s*[).:]\s+)'
    cut = re.split(pattern, question, maxsplit=1)[0].strip()
    if cut and cut != question:
        views.append(cut)
    prefix = re.compile(r'(?i)^\s*(?:question|problem)\s*:\s*')
    return set(views + [prefix.sub('', v) for v in views])


def screen_items(items, protected):
    from audit import canonical
    from near_audit import normalized
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    def template(text):
        out = normalized(text, delex=True)
        return out if '<num>' in out and len(re.findall(r'[^\W\d_]+', out.replace('<num>', ''))) >= 8 else None

    ptexts = list(protected.values())
    p_norms = [normalized(text) for text in ptexts]
    literal = set(p_norms) - {''}
    templates = {v for t in ptexts if (v := template(t))}
    vec = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), dtype=np.float32, sublinear_tf=True)
    p_vecs = vec.fit_transform(p_norms).T.tocsr()
    p_has = set(protected)
    by_source = defaultdict(Counter)
    bad, reviews = set(), []
    for start in range(0, len(items), 384):
        block = items[start:start + 384]
        views = [(i, q) for i, (_, _, question) in enumerate(block) for q in sorted(text_views(question))]
        norms = [normalized(v) for _, v in views]
        qv = vec.transform(norms)
        scores = (qv @ p_vecs).max(axis=1).toarray().ravel()
        # The vocabulary was fitted on the protected text only. Re-normalizing a
        # partial vocabulary can produce false positives; in an audit quarantine them.
        flags = defaultdict(set)
        for (i, question), norm, score in zip(views, norms, scores):
            if canonical(question) in p_has or norm in literal:
                flags[i].add('exact_or_normalized')
            if template(question) in templates:
                flags[i].add('numeric_template')
            if score >= .80:
                flags[i].add('protected_vocab_cosine_ge_0_80')
        for i, (task, item_id, question) in enumerate(block):
            count = by_source[task]
            count['items_screened'] += 1
            if not question.strip():
                flags[i].add('empty')
            if flags[i]:
                for flag in sorted(flags[i]):
                    count[flag] += 1
                count['quarantine'] += 1
                bad.add((task, item_id))
                reviews.append({'task': task, 'item_id': item_id, 'flags': sorted(flags[i])})
            else:
                count['unflagged'] += 1
    return by_source, bad, reviews


@app.function(image=image, volumes={'/runs': volume}, cpu=2, memory=8192, timeout=900,
              scaledown_window=5, retries=0)
def audit():
    import pyarrow.parquet as pq

    sys.path.insert(0, str(HERE))
    from near_audit import digest, protected_catalog

    volume.reload()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    hints = Path('/root/protected_protocol.json')
    protected = protected_catalog(json.loads(PROTECTED.read_text()), json.loads(hints.read_text()))
    print(f'Protected catalog verified: {len(protected)} tasks', flush=True)
    paths = {kind: get_file(kind) for kind in FILES}
    # Read only the columns needed for inventory. No scores or outputs are loaded.
    item_cols = ['task', 'subtask', 'item_id', 'question']
    response_cols = ['task', 'subtask', 'item_id', 'model']
    ip = pq.ParquetFile(paths['items'])
    rp = pq.ParquetFile(paths['responses'])
    by_task, fit_rows, metadata, prompt_stats = defaultdict(Counter), [], {}, defaultdict(Counter)
    for row in ip.read(columns=item_cols).to_pylist():
        task, subtask, key, question = (row[col] for col in item_cols)
        item = (task, subtask, key)
        if item in metadata:
            raise ValueError(f'Duplicate item row: {item}')
        metadata[item] = task
        by_task[task]['item_rows'] += 1
        if question is None or not isinstance(question, str):
            raise ValueError(f'Invalid question type: {item}')
        ps = prompt_stats[task]
        ps['characters'] += len(question)
        ps['empty'] += not question.strip()
        ps['has_role_markers'] += bool(re.search(r'(?im)^\s*(?:system|user|assistant)\s*:', question))
        ps['has_fenced_block'] += '```' in question
        if task in CANDIDATE_SOURCES:
            fit_rows.append((task, (subtask, key), question))
    print(f'Screening {len(fit_rows)} source-candidate tasks', flush=True)
    screen, blocked, reviews = screen_items(fit_rows, protected)
    print(f'Quarantined {len(blocked)} candidate tasks; counting score-blind coverage', flush=True)
    coverage, clean_coverage = defaultdict(Counter), defaultdict(Counter)
    orphan, all_models = Counter(), set()
    for batch in rp.iter_batches(batch_size=65536, columns=response_cols):
        fields = batch.to_pydict()
        for task, subtask, key, model in zip(*(fields[col] for col in response_cols)):
            coverage[task][model] += 1
            all_models.add(model)
            if (task, subtask, key) not in metadata:
                orphan[task] += 1
            elif task in CANDIDATE_SOURCES and (task, (subtask, key)) not in blocked:
                clean_coverage[task][model] += 1
    for task, values in sorted(by_task.items()):
        values.update(prompt_stats[task])
        values.update(screen[task])
        counts, clean = coverage[task], clean_coverage[task]
        values.update(response_rows=sum(counts.values()), model_names=len(counts),
                      orphan_observation_rows=orphan[task], unflagged_observation_rows=sum(clean.values()),
                      unflagged_model_names=len(clean))
    report = {'source': f'https://huggingface.co/datasets/kensho/WILD/tree/{REVISION}',
              'revision': REVISION, 'files': FILES, 'protected_items': len(protected),
              'protected_manifest_sha256': digest(PROTECTED), 'item_columns_read': item_cols,
              'response_columns_read': response_cols, 'item_count': ip.metadata.num_rows,
              'observation_count': rp.metadata.num_rows, 'model_names': sorted(all_models),
              'exact_core_model_names_present': sorted(all_models & {'Qwen/Qwen3-1.7B', 'Qwen/Qwen3-8B'}),
              'blocked_sources': sorted(BLOCKED_SOURCES), 'candidate_sources': sorted(CANDIDATE_SOURCES),
              'source_counts': dict(sorted(by_task.items())),
              'overlap_rule': 'Union of canonical/normalized match, numeric-template match, and protected-vocabulary character n-gram cosine >= .80. Screening is conservative, not a guarantee against semantic leakage.',
              'limits': 'An observation row is not necessarily an independent item or a certified official binary score. No outcomes, raw responses, or answers were read. Only item question text was checked; exact model-specific serialized prompts and scorer provenance still need verification. No training or split selection.'}
    (OUTPUT / 'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    (OUTPUT / 'quarantine.json').write_text(json.dumps(reviews, indent=2) + '\n')
    volume.commit()
    return report


@app.local_entrypoint()
def main():
    report = audit.remote()
    (HERE / 'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f"{report['item_count']:,} items; {report['observation_count']:,} observations; {len(report['model_names'])} model names")
    for source in report['candidate_sources']:
        counts = report['source_counts'][source]
        print(source, counts.get('unflagged', 0), counts['unflagged_observation_rows'])
