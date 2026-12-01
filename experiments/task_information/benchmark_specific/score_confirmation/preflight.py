"""Identity-only audit for prospective score-based selection; no outcomes fitted."""
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import modal

HERE = Path(__file__).resolve().parent
app = modal.App('cs467-score-confirmation-preflight')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
scaled = modal.Volume.from_name('cs467-scaled-value-20261022')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('numpy==1.26.4', 'pandas==2.2.3', 'pyarrow==19.0.1', 'scikit-learn==1.6.1'))
if modal.is_local():
    image = image.add_local_file(HERE.parents[3] / 'experiments/task_information/information_channels/history_hashes.json', '/root/history_hashes.json')
DEST = '/runs/cs467-score-confirmation-20261128-v1'


@app.function(image=image, cpu=4, memory=16384, timeout=1800,
              volumes={'/runs': data, '/scaled': scaled}, max_containers=1, scaledown_window=5)
def audit():
    from collections import Counter
    import numpy as np
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer

    def sha(path):
        with Path(path).open('rb') as f:
            return hashlib.file_digest(f, 'sha256').hexdigest()

    def canon(s):
        return re.sub(r'\s+', '', unicodedata.normalize('NFKC', s)).casefold()

    def norm(s):
        return ' '.join(re.sub(r'[^\w\s=+*/^<>≤≥≠-]', ' ', unicodedata.normalize('NFKC', s).casefold()).split())

    dest = Path(DEST)
    dest.mkdir(exist_ok=True)
    blocked = set(json.loads(Path('/root/history_hashes.json').read_text())['stem_sha256'])
    texts, sources = {}, {}
    wanted = {'records.jsonl', 'reserve.jsonl', 'questions.jsonl', 'train.jsonl',
              'dev.jsonl', 'test.jsonl', 'manifest.jsonl'}
    files = [p for p in Path('/runs').glob('cs467-*/**/*.jsonl')
             if p.name in wanted and dest not in p.parents]
    files += list(Path('/scaled').rglob('records.jsonl'))
    for path in sorted(set(files)):
        sources[str(path)] = sha(path)
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue
                for obj in [row, row.get('official', {}), row.get('record', {}), row.get('task', {})]:
                    if not isinstance(obj, dict):
                        continue
                    for key in ['question', 'stem', 'problem', 'raw_question']:
                        text = obj.get(key)
                        if isinstance(text, str) and text:
                            digest = hashlib.sha256(canon(text).encode()).hexdigest()
                            blocked.add(digest)
                            texts[digest] = text
    official = Path('/runs/cs467-official-coverage-20261107-v1')
    parquet = next((official / 'source_cache').rglob('test-00000-of-00001.parquet'))
    assert sha(parquet) == json.loads((official / 'manifest.json').read_text())['source_sha256']['test']
    rows = pd.read_parquet(parquet).to_dict('records')
    exact_clean, counts, seen = [], Counter(), set()
    for row in rows:
        digest = hashlib.sha256(canon(row['question']).encode()).hexdigest()
        if digest in blocked or digest in seen:
            continue
        seen.add(digest)
        row['options'] = list(row['options'])
        for key in ['question_id', 'answer_index']:
            row[key] = int(row[key])
        exact_clean.append(row)
        counts[row['category']] += 1
    reference_texts = [norm(s) for s in texts.values()]
    candidate_texts = [norm(r['question']) for r in exact_clean]
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=2,
                                dtype=np.float32, sublinear_tf=True)
    vectors = vectorizer.fit_transform(reference_texts + candidate_texts)
    reference = vectors[:len(reference_texts)]
    nearest = []
    for start in range(0, len(candidate_texts), 128):
        scores = vectors[len(reference_texts)+start:len(reference_texts)+start+128] @ reference.T
        nearest.extend(scores.max(axis=1).toarray().ravel().tolist())
    clean = [r for r, similarity in zip(exact_clean, nearest) if similarity < .80]
    (dest / 'eligible_pool.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in clean))
    # Full external benchmark is audited, never pruned to improve its score.
    from urllib.request import urlopen
    import io
    gpqa_url = 'https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv'
    csv_bytes = urlopen(gpqa_url, timeout=90).read()
    (dest / 'gpqa_diamond.csv').write_bytes(csv_bytes)
    gpqa = pd.read_csv(io.BytesIO(csv_bytes)).to_dict('records')
    assert len(gpqa) == 198
    gpqa_vectors = vectorizer.transform([norm(r['Question']) for r in gpqa])
    gpqa_nearest = (gpqa_vectors @ reference.T).max(axis=1).toarray().ravel()
    gpqa_exact = [hashlib.sha256(canon(r['Question']).encode()).hexdigest() in blocked for r in gpqa]
    (dest / 'history_stems.jsonl').write_text(''.join(json.dumps({'sha256':k,'stem':v})+'\n' for k,v in texts.items()))
    source = Path('/runs/cs467-general-task-prediction-20261119-v1/execution')
    fit_rows = [json.loads(line) for line in (source / 'records.jsonl').open()]
    result = dict(scope='Identity/lexical preflight only; no target solver outcomes, fitting or selection.',
                  exact_clean_counts=dict(counts), lexical_clean_counts=dict(Counter(r['category'] for r in clean)),
                  history_hashes=len(blocked), history_texts=len(texts), source_sha256=sources,
                  eligible_pool_sha256=sha(dest/'eligible_pool.jsonl'), official_dataset_sha256=sha(parquet),
                  lexical_rule='Reject char 3–5 gram cosine >= .80 against recoverable historical stems before sampling; not a semantic non-overlap guarantee.',
                  catalog_fields=sorted(fit_rows[0]), catalog_payload_fields=sorted(fit_rows[0].get('payload', {})),
                  fit_counts=dict(Counter(r['role'] for r in fit_rows)),
                  fit_subjects={role:dict(Counter(r['group'] for r in fit_rows if r['role']==role)) for role in ['train','dev']},
                  gpqa=dict(url=gpqa_url, sha256=sha(dest/'gpqa_diamond.csv'), n=len(gpqa),
                            exact_historical_overlap=sum(gpqa_exact), lexical_ge_080=int((gpqa_nearest>=.8).sum()),
                            maximum_lexical_similarity=float(gpqa_nearest.max()), fields=sorted(gpqa[0]),
                            domains=dict(Counter(str(r.get('High-level domain')) for r in gpqa))))
    (dest / 'preflight.json').write_text(json.dumps(result, indent=2) + '\n')
    data.commit()
    return result


@app.local_entrypoint()
def main():
    result = audit.remote()
    (HERE / 'preflight.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'}, indent=2))
