"""Screen exact-clean Marin stems for textual overlap, without using outcome labels."""
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from audit import BASE, DATASET, FIELDS, REVISION, canonical


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def normalized(text, delex=False):
    text = unicodedata.normalize('NFKC', text).casefold()
    text = text.replace('−', '-').replace('×', '*').replace('÷', '/')
    text = re.sub(r'\\(?:left|right|displaystyle|textstyle)\b', ' ', text)
    if delex:
        text = re.sub(r'(?<!\w)[0-9]+(?:[.,][0-9]+)?', ' <num> ', text)
    text = re.sub(r'[^\w\s=+*/^<>≤≥≠-]', ' ', text)
    return ' '.join(text.split())


def source_text(row):
    return (row.get('official', {}).get('question') or row.get('stem') or
            row.get('problem') or row.get('prompt'))


def protected_catalog(manifest, protocol):
    expected = {(r['suite'], r['index']): r['canonical_task_id'] for r in manifest['queries']}
    assert len(expected) == len(manifest['queries'])
    catalog, checked = {}, set()
    for spec in protocol['evaluation_suites']:
        path = Path(spec['source_run']) / 'records.jsonl'
        assert digest(path) == manifest['source_sha256'][str(path)], str(path)
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if spec['role'] != 'all' and row['role'] != spec['role']:
                    continue
                if 'benchmark' in spec and row.get('benchmark') != spec['benchmark']:
                    continue
                key = spec['id'], row['index']
                if key not in expected:
                    continue
                text = source_text(row)
                assert canonical(text) == expected[key], key
                assert key not in checked, key
                checked.add(key)
                catalog[expected[key]] = text
    assert checked == expected.keys(), 'Protection catalog could not be reconstructed'
    return catalog


def marin_catalog(identity, protected):
    assert identity['revision'] == REVISION and identity['dataset'] == DATASET
    by_suite, replicas = {}, {}
    for suite, (stem, native) in FIELDS.items():
        checked = identity['coverage'][suite]
        assert checked['seven_way_native_id_inconsistencies'] == 0
        assert checked['seven_way_tasks'] == checked['union_tasks']
        model, info = min(checked['per_model'].items())
        path = info['path']
        replicas[suite] = {'model': model, 'path': path, 'source_sha256': info['source_sha256']}
        test_hash, texts, seen = hashlib.sha256(), {}, set()
        with urlopen(f'{BASE}/datasets/{DATASET}/resolve/{REVISION}/{quote(path)}', timeout=90) as stream:
            for line in stream:
                test_hash.update(line)
                doc = json.loads(line)['doc']
                cid = canonical(doc[stem])
                assert cid not in seen and doc[native] is not None
                seen.add(cid)
                if cid not in protected:
                    texts[cid] = doc[stem]
        assert test_hash.hexdigest() == info['source_sha256']
        assert len(seen) == checked['seven_way_tasks']
        assert len(texts) == checked['seven_way_after_exact_exclusion_upper_bound']
        by_suite[suite] = texts
    return by_suite, replicas


def compare(protected, by_suite):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    pids = sorted(protected)
    items = [(suite, cid, text) for suite, tasks in sorted(by_suite.items()) for cid, text in sorted(tasks.items())]
    norms = [normalized(protected[k]) for k in pids]
    literal_map, template_map = {}, {}
    for i, k in enumerate(pids):
        if norms[i]:
            literal_map[norms[i]] = k
        template = normalized(protected[k], delex=True)
        # A value-free template must contain real context, not just numbers/operators.
        if '<num>' in template and len(re.findall(r'[^\W\d_]+', template.replace('<num>', ''))) >= 8:
            template_map[template] = k
    marin_norms = [normalized(t) for _, _, t in items]
    tfidf = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), dtype=np.float32, sublinear_tf=True)
    all_vectors = tfidf.fit_transform(norms + marin_norms)
    sim = (all_vectors[len(pids):] @ all_vectors[:len(pids)].T).toarray()
    nearest = sim.argmax(axis=1)
    counts = {suite: Counter(exact_clean=len(tasks)) for suite, tasks in by_suite.items()}
    review = []
    for i, (suite, cid, text) in enumerate(items):
        literal = literal_map.get(marin_norms[i])
        template = template_map.get(normalized(text, delex=True))
        similarity = float(sim[i, nearest[i]])
        flags = {'punctuation_equivalent': bool(literal), 'numeric_template_equivalent': bool(template),
                 'tfidf_cosine_ge_0_80': similarity >= .80, 'tfidf_cosine_ge_0_90': similarity >= .90}
        quarantine = any(flags.values())
        counts[suite].update({k: int(v) for k, v in flags.items()})
        counts[suite]['union_quarantine'] += int(quarantine)
        counts[suite]['not_flagged_upper_bound'] += int(not quarantine)
        if quarantine:
            review.append({'suite': suite, 'canonical_task_id': cid, 'flags': flags,
                           'best_protected_id': pids[nearest[i]], 'tfidf_cosine': similarity,
                           'punctuation_match_id': literal, 'numeric_template_match_id': template})
    return {s: dict(c) for s, c in counts.items()}, review


def run(identity_path, protected_path, protocol_path):
    identity = json.loads(identity_path.read_text())
    manifest_hash = digest(protected_path)
    assert manifest_hash == identity['protected_manifest_sha256']
    manifest = json.loads(protected_path.read_text())
    # The current protocol supplies path/filter hints only. Every reconstructed suite/index/stem
    # must match the historical manifest, and each underlying data file must match its old hash.
    protected = protected_catalog(manifest, json.loads(protocol_path.read_text()))
    assert len(protected) == identity['protected_unique_tasks']
    by_suite, replicas = marin_catalog(identity, protected)
    counts, review = compare(protected, by_suite)
    result = {'dataset': DATASET, 'revision': REVISION, 'protected_unique_tasks': len(protected),
              'protected_manifest_sha256': manifest_hash, 'identity_audit_sha256': digest(identity_path),
              'path_hint_protocol_sha256': digest(protocol_path),
              'historical_protocol_sha256': manifest['protocol_sha256'],
              'near_audit_code_sha256': digest(Path(__file__)), 'checked_replicas': replicas,
              'rule': 'Union of punctuation-equivalence, numeric templates with >=8 words, and character 3–5 gram TF-IDF cosine >=0.80. 0.90 shown for sensitivity.',
              'limits': 'Lexical-only screening of existing protected catalog. Flags can be false positives; unflagged tasks are not certified. No fit, export of private instances, scorer use, or outcome extraction.',
              'coverage': counts}
    return result, review
