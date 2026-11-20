"""Availability only: return aggregate counts, never raw questions or answers."""
import json
from pathlib import Path
import modal

app = modal.App('cs467-information-audit-20261113')
data = modal.Volume.from_name('cs467-public-outcomes-20261023')
cache = modal.Volume.from_name('cs467-self-success-cache')
scaled = modal.Volume.from_name('cs467-scaled-value-20261022')
image = modal.Image.debian_slim(python_version='3.11').pip_install('pandas==2.2.3', 'pyarrow==19.0.1')
image = image.add_local_file(Path(__file__).parent/'history_hashes.json', '/root/history_hashes.json')

@app.function(image=image, volumes={'/runs': data, '/cache':cache, '/scaled':scaled}, timeout=600)
def audit():
    import hashlib, re, unicodedata
    import pandas as pd
    from collections import Counter
    def canon(x):
        return re.sub(r'\s+', '', unicodedata.normalize('NFKC', x)).casefold()
    base = Path('/runs/cs467-official-coverage-20261107-v1')
    p = list((base / 'source_cache').rglob('test-00000-of-00001.parquet'))[0]
    candidates = pd.read_parquet(p).to_dict('records')
    targets = {canon(r['question']) for r in candidates}
    files = []
    for p in Path('/runs').glob('cs467-*/**/*.jsonl'):
        if p.name in ['records.jsonl', 'reserve.jsonl', 'questions.jsonl', 'train.jsonl', 'dev.jsonl', 'test.jsonl', 'manifest.jsonl']:
            files.append(p)
    files += list(Path('/scaled').rglob('records.jsonl'))
    reserved = set(); sources = {}; schemas = {}
    for p in sorted(files):
        h = hashlib.sha256(); n = 0; matches = 0
        for line in p.open():
            h.update(line.encode()); r = json.loads(line); n += 1
            if not isinstance(r, dict): continue
            if n == 1: schemas[str(p)] = sorted(r)
            for o in [r, r.get('official', {}), r.get('record', {}), r.get('task', {})]:
                if not isinstance(o, dict): continue
                for key in ['question', 'stem', 'problem', 'raw_question']:
                    s = o.get(key)
                    if isinstance(s, str) and s:
                        z = canon(s); reserved.add(z); matches += int(z in targets)
        sources[str(p)] = {'sha256':h.hexdigest(), 'rows':n, 'matching_fields':matches}
    blocked_hashes = set(json.loads(Path('/root/history_hashes.json').read_text())['stem_sha256'])
    blocked_hashes |= {hashlib.sha256(s.encode()).hexdigest() for s in reserved}
    counts = {}
    for cat in sorted(set(r['category'] for r in candidates)):
        rr = [r for r in candidates if r['category'] == cat]
        counts[cat] = {'total':len(rr), 'unreserved':sum(hashlib.sha256(canon(r['question']).encode()).hexdigest() not in blocked_hashes for r in rr)}
    return {'availability': counts, 'reservation_sources': sources, 'schemas':schemas,
            'cache_top_level': [str(p) for p in Path('/cache').iterdir()],
            'cache_result_files': [{'path':str(p),'bytes':p.stat().st_size} for p in Path('/cache/results').rglob('*') if p.is_file()],
            'cache_manifest_candidates': [str(p) for p in Path('/cache').rglob('records.jsonl') if '/hf/' not in str(p)] + [str(p) for p in Path('/cache').rglob('manifest.json') if '/hf/' not in str(p)],
            'other_manifest_candidates': [str(p) for p in Path('/runs').glob('cs467-*/*.jsonl') if p not in files],
            'no_labels_read':True}

@app.local_entrypoint()
def main():
    v = audit.remote()
    (Path(__file__).parent / 'availability.json').write_text(json.dumps(v, indent=2)+'\n')
    print(json.dumps({'availability':v['availability'], 'files':len(v['reservation_sources']),
                      'other_manifest_candidates':v['other_manifest_candidates']}, indent=2))
