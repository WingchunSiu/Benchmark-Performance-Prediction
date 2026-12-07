"""Audit genuinely unused items without opening their solver outcomes."""
import hashlib
import json
from pathlib import Path
import modal

HERE=Path(__file__).resolve().parent
app=modal.App('cs467-moe-confirmation-preflight')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
scaled=modal.Volume.from_name('cs467-scaled-value-20261022')
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('numpy==1.26.4','pandas==2.2.3','scikit-learn==1.6.1'))
if modal.is_local():
    image=(image.add_local_file(HERE/'audit_protocol.json','/root/audit_protocol.json')
           .add_local_file(HERE.parents[4]/'experiments/task_information/information_channels/history_hashes.json',
                           '/root/protected_history_hashes.json'))


@app.function(image=image,cpu=4,memory=16384,timeout=1800,max_containers=1,scaledown_window=2,
              volumes={'/runs':data,'/scaled':scaled})
def audit():
    import io,re,time,unicodedata,zipfile
    from collections import Counter
    from urllib.request import urlopen
    import pandas as pd
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    p=json.loads(Path('/root/audit_protocol.json').read_text());root=Path(p['run']);parent=Path(p['parent'])
    root.mkdir(exist_ok=True)
    def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    def read(path): return json.loads(Path(path).read_text())
    def rows(path): return [json.loads(s) for s in Path(path).read_text().splitlines() if s]
    def canon(s): return re.sub(r'\s+','',unicodedata.normalize('NFKC',s)).casefold()
    def identity(s): return hashlib.sha256(canon(s).encode()).hexdigest()
    def norm(s): return ' '.join(re.sub(r'[^\w\s=+*/^<>≤≥≠-]',' ',unicodedata.normalize('NFKC',s).casefold()).split())
    if (root/'preflight.json').exists():
        result=read(root/'preflight.json');assert result['audit_protocol_sha256']==sha('/root/audit_protocol.json')
        return result
    old=read(parent/'preflight.json')
    assert sha(parent/'eligible_pool.jsonl')==old['eligible_pool_sha256']
    history={r['sha256']:r['stem'] for r in rows(parent/'history_stems.jsonl')}
    protected=set(read('/root/protected_history_hashes.json')['stem_sha256'])
    sources={str(parent/'history_stems.jsonl'):sha(parent/'history_stems.jsonl'),
             str(parent/'eligible_pool.jsonl'):sha(parent/'eligible_pool.jsonl'),
             '/root/protected_history_hashes.json':sha('/root/protected_history_hashes.json')}
    def collect(obj):
        if not isinstance(obj,dict): return
        for key in ['question','stem','problem','raw_question','Question']:
            text=obj.get(key)
            if isinstance(text,str) and text: history[identity(text)]=text
        for key in ['official','record','task','payload']:
            collect(obj.get(key))
    wanted={'records.jsonl','reserve.jsonl','questions.jsonl','train.jsonl','dev.jsonl','test.jsonl','manifest.jsonl'}
    files=[q for q in Path('/runs').glob('cs467-*/**/*.jsonl') if q.name in wanted and root not in q.parents]
    files+=list(Path('/scaled').rglob('records.jsonl'))
    for path in sorted(set(files)):
        sources[str(path)]=sha(path)
        with path.open() as stream:
            for line in stream: collect(json.loads(line))
    previous=read(parent/'query_metadata.json')
    assert {r['task_id'] for r in previous}.issubset(history), 'Prior query reservations missing from scan'
    blocked=protected|set(history)
    url='https://raw.githubusercontent.com/idavidrein/gpqa/56686c06f5e19865c153de0fdb11be3890014df7/dataset.zip'
    archive=urlopen(url,timeout=90).read();(root/'gpqa_author_dataset.zip').write_bytes(archive)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        names=[n for n in z.namelist() if n.endswith('gpqa_main.csv')];assert len(names)==1
        raw=z.read(names[0],pwd=b'deserted-untie-orchid')
    (root/'gpqa_main.csv').write_bytes(raw)
    gpqa=pd.read_csv(io.BytesIO(raw)).to_dict('records')
    diamond=pd.read_csv(parent/'gpqa_diamond.csv').to_dict('records')
    diamond_ids={str(r['Record ID']) for r in diamond}
    assert len(gpqa)>len(diamond) and diamond_ids <= {str(r['Record ID']) for r in gpqa}
    near={'physics','biology','computer science'};broad={'business','economics','psychology'}
    candidates=[];excluded=[];seen=set();seen_ids=set()
    for i,row in enumerate(gpqa):
        rid=str(row['Record ID']);digest=identity(row['Question']);why=None
        if rid in diamond_ids: why='previous_diamond_record_id'
        elif digest in blocked: why='historical_exact_stem'
        elif digest in seen or rid in seen_ids: why='within_main_duplicate'
        seen.add(digest);seen_ids.add(rid)
        if why: excluded.append(dict(dataset='gpqa_main',index=i,reason=why,task_id=digest));continue
        candidates.append(dict(dataset='gpqa_main',index=i,stem=row['Question'],task_id=digest,
                               group=str(row['High-level domain']).lower(),suite='gpqa_main_fresh',record_id=rid))
    for row in rows(parent/'eligible_pool.jsonl'):
        category=row['category']
        if category not in near|broad: continue
        digest=identity(row['question']);why=None
        if digest in blocked: why='historical_exact_stem'
        elif digest in seen: why='cross_pool_duplicate'
        seen.add(digest)
        if why: excluded.append(dict(dataset='mmlu',index=row['question_id'],reason=why,task_id=digest));continue
        candidates.append(dict(dataset='mmlu',index=row['question_id'],stem=row['question'],task_id=digest,
                               group=category,suite='mmlu_near_fresh' if category in near else 'mmlu_broad_fresh',official=row))
    reference=[norm(s) for s in history.values()];texts=[norm(r['stem']) for r in candidates]
    vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,dtype=np.float32,sublinear_tf=True)
    matrix=vectorizer.fit_transform(reference+texts);hist=matrix[:len(reference)];nearest=[]
    for start in range(0,len(texts),64):
        z=matrix[len(reference)+start:len(reference)+start+64]@hist.T
        nearest.extend(z.max(axis=1).toarray().ravel().tolist())
    keep=[]
    for row,similarity in zip(candidates,nearest):
        row['max_historical_lexical_similarity']=similarity
        if similarity>=.8: excluded.append({k:row[k] for k in ['dataset','index','task_id']}|dict(reason='lexical_ge_080',similarity=similarity))
        else: keep.append(row)
    assert len({r['task_id'] for r in keep})==len(keep)
    for name,items in [('eligible.jsonl',keep),('exclusions.jsonl',excluded)]:
        (root/name).write_text(''.join(json.dumps(x)+'\n' for x in items))
    result=dict(completed_unix=time.time(),audit_protocol_sha256=sha('/root/audit_protocol.json'),
                audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scope='Outcome-blind freshness audit; no new predictor fit, features or solver answers.',
                gpqa_archive_url=url,gpqa_archive_sha256=sha(root/'gpqa_author_dataset.zip'),
                gpqa_main_sha256=sha(root/'gpqa_main.csv'),gpqa_main_total=len(gpqa),
                previous_diamond_n=len(diamond),history_stems=len(history),protected_hashes=len(blocked),source_sha256=sources,
                exact_candidates=dict(Counter(r['suite'] for r in candidates)),
                eligible_counts=dict(Counter(r['suite'] for r in keep)),
                eligible_groups={s:dict(Counter(r['group'] for r in keep if r['suite']==s)) for s in sorted({r['suite'] for r in keep})},
                excluded_reasons=dict(Counter(r['dataset']+'/'+r['reason'] for r in excluded)),
                eligible_sha256=sha(root/'eligible.jsonl'),exclusions_sha256=sha(root/'exclusions.jsonl'),
                max_retained_lexical_similarity=max(r['max_historical_lexical_similarity'] for r in keep),
                previous_queries_reserved=True,new_outcomes_read=False)
    (root/'preflight.json').write_text(json.dumps(result,indent=2)+'\n');data.commit();return result


@app.local_entrypoint()
def main():
    result=audit.remote();(HERE/'preflight.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))
