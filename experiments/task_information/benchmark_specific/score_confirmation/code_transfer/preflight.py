"""Outcome-blind code benchmark audit; local exports are aggregate only."""
from pathlib import Path
import json
import modal

HERE=Path(__file__).resolve().parent if modal.is_local() else Path('/root/code_transfer')
app=modal.App('cs467-nonagentic-code-audit')
work=modal.Volume.from_name('cs467-nonagentic-code-20261130',create_if_missing=True)
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
scaled=modal.Volume.from_name('cs467-scaled-value-20261022')
image=modal.Image.debian_slim(python_version='3.11').pip_install('numpy==1.26.4','scikit-learn==1.6.1')
if modal.is_local():
    image=(image.add_local_dir(HERE,'/root/code_transfer',ignore=['__pycache__'])
           .add_local_file(HERE.parents[4]/'experiments/task_information/information_channels/history_hashes.json','/root/protected_history_hashes.json'))


@app.function(image=image,cpu=4,memory=16384,timeout=1800,max_containers=1,scaledown_window=2,
              volumes={'/work':work,'/runs':data,'/scaled':scaled})
def audit():
    import ast,gzip,hashlib,re,time,unicodedata
    from collections import Counter
    from urllib.request import urlopen
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    read=lambda p:json.loads(Path(p).read_text())
    def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def canon(s):return re.sub(r'\s+','',unicodedata.normalize('NFKC',s)).casefold()
    def identity(s):return hashlib.sha256(canon(s).encode()).hexdigest()
    def norm(s):return ' '.join(re.sub(r'[^\w\s=+*/^<>≤≥≠-]',' ',unicodedata.normalize('NFKC',s).casefold()).split())
    p=read(HERE/'audit_protocol.json');root=Path(p['run']);root.mkdir(exist_ok=True)
    if (root/'preflight.json').exists():
        r=read(root/'preflight.json');assert r['protocol_sha256']==sha(HERE/'audit_protocol.json');return r
    old=Path(p['source']);history={r['sha256']:r['stem'] for r in map(json.loads,(old/'history_stems.jsonl').read_text().splitlines())}
    protected=set(read('/root/protected_history_hashes.json')['stem_sha256']);sources={str(old/'history_stems.jsonl'):sha(old/'history_stems.jsonl')}
    def collect(o):
        if not isinstance(o,dict):return
        for k in ['question','stem','problem','raw_question','Question','text','prompt']:
            v=o.get(k)
            if isinstance(v,str) and v:history[identity(v)]=v
        for k in ['official','record','task','payload']:collect(o.get(k))
    wanted={'records.jsonl','reserve.jsonl','questions.jsonl','train.jsonl','dev.jsonl','test.jsonl','manifest.jsonl'}
    files=[f for f in Path('/runs').glob('cs467-*/**/*.jsonl') if f.name in wanted]+list(Path('/scaled').rglob('records.jsonl'))
    for f in sorted(set(files)):
        sources[str(f)]=sha(f)
        for line in f.open():collect(json.loads(line))
    blocked=protected|set(history);raws={};candidates=[]
    urls={'cruxeval_output':'https://raw.githubusercontent.com/facebookresearch/cruxeval/190faf16d175b5847b0af05d937872b1fb395942/data/cruxeval.jsonl',
          'mbpp_plus':'https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz'}
    for suite,url in urls.items():
        raw=urlopen(url,timeout=120).read();(root/(suite+'.download')).write_bytes(raw)
        if suite=='mbpp_plus':raw=gzip.decompress(raw)
        rows=[json.loads(s) for s in raw.decode().splitlines() if s];raws[suite]=rows
        (root/(suite+'.jsonl')).write_bytes(raw)
        for i,row in enumerate(rows):
            if suite=='cruxeval_output':
                stem=row['code']+'\nINPUT: '+row['input'];family=identity(row['code']);variants=[stem,row['code']]
                native=row['id']
            else:
                stem=row['prompt'];family=identity(stem);variants=[stem]
                try:
                    tree=ast.parse(stem);doc=ast.get_docstring(tree)
                    if doc:variants += [doc,doc.split('>>>')[0].strip()]
                    for node in ast.walk(tree):
                        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                            doc=ast.get_docstring(node)
                            if doc:variants += [doc,doc.split('>>>')[0].strip()]
                except SyntaxError:pass
                native=row['task_id']
            candidates.append(dict(suite=suite,original_index=i,native_id=native,task_id=identity(stem),family_id=family,
                stem=stem,variants=[v for v in variants if v.strip()],exact_overlap=any(identity(v) in blocked for v in variants)))
    reference=[norm(v) for v in history.values() if len(v)<12000]
    variants=[norm(v) for row in candidates for v in row['variants']];counts=[len(row['variants']) for row in candidates]
    vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True,dtype=np.float32)
    matrix=vectorizer.fit_transform(reference+variants);h=matrix[:len(reference)];nearest=[]
    for start in range(0,len(variants),64):nearest.extend((matrix[len(reference)+start:len(reference)+start+64]@h.T).max(axis=1).toarray().ravel().tolist())
    offset=0
    for row,n in zip(candidates,counts):
        row['max_lexical_similarity']=max(nearest[offset:offset+n]);offset+=n
        row['eligible']=not row['exact_overlap'] and row['max_lexical_similarity']<.8
    family_blocked={r['family_id'] for r in candidates if not r['eligible']}
    for row in candidates:
        row['eligible']=row['eligible'] and row['family_id'] not in family_blocked
        row['role']='query' if row['eligible'] else 'protected_official_only'
    rng=np.random.default_rng(4671130)
    for suite in urls:
        groups=sorted({r['family_id'] for r in candidates if r['suite']==suite and r['eligible']})
        assert len(groups)>160,(suite,len(groups))
        groups=rng.permutation(groups);train=set(groups[:96]);dev=set(groups[96:128])
        for r in candidates:
            if r['suite']==suite and r['eligible']:
                r['role']='train' if r['family_id'] in train else 'dev' if r['family_id'] in dev else 'query'
    for r in candidates:r.pop('variants')
    (root/'membership.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in candidates))
    source_files={s:sha(root/(s+'.jsonl')) for s in urls}
    r=dict(completed_unix=time.time(),protocol_sha256=sha(HERE/'audit_protocol.json'),audit_code_sha256=sha(Path(__file__)),
        dataset_urls=urls,dataset_sha256=source_files,history_stems=len(history),protected_hashes=len(blocked),history_sha256=sources,
        full_counts=dict(Counter(x['suite'] for x in candidates)),roles={s:dict(Counter(x['role'] for x in candidates if x['suite']==s)) for s in urls},
        family_counts={s:len({x['family_id'] for x in candidates if x['suite']==s}) for s in urls},
        overlap=dict(exact=sum(x['exact_overlap'] for x in candidates),lexical_ge080=sum(x['max_lexical_similarity']>=.8 for x in candidates)),
        membership_sha256=sha(root/'membership.jsonl'),outcomes_read=False,new_features=0,new_answers=0)
    (root/'preflight.json').write_text(json.dumps(r,indent=2)+'\n');work.commit();return r


@app.local_entrypoint()
def main():
    r=audit.remote();(HERE/'preflight.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k!='history_sha256'},indent=2))
