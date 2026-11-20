"""CPU inventory only. Dataset rows remain in the remote volume."""
import json
from pathlib import Path
import modal

HERE=Path(__file__).resolve().parent
app=modal.App('cs467-official-coverage-inventory-20261107')
volume=modal.Volume.from_name('cs467-public-outcomes-20261023')
image=modal.Image.debian_slim(python_version='3.11').pip_install('numpy==1.26.4','pandas==2.2.3','pyarrow==19.0.1','huggingface-hub==0.30.2')


@app.function(image=image,cpu=2,memory=4096,timeout=1800,volumes={'/runs':volume})
def inventory():
    import hashlib,re,unicodedata
    from collections import Counter
    import pandas as pd
    from huggingface_hub import hf_hub_download
    root=Path('/runs/cs467-official-coverage-20261107-v1');root.mkdir(exist_ok=True)
    revision='b189ec765aa7ed75c8acfea42df31fdae71f97be';data={};hashes={}
    for split in ['test','validation']:
        path=hf_hub_download('TIGER-Lab/MMLU-Pro',f'data/{split}-00000-of-00001.parquet',repo_type='dataset',revision=revision,cache_dir=str(root/'source_cache'))
        data[split]=pd.read_parquet(path);hashes[split]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    canon=lambda text:re.sub(r'\s+','',unicodedata.normalize('NFKC',text)).casefold()
    reserved=set()
    for path in Path('/runs').glob('cs467-*/reserve.jsonl'):
        for line in path.open():
            row=json.loads(line);reserved.add(canon(row.get('stem',row.get('problem',''))))
    counts={}
    for category in sorted(data['test']['category'].unique()):
        rows=data['test'][data['test']['category']==category]
        counts[category]={'test_questions':len(rows),'validation_demonstrations':int((data['validation']['category']==category).sum()),
                          'reserved_stem_matches':sum(canon(q) in reserved for q in rows['question']),
                          'available_without_reserved':sum(canon(q) not in reserved for q in rows['question'])}
    result={'dataset':'TIGER-Lab/MMLU-Pro','revision':revision,'categories':counts,'source_sha256':hashes,
            'columns':list(data['test'].columns),'phase':'Inventory only; no outcomes or question selection.'}
    (root/'inventory.json').write_text(json.dumps(result,indent=2)+'\n');volume.commit();return result


@app.local_entrypoint()
def main():
    result=inventory.remote();(HERE/'inventory.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
