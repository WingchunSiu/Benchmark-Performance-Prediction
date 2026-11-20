"""MMLU-Pro question pool -> a separate solver-success-prediction dataset."""
import hashlib,json,re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parent
def norm(text):return re.sub(r'\s+',' ',text).strip().lower()
def main():
    p=json.loads((ROOT/'protocol.json').read_text());spec=p['dataset'];path=hf_hub_download(spec['id'],'data/test-00000-of-00001.parquet',repo_type='dataset',revision=spec['revision'])
    tokenizer=AutoTokenizer.from_pretrained(p['model']['id'],revision=p['model']['revision']);pool=[];seen=set()
    scout=list(map(json.loads,(ROOT/'scout_records.jsonl').read_text().splitlines()));excluded={norm(r['problem']) for r in scout}
    for r in pd.read_parquet(path).to_dict('records'):
        identity=norm(r['question'])
        if identity in seen or identity in excluded:continue
        seen.add(identity)
        options='\n'.join(f'{chr(65+i)}. {text}' for i,text in enumerate(r['options']))
        problem=r['question']+'\n\nOptions:\n'+options
        content=problem+'\n\nPlease reason step by step, then put only the letter of the correct option inside \\boxed{}, for example \\boxed{A}.'
        prompt=tokenizer.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True,enable_thinking=True)
        count=len(tokenizer.encode(prompt,add_special_tokens=False))
        if count>p['question_input_limit']:continue
        assert r['answer']==chr(65+int(r['answer_index']))
        pool.append({'problem':problem,'raw_question':r['question'],'gold':r['answer'],'prompt':prompt,'input_tokens':count,'level':None,'subject':r['category'],'dataset':'MMLU-Pro','source_split':'test','source_index':int(r['question_id'])})
    order=np.random.default_rng(p['seed']).permutation(len(pool));offset=0;records=[]
    for split,spec in p['splits'].items():
        for j in order[offset:offset+spec['questions']]:records.append({**pool[int(j)],'index':len(records),'split':split,'samples':spec['samples']})
        offset+=spec['questions']
    assert len({norm(r['raw_question']) for r in records})==len(records)
    assert len({r['source_index'] for r in records})==len(records)
    for name,rows in [('records.jsonl',records),('prompts.jsonl',[{k:r[k] for k in ['index','split','prompt','samples','input_tokens']} for r in records])]:
        (ROOT/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    manifest={'eligible_source_questions':len(pool),'questions':len(records),'forecast_split_counts':dict(Counter(r['split'] for r in records)),'categories':{split:dict(Counter(r['subject'] for r in records if r['split']==split)) for split in p['splits']},'normalized_stem_duplicates':0,'benchmark_cot_or_answers_in_prompts':False,'source_split_preserved_as_pool_metadata':True,'sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['protocol.json','records.jsonl','prompts.jsonl']}}
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
