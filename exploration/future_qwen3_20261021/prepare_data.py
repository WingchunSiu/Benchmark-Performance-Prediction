"""Outcome-blind source selection. References never enter GPU payloads."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'self_success_20261020'
sys.path.insert(0,str(OLD))
from prepare import boxed
from grading import expression

def normalized(text):return re.sub(r'\s+',' ',text).strip()
def dump(name,rows):
    (ROOT/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))

def pools(p):
    tokenizer=AutoTokenizer.from_pretrained(p['model']['id'],revision=p['model']['revision'])
    result={}
    for split in ['train','test']:
        spec=p['math_dataset']
        path=hf_hub_download(spec['id'],f'data/{split}-00000-of-00001.parquet',repo_type='dataset',revision=spec['revision'])
        records=[]
        for j,r in enumerate(pd.read_parquet(path).to_dict('records')):
            match=re.search(r'(\d)',str(r['level']))
            if not match or int(match.group(1))<4:continue
            problem=r['problem'];gold=boxed(r['solution'])
            if gold is None or '[asy]' in problem or '\\includegraphics' in problem:continue
            prompt=tokenizer.apply_chat_template([{'role':'user','content':problem+'\nPlease reason step by step, and put your final answer within \\boxed{}.'}],tokenize=False,add_generation_prompt=True,enable_thinking=True)
            count=len(tokenizer.encode(prompt,add_special_tokens=False))
            if count>p['question_input_limit']:continue
            records.append({'problem':problem,'gold':gold,'prompt':prompt,'input_tokens':count,'level':int(match.group(1)),'subject':r['type'],'dataset':'MATH','source_split':split,'source_index':j})
        result['math_'+split]=records
    spec=p['omni_dataset'];path=hf_hub_download(spec['id'],'test.jsonl',repo_type='dataset',revision=spec['revision'])
    records=[]
    for j,line in enumerate(Path(path).read_text().splitlines()):
        r=json.loads(line);problem=r['problem'];gold=r['answer']
        if not gold or len(gold)>100 or '[asy]' in problem or '\\includegraphics' in problem:continue
        prompt=tokenizer.apply_chat_template([{'role':'user','content':problem+'\nPlease reason step by step, and put your final answer within \\boxed{}.'}],tokenize=False,add_generation_prompt=True,enable_thinking=True)
        count=len(tokenizer.encode(prompt,add_special_tokens=False))
        if count>p['question_input_limit']:continue
        records.append({'problem':problem,'gold':gold,'prompt':prompt,'input_tokens':count,'level':r.get('difficulty'),'subject':str(r.get('domain')),'dataset':'Omni-MATH','source_split':'test','source_index':j})
    result['omni']=records
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['scout','formal'],default='scout');args=ap.parse_args()
    p=json.loads((ROOT/'scout_protocol.json').read_text());allp=pools(p);rng=np.random.default_rng(p['seed'])
    if args.stage=='scout':
        selected=[];seen=set()
        for pool,n in [('math_train',p['scout']['math_questions']),('omni',p['scout']['omni_questions'])]:
            for k in rng.permutation(len(allp[pool])):
                r=allp[pool][int(k)];identity=normalized(r['problem'])
                if identity in seen or not expression(r['gold']):continue
                seen.add(identity);selected.append({**r,'index':len(selected),'split':'scout','samples':p['scout']['samples']})
                n-=1
                if n==0:break
        dump('scout_records.jsonl',selected)
        dump('scout_prompts.jsonl',[{k:r[k] for k in ['index','split','prompt','samples','input_tokens']} for r in selected])
        (ROOT/'source_pools.json').write_text(json.dumps({k:len(v) for k,v in allp.items()},indent=2))
        print(json.dumps({'scout_questions':len(selected),'source_pools':{k:len(v) for k,v in allp.items()}}))
    else:
        p.update(json.loads((ROOT/'protocol.json').read_text()))
        excluded={normalized(r['problem']) for r in map(json.loads,(ROOT/'scout_records.jsonl').read_text().splitlines())}
        for oldroot in ['self_success_20261020','amortized_success_20261020']:
            path=ROOT.parent/oldroot/'records.jsonl'
            excluded.update(normalized(r['problem']) for r in map(json.loads,path.read_text().splitlines()) if r['split']=='test')
        selected=[];seen=set(excluded)
        for split,spec in p['splits'].items():
            pool=allp['math_test' if split=='test' else 'math_train'] if p['formal_dataset']=='MATH' else allp['omni']
            needed=spec['questions']
            for k in rng.permutation(len(pool)):
                r=pool[int(k)];identity=normalized(r['problem'])
                if identity in seen or not expression(r['gold']):continue
                seen.add(identity);selected.append({**r,'index':len(selected),'split':split,'samples':spec['samples']})
                needed-=1
                if needed==0:break
            assert needed==0,(split,needed)
        dump('records.jsonl',selected)
        dump('prompts.jsonl',[{k:r[k] for k in ['index','split','prompt','samples','input_tokens']} for r in selected])
        manifest={'questions':len(selected),'excluded_normalized_problems':len(excluded),'source_outcomes_used':False,'sha256':{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['protocol.json','records.jsonl','prompts.jsonl']}}
        (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
