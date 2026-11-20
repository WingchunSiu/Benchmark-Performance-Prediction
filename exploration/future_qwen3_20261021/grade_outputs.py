"""Local reference grading; thinking-only or length-limited outputs fail."""
import argparse,json,sys,re
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'self_success_20261020'))
from grading import grade,GRADING_POLICY
from prepare import boxed

def parse_final_option(final):
    value=boxed(final)
    if value is not None:
        for _ in range(5):value=re.sub(r'\\(?:text|mathrm|mathbf|mathsf|operatorname)\s*\{([^{}]*)\}',r'\1',value)
        value=re.sub(r'[\s{}()\[\]$\\]','',value)
        if re.fullmatch('[A-J]',value):return value,'boxed_option'
    matches=re.findall(r'(?:final\s+answer|correct\s+answer|answer)\s*(?:is|:|=)\s*(?:option\s*)?[\(\[]?([A-J])\b',final,re.IGNORECASE)
    if matches:return matches[-1].upper(),'explicit_final_option'
    return None,'unparsed_final_option'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',default='scout',choices=['scout','fit','test']);args=ap.parse_args()
    source='scout_records.jsonl' if args.split=='scout' else 'records.jsonl'
    records={r['index']:r for r in map(json.loads,(ROOT/source).read_text().splitlines())}
    if args.split=='test':assert (ROOT/'LOCK.json').exists()
    for split in (['train','validation'] if args.split=='fit' else [args.split]):
        rows=[]
        for path in sorted((ROOT/'rollouts').glob(split+'_*.jsonl')):
            for out in map(json.loads,path.read_text().splitlines()):
                r=records[out['index']];samples=[]
                for j,s in enumerate(out['samples']):
                    thinking_closed='</think>' in s['text']
                    if s['finish_reason']=='length':y,method,box=0,'generation_limit',None
                    elif not thinking_closed:y,method,box=0,'no_completed_thinking',None
                    elif r['dataset']=='MMLU-Pro':
                        final=s['text'].rsplit('</think>',1)[1]
                        box,method=parse_final_option(final)
                        y=int(box==r['gold'])
                    else:y,method,box=grade(s['text'].rsplit('</think>',1)[1],r['gold'])
                    assert y is not None,(r['index'],r['gold'])
                    samples.append({'sample_index':j,'label':int(y),'grading_method':method,'boxed':box,'output_tokens':s['output_tokens'],'finish_reason':s['finish_reason'],'thinking_closed':thinking_closed})
                rows.append({'index':r['index'],'split':split,'dataset':r['dataset'],'level':r['level'],'subject':r['subject'],'samples':samples,'rate':float(np.mean([s['label'] for s in samples]))})
        assert {r['index'] for r in rows}=={i for i,r in records.items() if r['split']==split}
        summaries={}
        for dataset in sorted({r['dataset'] for r in rows}):
            selected=[s for r in rows if r['dataset']==dataset for s in r['samples']]
            completed=[s for s in selected if s['finish_reason']!='length']
            summaries[dataset]={'questions':sum(r['dataset']==dataset for r in rows),'attempts':len(selected),'success_rate':float(np.mean([s['label'] for s in selected])),'truncation_rate':float(np.mean([s['finish_reason']=='length' for s in selected])),'completed_success_rate':float(np.mean([s['label'] for s in completed])) if completed else None,'mean_output_tokens':float(np.mean([s['output_tokens'] for s in selected])),'p95_output_tokens':float(np.percentile([s['output_tokens'] for s in selected],95)),'mixed_questions':sum(0<r['rate']<1 for r in rows if r['dataset']==dataset)}
        policy=GRADING_POLICY+'; Qwen3 answer after </think>; truncation is failure' if split=='scout' else json.loads((ROOT/'protocol.json').read_text())['grader']
        result={'grading_policy':policy,'rows':sorted(rows,key=lambda r:r['index']),'summary':summaries}
        (ROOT/f'labels_{split}.json').write_text(json.dumps(result,indent=2));print(json.dumps({'split':split,**summaries},indent=2))

if __name__=='__main__':main()
