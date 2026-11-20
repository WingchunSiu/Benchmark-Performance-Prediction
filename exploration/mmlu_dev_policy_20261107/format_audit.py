"""Post-hoc answer-format sensitivity. Preserve all primary artifacts."""
import re
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import research as original
from choice_grader import boxed, normalize


def clean(text):
    text=text.strip().replace('**','').replace('`','').replace(r'\[','').replace(r'\]','')
    return text.strip().strip('$').strip()


def identity(candidate,choices):
    candidate=clean(candidate)
    candidate=re.sub(r'^(?:(?:the\s+)?(?:correct\s+)?(?:final\s+)?answer|option)\s*(?:is\s*)?[:：\-]?\s*','',candidate,flags=re.I)
    key=normalize(candidate)
    if key in ['a','b','c','d']:return ord(key)-97,'letter'
    matches=[i for i,c in enumerate(choices) if normalize(c)==key]
    if len(matches)==1:return matches[0],'content'
    hybrid=re.fullmatch(r'\(?([a-d])\)?[.:)](.+)',key,flags=re.S)
    if hybrid:
        index=ord(hybrid.group(1))-97
        content=[i for i,c in enumerate(choices) if normalize(c)==hybrid.group(2)]
        if content and index not in content:return None,None
        return index,'consistent_letter_and_content' if content else 'explicit_letter_with_unmatched_content'
    return None,None


def identify(text,choices):
    final=boxed(text)
    if final is not None:
        index,kind=identity(final,choices)
        return index,('boxed_'+kind if kind else 'unmapped_box')
    candidates=[text.strip()]
    lines=[line.strip() for line in text.splitlines() if clean(line).strip('# :')]
    if lines:candidates.append(lines[-1])
    if len(lines)>1 and re.match(r'^(?:explanation|reasoning)\b',clean(lines[1]).strip('# :'),re.I):
        candidates.append(lines[0])
    markers=list(re.finditer(r'(?:final\s+answer|correct\s+answer)\s*[:：]?',text,re.I))
    if markers:
        tail=text[markers[-1].end():]
        meaningful=[line for line in tail.splitlines() if clean(line).strip('# :')]
        if meaningful:candidates.append(meaningful[0].strip(' *#:'))
    matched=[identity(candidate,choices) for candidate in candidates]
    unique={i for i,kind in matched if i is not None}
    if len(unique)==1:
        index=next(iter(unique));kind=next(kind for i,kind in matched if i==index)
        return index,'unboxed_'+kind
    return None,'conflicting_final_candidates' if unique else 'unmapped_unboxed'


def sanity():
    choices=['12','20%','True, False','RNA processing']
    cases=[(r'\boxed{B. 20\%}',1),(r'\boxed{B. 12}',None),
           ('D. RNA processing',3),('**D. RNA processing**',3),
           ('We considered A and B.\nFinal Answer: D. RNA processing',3),
           ('A is plausible, B is plausible. No conclusion.',None),
           (r'\boxed{C}',2),(r'\boxed{The answer is C}',2),
           ('Answer: A',0),('12',0),('20%',1),
           ('D. Something else',3),(r'\boxed{A. RNA processing}',None),
           (r'\boxed{\text{A. 12}}',0),
           ('D. RNA processing\n\n**Explanation:**\nThis is a molecular process.',3),
           (r'\boxed{A-B}',None)]
    for text,expected in cases:assert identify(text,choices)[0]==expected,(text,identify(text,choices))
    assert identify(r'\boxed{B. 20\%}',choices)[0]!=0
    return {'format_cases_passed':len(cases),'no_gold_used_for_identity':True}


def raw_rows(root,subdir='answers'):
    for path in sorted((root/subdir).glob('batch_*.jsonl')):
        yield from (json.loads(line) for line in path.open())


def run(commit):
    root=original.ROOT;sanity_result=sanity()
    if (root/'format_audit.json').exists():
        digest=original.sha(root/'format_audit.json')[:16]
        (root/f'format_audit_prior_{digest}.json').write_bytes((root/'format_audit.json').read_bytes())
    protected=[root/'evaluate.json',root/'verification.json',root/'grades.json',root/'prediction_lock.json']
    protected += [original.BASE/n for n in ['evaluate.json','grades_qwen17_test.json','grades_qwen8_test.json']]
    protected += [original.CALIBRATION/n for n in ['evaluate.json','calibration_lock.json']]
    before={str(p):original.sha(p) for p in protected}
    new=original.rows();old=[json.loads(line) for line in (original.BASE/'records.jsonl').open()]
    old=[r for r in old if r['role']=='test' and r['group'].startswith('mmlu_')]
    choices_cache={}
    for r in old:
        if r['subject'] not in choices_cache:choices_cache[r['subject']]=original.load_source(r['subject'])[0]
        r['choices']=list(choices_cache[r['subject']].iloc[r['source_row']]['choices'])
        r['gold_index']=int(choices_cache[r['subject']].iloc[r['source_row']]['answer']);r['style']='letter'
        assert r['gold']=='\\boxed{'+chr(65+r['gold_index'])+'}'
    q17={r['index']:r for r in raw_rows(original.BASE) if r['index'] in {x['index'] for x in old}}
    source_to_current={r['source_index']:r['index'] for r in old}
    old8={source_to_current[r['index']]:dict(r,index=source_to_current[r['index']])
          for r in raw_rows(Path('/runs/cs467-evaluation-20261106-v1'),'shard_0') if r['index'] in source_to_current}
    specifications=[('new_qwen17',new,original.outputs(),original.read(root/'grades.json'),root/'predictions.npz',root/'logits.npz'),
        ('old_qwen17',old,q17,original.read(original.BASE/'grades_qwen17_test.json'),original.CALIBRATION/'predictions_qwen17.npz',original.CALIBRATION/'logits_qwen17.npz'),
        ('old_qwen8',old,old8,original.read(original.BASE/'grades_qwen8_test.json'),original.CALIBRATION/'predictions_qwen8.npz',original.CALIBRATION/'logits_qwen8.npz')]
    result={'scope':'Post-hoc conservative format sensitivity, not a new primary grader or predictor fit. Original labels, references, weights and metrics remain unchanged.',
            'sanity':sanity_result,'datasets':{},'primary_hashes_before':before,
            'audit_code_sha256':{n:original.sha(original.CODE/n) for n in ['format_audit.py','choice_grader.py']},
            'parser_policy':'Use the last complete box, else whole response, final line, last explicit final/correct-answer line, or an answer line followed by Explanation/Reasoning. Recognize exact letter/content and explicit A-D prefixes. Reject a prefix conflicting with another exactly matched option. An explicit selected letter does not certify its explanatory content.'}
    rng=np.random.default_rng(original.config()['seed']+4);examples=[]
    for name,records,out,primary,p_path,z_path in specifications:
        primary={r['index']:r for r in primary};p=np.load(p_path);z=np.load(z_path);scored={};changes=[];patterns=defaultdict(int)
        for r in records:
            ss=[]
            for j,sample in enumerate(out[r['index']]['samples']):
                selected,kind=identify(sample['text'],r['choices']);correct=selected==r['gold_index'] if selected is not None else False
                ss.append({'correct':correct,'mapped':selected is not None,'kind':kind});patterns[kind]+=1
                prior=primary[r['index']]['samples'][j]['correct']
                if correct!=prior:changes.append((r,j,prior,correct,kind))
            scored[r['index']]={'successes':sum(s['correct'] for s in ss),'samples':ss}
        panels={};effects={}
        for group in ['mmlu_math','mmlu_science']:
            group_records=[r for r in records if r['group']==group and r['style']=='letter'];strata=defaultdict(list)
            for j,r in enumerate(group_records):strata[r['subject']].append(j)
            draws=np.column_stack([rng.choice(ids,size=(2000,len(ids)),replace=True) for ids in strata.values()])
            forms={}
            for style in sorted({r['style'] for r in records}):
                rr=[r for r in records if r['group']==group and r['style']==style];ii=np.array([r['index'] for r in rr])
                y=np.array([scored[int(i)]['successes']/2 for i in ii]);prior_y=np.array([primary[int(i)]['successes']/2 for i in ii])
                unmapped=sum(not s['mapped'] for i in ii for s in scored[int(i)]['samples']);methods={}
                for method in p.files:
                    value,_=original.metrics(y,p[method][ii],z[method][ii]);error=p[method][ii]-y
                    value['bias_ci95']=np.quantile(error[draws].mean(axis=1),[.025,.975]).tolist();methods[method]=value
                panels[group+'/'+style]={'questions':len(rr),'answers':2*len(rr),'strict_success':float(prior_y.mean()),
                    'format_tolerant_success':float(y.mean()),'unmapped':unmapped,
                    'observed_if_all_unmapped_correct':float(y.mean()+unmapped/(2*len(rr))),
                    'recovered_correct':sum(not primary[int(i)]['samples'][j]['correct'] and s['correct'] for i in ii for j,s in enumerate(scored[int(i)]['samples'])),
                    'removed_correct':sum(primary[int(i)]['samples'][j]['correct'] and not s['correct'] for i in ii for j,s in enumerate(scored[int(i)]['samples'])),
                    'methods':methods}
                forms[style]={'ids':ii,'y':y}
            if 'content' in forms:
                effects[group]={};delta=forms['content']['y']-forms['letter']['y']
                for method in p.files:
                    forecast=p[method][forms['content']['ids']]-p[method][forms['letter']['ids']];difference=forecast-delta
                    effects[group][method]={'observed_shift':float(delta.mean()),'observed_shift_ci95':np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist(),
                        'forecast_shift':float(forecast.mean()),'bias_shift':float(difference.mean()),
                        'bias_shift_ci95':np.quantile(difference[draws].mean(axis=1),[.025,.975]).tolist()}
        for group in ['mmlu_math','mmlu_science']:
            eligible=[v for v in changes if v[0]['group']==group]
            if not eligible:continue
            for index in rng.choice(len(eligible),size=min(3,len(eligible)),replace=False):
                r,j,prior,correct,kind=eligible[int(index)];sample=out[r['index']]['samples'][j]
                examples.append({'dataset':name,'index':r['index'],'sample':j,'group':group,'style':r['style'],
                    'strict_correct':prior,'format_tolerant_correct':correct,'mapping_rule':kind,
                    'question':r['problem'][:1400],'reference_letter':chr(65+r['gold_index']),
                    'reference_content':r['choices'][r['gold_index']],'response_tail':sample['text'][-1400:]})
        result['datasets'][name]={'panels':panels,'policy_effects':effects,'mapping_patterns':dict(patterns),
                                   'changed_outcomes':len(changes)}
    assert all(original.sha(Path(p))==digest for p,digest in before.items())
    result['primary_artifacts_unchanged']=True
    original.write(root/'format_audit_examples.json',examples);original.write(root/'format_audit.json',result);commit();return result
