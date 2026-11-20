"""Audit complete-input availability and prospective train/query conflicts on Modal."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time
import unicodedata
from contracts import text_hash,validate_design,validate_payload

CODE=Path('/root/task_prediction')
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).open()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def canonical(row):
    obj=row.get('official',{})
    text=obj.get('question') or row.get('stem') or row.get('problem') or row.get('prompt')
    assert isinstance(text,str) and text.strip()
    text=re.sub(r'\s+',' ',unicodedata.normalize('NFKC',text).casefold()).strip()
    return text_hash(text)

def run():
    cfg=read(CODE/'protocol.json');validate_design(cfg)
    cache={};prompts={};files={};policies={};solver_revisions={
        'qwen17':'70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
        'qwen8':'b968826d9c46dd6066d109eabc6255188de91218'}
    def load(path):
        path=Path(path);key=str(path)
        if key not in cache:cache[key]=rows(path);files[key]=sha(path)
        return cache[key]
    def source_rows(spec):return load(Path(spec['source_run'])/'records.jsonl')
    def selected(spec):
        rr=source_rows(spec)
        return [r for r in rr if (spec['role']=='all' or r['role']==spec['role']) and
                ('benchmark' not in spec or r.get('benchmark')==spec['benchmark'])]
    def policy(spec):
        name=Path(spec['source_run']).name
        if 'mmlu' in spec['id']:
            return {'temperature':0,'max_new_tokens':2048,'max_context_tokens':4096,'top_p':1,'thinking':False,'stop':['Question:']}
        if 'ifeval' in spec['id'] or 'ifbench' in spec['id'] or spec['id']=='if_support':
            return {'temperature':0,'max_new_tokens':4096,'max_context_tokens':8192,'top_p':1,'thinking':False,'stop':[]}
        path=Path(spec['source_run'])/'protocol.json'
        if not path.exists():path=Path(spec['source_run'])/'manifest.json'
        if path.exists():
            d=read(path);files[str(path)]=sha(path);v=d.get('sampling',d.get('generation',{}))
            if 'temperature' in v:
                p={k:v[k] for k in ['temperature','top_p','top_k','min_p'] if k in v}
                p.update({'max_new_tokens':v.get('max_tokens',v.get('max_new_tokens')),'thinking':d.get('thinking',False)})
                if p['max_new_tokens'] is not None:return p
        # The broader legacy run may keep policy outside protocol.json. Report unresolved, never guess.
        return None
    def full_prompt(spec,row):
        root=Path(spec['source_run']);name=root.name
        if 'behavior-methods' in name:
            path=Path('/runs/cs467-instruction-transfer-20261118-v1/prompts.jsonl')
        elif 'sample-scale' in name:
            path=Path('/runs/cs467-information-channels-20261113-v1/prompts.jsonl')
        elif (root/'prompts.jsonl').exists():path=root/'prompts.jsonl'
        else:
            return row.get('prompt')
        pp=load(path);idx=row['index']
        paired_records=load(path.parent/'records.jsonl')
        assert canonical(row)==canonical(paired_records[idx]),'Prompt index/source task mismatch'
        return pp[idx]['text']

    all_queries=set();suite_info={};query_records=[];input_failures=[];policy_pending=[];query_membership={}
    for spec in cfg['evaluation_suites']:
        rr=selected(spec)
        if spec['expected'] is not None:assert len(rr)==spec['expected'],(spec['id'],len(rr))
        groups=Counter(r.get('group') or r.get('official',{}).get('category') or r.get('benchmark','unspecified') for r in rr)
        pol=policy(spec)
        if pol is None:policy_pending.append(spec['id'])
        prompt_count=0;max_chars=0;model=solver_revisions[spec['solver']]
        for row in rr:
            cid=canonical(row);all_queries.add(cid);text=full_prompt(spec,row)
            query_membership.setdefault(cid,set()).add(spec['id'])
            if not isinstance(text,str) or not text.strip():
                input_failures.append({'suite':spec['id'],'source_index':row['index'],'reason':'complete prompt unavailable'});continue
            prompt_count+=1;max_chars=max(max_chars,len(text))
            if pol is not None:
                task={'id':cid,'text':text,'sha256':text_hash(text)}
                payload={'task':task,'solver_revision':model,'generation_policy':pol,'history':[]}
                validate_payload(payload,task,{},set())
            query_records.append({'suite':spec['id'],'index':row['index'],'canonical_task_id':cid,
                                  'solver_revision':model,'full_prompt_sha256':text_hash(text)})
        suite_info[spec['id']]={'solver':spec['solver'],'questions':len(rr),'groups':dict(groups),
                                'complete_prompts_available':prompt_count,'max_prompt_characters':max_chars,
                                'policy_resolved':pol is not None,'status':spec['status']}
    eligible={};quarantine={};counts={};conflict_suites={}
    for spec in cfg['training_sources']+cfg['selection_sources']:
        rr=selected(spec);assert len(rr)==spec['expected'],(spec['id'],len(rr))
        good=[];bad=[]
        for row in rr:
            cid=canonical(row);record={'source_index':row['index'],'canonical_task_id':cid}
            (bad if cid in all_queries else good).append(record)
        eligible[spec['id']]=good;quarantine[spec['id']]=bad
        conflict_suites[spec['id']]=dict(Counter(k for v in bad for k in query_membership[v['canonical_task_id']]))
        available=sum(isinstance(full_prompt(spec,r),str) and bool(full_prompt(spec,r).strip()) for r in rr)
        counts[spec['id']]={'original':len(rr),'eligible':len(good),'quarantine_before_fit':len(bad),
                            'complete_prompts_available':available}
        assert available==len(rr),'Historical fit pool contains missing full task inputs'
    eligible_ids={r['canonical_task_id'] for values in eligible.values() for r in values}
    assert not eligible_ids&all_queries
    query_totals=sum(v['questions'] for v in suite_info.values())
    manifest={'created_unix':time.time(),'protocol_sha256':sha(CODE/'protocol.json'),'source_sha256':files,
              'code_sha256':{n:sha(CODE/n) for n in ['inventory.py','contracts.py','remote.py']},
              'queries':query_records,'eligible_fit_records':eligible,'quarantined_fit_records':quarantine,
              'query_label_values_read':False,'exact_normalized_query_groups':len(all_queries),
              'overlap_rule':'Protect every query; remove conflicting prospective fit/selection rows only. No source files changed.'}
    root=Path(cfg['run'])/'design';write(root/'data_manifest.json',manifest)
    unchanged=all(sha(p)==h for p,h in files.items());assert unchanged
    result={'design_valid':True,'suites':suite_info,'prospective_fit_pool':counts,
            'queries_preserved':query_totals,'unique_exact_normalized_query_groups':len(all_queries),
            'query_overlap_rows_across_suites':query_totals-len(all_queries),
            'quarantine_conflicts_by_query_suite':conflict_suites,
            'complete_input_failures':len(input_failures),'pending_policy_adapters':policy_pending,
            'source_files_unchanged':unchanged,'query_labels_read':False,
            'candidate_training_started':False,'new_rollouts_started':False,
            'data_manifest_sha256':sha(root/'data_manifest.json'),
            'limits':['Exact normalized overlap audit, not a semantic near-duplicate guarantee.',
                      'All currently cached query suites were previously inspected.',
                      'Encoder token-window/feature-lineage validation runs during extraction; no silent truncation.',
                      'The preflight validates complete text payloads. New candidate/history training code is not yet implemented.'],
            'ready_for_feature_preparation':not input_failures and not policy_pending,
            'ready_for_candidate_training':False,
            'remaining_before_training':['Implement the declared full-task/history runner with input gates.',
                'Freeze label/source-policy adapters and original legacy evaluation membership.',
                'Check demonstration exposure/near duplicates and encoder token windows before unseen-task claims.']}
    write(root/'preflight.json',result)
    from remote import data
    data.commit();return result
