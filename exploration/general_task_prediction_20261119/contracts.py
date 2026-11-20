"""Input and reporting gates for the redesigned experiment, independent of models."""
import hashlib
import json
import math

class ContractError(ValueError):pass

def require(condition,message):
    if not condition:raise ContractError(message)

def text_hash(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()

POLICY_KEYS={'temperature','top_p','top_k','min_p','max_new_tokens','max_context_tokens','stop','thinking'}
TOP_KEYS={'task','solver_revision','generation_policy','history','solver_prefill'}
MAIN_INPUTS={'complete_task_text','complete_task_prefill','complete_task_text_with_history',
             'complete_task_text_with_history_and_prefill'}
REQUIRED_TAGS={'math_official','knowledge_covered','knowledge_shift','instruction_ifeval',
               'instruction_ifbench','historical_math'}

def validate_design(plan):
    require(plan['scope']['primary_label']=='binary official pass/fail','Prediction target changed')
    require(plan['scope']['task_content_required'] is True,'Full task input is required')
    tags={t for s in plan['evaluation_suites'] for t in s['tags']}
    require(REQUIRED_TAGS<=tags,'Original mathematics/knowledge or new behavior suites are missing')
    require(plan['split_policy']['support_budgets']==[0,8,32,128],'Unregistered data-budget search')
    for method in plan['methods']:
        if method['role']=='candidate':
            require(method['input_type'] in MAIN_INPUTS,'Category-only/oracle model cannot be a main candidate')
    require(plan['execution']['model_training_started'] is False,'Design preflight must precede model training')
    return True

def validate_policy(policy):
    require(isinstance(policy,dict),'Generation settings must be explicit')
    require(set(policy)<=POLICY_KEYS,'Benchmark identifiers or unrelated metadata in model policy input')
    require({'temperature','max_new_tokens'}<=set(policy),'Missing generation conditions')

def validate_payload(payload,authoritative_task,known_history,query_task_ids):
    """Validate a candidate payload against immutable source task/history records.

    Source/evaluation records may contain answers and metadata. Only this allowlisted
    payload may reach a main candidate. Task IDs are bookkeeping, never tokenized features.
    """
    require(set(payload)<=TOP_KEYS,'Unapproved input fields, including potential oracle metadata')
    require({'task','solver_revision','generation_policy','history'}<=set(payload),'Incomplete candidate input')
    task=payload['task'];require(set(task)=={'id','text','sha256'},'Unexpected task metadata')
    require(isinstance(task['text'],str) and bool(task['text'].strip()),'Missing actual task content')
    require(task==authoritative_task,'Task text/hash differs from the complete authoritative prompt')
    require(text_hash(task['text'])==task['sha256'],'Task content/hash mismatch')
    require(bool(payload['solver_revision']),'Missing target solver identity')
    validate_policy(payload['generation_policy'])
    seen=set()
    for record in payload['history']:
        require(set(record)=={'record_id','task_id','text','outcome','solver_revision','generation_policy'},
                'History has unexpected fields, such as answers or per-instruction outcomes')
        rid=record['record_id'];require(rid not in seen,'Repeated history record would distort its weight');seen.add(rid)
        require(rid in known_history and record==known_history[rid],'History was not in the declared outcome pool')
        require(record['task_id']!=task['id'],'A training episode cannot retrieve its own outcome')
        require(record['task_id'] not in query_task_ids,'Query label leakage, including across solvers')
        require(type(record['outcome']) in (int,bool) and record['outcome'] in (0,1),'History outcome is not binary')
        require(bool(record['text'].strip()),'Missing historical task content')
        validate_policy(record['generation_policy'])
    if 'solver_prefill' in payload:
        f=payload['solver_prefill']
        require(set(f)=={'reference','prompt_sha256','solver_revision','generated_tokens','complete_prompt'},
                'Unexpected or incomplete solver feature provenance')
        require(f['prompt_sha256']==task['sha256'],'Feature was extracted from a different/partial task')
        require(f['solver_revision']==payload['solver_revision'],'Feature came from a different target solver')
        require(f['generated_tokens']==0 and f['complete_prompt'] is True,'Feature contains execution or truncated input')
    return True

def validate_claim_report(plan,report):
    """A partial result can be logged; it cannot support an overall selection claim."""
    if report.get('claim_scope')!='overall_method_comparison':return True
    require(report.get('inputs_audited') is True,'Input provenance was not audited')
    require(report.get('label_budgets_disclosed') is True,'Hidden label/selection cost')
    require(report.get('query_driven_fit_or_tuning') is False,'Query-driven fitting or within-run tuning')
    required={s['id'] for s in plan['evaluation_suites'] if s['solver']==report['solver']}
    require(required<=set(report['suites']),'Incomplete evaluation matrix cannot support overall method selection')
    reported_tags={t for s in plan['evaluation_suites'] if s['id'] in report['suites'] and s['solver']==report['solver'] for t in s['tags']}
    require(REQUIRED_TAGS<=reported_tags,'This solver has not covered all required task families')
    for suite in required:
        result=report['suites'][suite]
        require({'nll','score_error_pp','auroc','n','status'}<=set(result),'Single-score reporting')
        require(result['status']=='complete' and result['n']>0,'Incomplete suite')
        for k in ['nll','score_error_pp']:
            require(math.isfinite(result[k]),'Non-finite metric')
    return True
