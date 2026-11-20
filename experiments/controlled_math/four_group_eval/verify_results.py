"""Verify aggregate artifacts, model identity, and complete scoring coverage."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(name): return json.loads((HERE/name).read_text())

def main():
    config=read('protocol.json'); prepared=read('prepare.json'); pipeline=read('pipeline.json'); result=read('evaluate.json')
    baseline=json.loads((HERE.parents[2]/'predictor/baseline.json').read_text())
    lock=pipeline['predictions']
    encoded=(json.dumps(lock,indent=2,allow_nan=False)+'\n').encode()
    checks={
      'original_model_hash':lock['head_sha256']['final_logistic']==baseline['source_model_sha256'],
      'question_set_unchanged':prepared['records_sha256']==lock['records_sha256'],
      'protocol_unchanged':prepared['protocol_sha256']==lock['protocol_sha256'],
      'features_match_lock':pipeline['features']['sha256']==lock['features_sha256'],
      'lock_matches_evaluation':hashlib.sha256(encoded).hexdigest()==result['prediction_lock_sha256'],
      'generation_complete':pipeline['generation']['questions']==prepared['questions']==800 and pipeline['generation']['answers']==prepared['answers']==1600,
      'all_groups_scored':set(result['metrics']['final_logistic']['groups'])==set(config['groups']),
      'all_heads_score_all_questions':all(m['questions']==800 and m['answers']==1600 for m in result['metrics'].values()),
      'fixed_group_sizes':all(r['questions']==config['groups'][g] and r['answers']==2*config['groups'][g] for g,r in result['metrics']['final_logistic']['groups'].items()),
      'quality_totals_match':sum(r['questions'] for r in result['quality'].values())==800 and sum(r['answers'] for r in result['quality'].values())==1600,
      'canonical_choice_agreement':all(r.get('canonical_grading_disagreements',0)==0 for r in result['quality'].values()),
      'no_predictor_fitting':lock['no_fitting'] and result['new_training_examples']==0,
      'no_outcome_based_exclusions':result['metrics']['final_logistic']['questions']==prepared['questions']
    }
    if (HERE/'subgroup_audit.json').exists():
        audit=read('subgroup_audit.json')
        checks['subgroup_predictions_match']=audit['predictions_sha256']==lock['predictions_sha256']
        checks['subgroups_cover_all_questions']=sum(r['questions'] for r in audit['subgroups'].values())==800
    if (HERE/'reference_sensitivity.json').exists():
        sensitivity=read('reference_sensitivity.json')
        checks['sensitivity_preserves_primary']=sensitivity['primary_evaluation_sha256']==hashlib.sha256((HERE/'evaluate.json').read_bytes()).hexdigest()
        checks['same_methods_in_sensitivity']=all(set(s['methods'])==set(result['metrics']) for g in sensitivity['results'].values() for s in g.values())
        checks['sensitivity_excludes_exactly_two']=sum(g['sensitivity_excluding_flags']['questions'] for g in sensitivity['results'].values())==798
    checks['analysis_matches_prediction_code']=hashlib.sha256((HERE/'experiment.py').read_bytes()).hexdigest()==lock['code_sha256']
    checks['no_raw_audit_saved_locally']=not (HERE/'audit_examples.json').exists()
    assert all(checks.values()),{k:v for k,v in checks.items() if not v}
    out={'checks':checks,'passed':len(checks),'failed':0,'questions':800,'answers':1600,
      'primary_model_sha256':lock['head_sha256']['final_logistic'],
      'prediction_lock_sha256':result['prediction_lock_sha256'],
      'note':'Checks verify identity and statistical units. They do not certify all references or establish broad model/checkpoint generalization.'}
    (HERE/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
