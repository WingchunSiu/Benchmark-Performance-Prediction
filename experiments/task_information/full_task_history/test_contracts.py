import copy
import json
from pathlib import Path
import unittest
from contracts import ContractError,text_hash,validate_payload,validate_design,validate_claim_report

class ExperimentContractTests(unittest.TestCase):
    def setUp(self):
        self.plan=json.loads((Path(__file__).parent/'protocol.json').read_text())
        text='Solve the complete problem. Return the requested result.'
        self.task={'id':'query-task','text':text,'sha256':text_hash(text)}
        self.policy={'temperature':0,'max_new_tokens':2048,'thinking':False}
        old={'record_id':'history-1','task_id':'train-task','text':'An earlier complete problem.',
             'outcome':1,'solver_revision':'revision-A','generation_policy':self.policy}
        self.history={'history-1':old};self.query={'query-task'}
        self.payload={'task':self.task,'solver_revision':'revision-A','generation_policy':self.policy,'history':[old]}
    def valid(self,payload=None,known=None):
        return validate_payload(payload or self.payload,self.task,known or self.history,self.query)
    def test_valid_full_task_and_history(self):self.assertTrue(self.valid())
    def test_oracle_constraint_ids_rejected(self):
        p=copy.deepcopy(self.payload);p['instruction_id_list']=['format:json']
        with self.assertRaises(ContractError):self.valid(p)
    def test_category_only_task_rejected(self):
        p=copy.deepcopy(self.payload);p['task']={'id':'query-task','text':'format:json','sha256':text_hash('format:json')}
        with self.assertRaises(ContractError):self.valid(p)
    def test_partial_prompt_even_with_matching_self_hash_rejected(self):
        p=copy.deepcopy(self.payload);p['task']['text']='Return JSON.';p['task']['sha256']=text_hash('Return JSON.')
        with self.assertRaises(ContractError):self.valid(p)
    def test_query_outcome_field_rejected(self):
        p=copy.deepcopy(self.payload);p['outcome']=1
        with self.assertRaises(ContractError):self.valid(p)
    def test_cross_solver_query_history_rejected(self):
        p=copy.deepcopy(self.payload);p['history'][0]['task_id']='query-task';p['history'][0]['solver_revision']='revision-B'
        h={p['history'][0]['record_id']:p['history'][0]}
        with self.assertRaises(ContractError):self.valid(p,h)
    def test_reference_answer_in_history_rejected(self):
        p=copy.deepcopy(self.payload);p['history'][0]['reference_answer']='42'
        h={p['history'][0]['record_id']:p['history'][0]}
        with self.assertRaises(ContractError):self.valid(p,h)
    def test_training_episode_cannot_retrieve_its_own_outcome(self):
        p=copy.deepcopy(self.payload);p['history'][0]['task_id']=self.task['id']
        h={p['history'][0]['record_id']:p['history'][0]}
        with self.assertRaises(ContractError):validate_payload(p,self.task,h,set())
    def test_benchmark_name_as_policy_feature_rejected(self):
        p=copy.deepcopy(self.payload);p['generation_policy']['benchmark_id']='easy-eval'
        with self.assertRaises(ContractError):self.valid(p)
    def test_mismatched_prefill_prompt_or_execution_rejected(self):
        p=copy.deepcopy(self.payload)
        f={'reference':'remote-array:1','prompt_sha256':self.task['sha256'],'solver_revision':'revision-A',
           'generated_tokens':0,'complete_prompt':True};p['solver_prefill']=f
        self.assertTrue(self.valid(p))
        for field,value in [('prompt_sha256','other'),('solver_revision','revision-B'),('generated_tokens',32),('complete_prompt',False)]:
            q=copy.deepcopy(p);q['solver_prefill'][field]=value
            with self.assertRaises(ContractError):self.valid(q)
    def test_complete_design(self):self.assertTrue(validate_design(self.plan))
    def test_format_lookup_cannot_be_main_candidate(self):
        p=copy.deepcopy(self.plan);p['methods'].append({'id':'id-lookup','role':'candidate','input_type':'constraint_ids'})
        with self.assertRaises(ContractError):validate_design(p)
    def test_missing_original_suite_rejected(self):
        p=copy.deepcopy(self.plan);p['evaluation_suites']=[s for s in p['evaluation_suites'] if 'historical_math' not in s['tags']]
        with self.assertRaises(ContractError):validate_design(p)
    def test_if_only_report_cannot_claim_overall_progress(self):
        r={'claim_scope':'overall_method_comparison','inputs_audited':True,'label_budgets_disclosed':True,
           'query_driven_fit_or_tuning':False,'solver':'qwen17',
           'suites':{'ifeval_queries':{'nll':.5,'score_error_pp':2,'auroc':.7,'n':413,'status':'complete'}}}
        with self.assertRaises(ContractError):validate_claim_report(self.plan,r)
        r['claim_scope']='ifeval_only';self.assertTrue(validate_claim_report(self.plan,r))
    def test_partial_solver_coverage_cannot_pass_as_overall(self):
        r={'claim_scope':'overall_method_comparison','inputs_audited':True,'label_budgets_disclosed':True,
           'query_driven_fit_or_tuning':False,'solver':'qwen8',
           'suites':{'legacy_nine_groups_8b':{'nll':.5,'score_error_pp':2,'auroc':.7,'n':1051,'status':'complete'}}}
        with self.assertRaises(ContractError):validate_claim_report(self.plan,r)

if __name__=='__main__':unittest.main()
