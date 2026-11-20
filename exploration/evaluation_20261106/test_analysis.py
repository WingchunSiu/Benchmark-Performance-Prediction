"""Checks for statistical units, aggregation, and probability bounds."""
import sys
import unittest
import json
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiment import summarize

class SummaryChecks(unittest.TestCase):
    def test_binary_observations_and_soft_forecast_have_distinct_means(self):
        records=[{'index':10,'group':'test'},{'index':20,'group':'test'}]
        grades={i:{'successes':1,'n':2,'samples':[{'correct':True},{'correct':False}]} for i in [10,20]}
        result=summarize(records,grades,{'head':np.array([.6,.6])},{'head':np.zeros(2)},1)['head']['groups']['test']
        self.assertAlmostEqual(result['observed'],.5)
        self.assertAlmostEqual(result['mean_raw_prediction'],.6)
        self.assertAlmostEqual(result['forecast_error'],.1)
        self.assertAlmostEqual(result['hard_threshold_forecast_error'],.5)
        self.assertAlmostEqual(result['brier'],.26)
        self.assertAlmostEqual(result['fixed_question_rollout_standard_error'],np.sqrt(.5)/2)
        self.assertEqual(result['answers'],4)
        json.dumps(result,allow_nan=False)

    def test_question_bootstrap_preserves_subject_allocation(self):
        records=[{'index':10,'group':'test','subject':'a'},{'index':20,'group':'test','subject':'b'}]
        grades={10:{'successes':2,'n':2,'samples':[{'correct':True}]*2},20:{'successes':0,'n':2,'samples':[{'correct':False}]*2}}
        result=summarize(records,grades,{'head':np.array([.8,.2])},{'head':np.array([1.,-1.])},1)['head']['groups']['test']
        np.testing.assert_allclose(result['forecast_error_ci95'],[0,0],atol=1e-15)
        self.assertAlmostEqual(result['auroc'],1.)

    def test_scoring_clip_does_not_change_benchmark_mean(self):
        records=[{'index':10,'group':'test'},{'index':20,'group':'test'}]
        grades={i:{'successes':1,'n':2,'samples':[{'correct':True},{'correct':False}]} for i in [10,20]}
        result=summarize(records,grades,{'head':np.array([.9999,.9999])},{'head':np.ones(2)},1)['head']['groups']['test']
        self.assertAlmostEqual(result['mean_raw_prediction'],.9999)
        self.assertAlmostEqual(result['predicted'],.995)
        self.assertTrue(np.isfinite(result['nll']))

if __name__=='__main__': unittest.main()
