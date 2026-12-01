import unittest
import numpy as np
from reader_core import reader_text,mixture,candidate_choice


class ReaderTests(unittest.TestCase):
    def test_complete_task_inside_separate_protocol(self):
        task="  Question\nA. first\nB. second\nAnswer: Let's think step by step."
        result=reader_text(task)
        self.assertIn('<solver_input>\n'+task+'\n</solver_input>',result)
        self.assertTrue(result.endswith('<success_prediction>'))

    def test_mixture_uses_probabilities_and_aligned_columns(self):
        p=np.array([[.1,.6,.9],[.2,.8,.5]])
        g=np.array([[1.,0,0],[0,.25,.75]])
        np.testing.assert_allclose(mixture(p,g),[.1,.575])
        np.testing.assert_allclose(mixture(p[:,::-1],g[:,::-1]),mixture(p,g))
        with self.assertRaises(AssertionError): mixture(p,g*2)

    def test_checkpoint_tie_can_keep_untrained_reader(self):
        rows=[dict(dev_subject_mae_pp=3.,epoch=1,lr=.001),dict(dev_subject_mae_pp=3.,epoch=0,lr=.01)]
        self.assertEqual(candidate_choice(rows)['epoch'],0)


if __name__=='__main__': unittest.main()
