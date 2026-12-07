"""Dedicated predictor protocol; full official task remains quoted as input."""
import numpy as np

INSTRUCTION = ('Estimate whether the target solver will pass the task under the specified answering policy. '
               'Do not answer the task. Read the complete solver input and predict its eventual success.')
POLICY = 'model=Qwen3-1.7B; temperature=0; max_new_tokens=2048; thinking=false; input=raw_completion; max_context=4096; stop=Question:'


def reader_text(text, policy=POLICY):
    if not isinstance(text,str) or not text:
        raise ValueError('Complete nonempty solver text required')
    return (f'<instruction>\n{INSTRUCTION}\n</instruction>\n'
            f'<solver_policy>\n{policy}\n</solver_policy>\n'
            f'<solver_input>\n{text}\n</solver_input>\n<success_prediction>')


def mixture(expert_probabilities, gate_probabilities):
    p,g=np.asarray(expert_probabilities),np.asarray(gate_probabilities)
    assert p.shape==g.shape and p.ndim==2
    assert np.isfinite(p).all() and np.isfinite(g).all()
    assert (p>=0).all() and (p<=1).all() and (g>=0).all()
    assert np.allclose(g.sum(1),1,atol=1e-7)
    return (p*g).sum(1)


def candidate_choice(rows):
    return min(rows,key=lambda r:(r['dev_subject_mae_pp'],r.get('epoch',0),r.get('lr',0),r.get('c',0),r.get('gate_c',0)))
