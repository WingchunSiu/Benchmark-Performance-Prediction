"""Small, separately testable helpers for the endpoint diagnostic."""
import numpy as np


def positions(prompt_length, response_length):
    if prompt_length < 1 or response_length < 0:
        raise ValueError('Invalid replay lengths')
    return prompt_length - 1, prompt_length + response_length - 1


def combine(pre, post, length):
    """All inputs have already been transformed using training data only."""
    if pre.shape != post.shape or length.shape != (len(pre), 1):
        raise ValueError('Feature alignment mismatch')
    return {
        'prefill_plus_post': np.column_stack([pre, post]) / np.sqrt(2),
        'prefill_plus_length': np.column_stack([pre, np.sqrt(pre.shape[1])*length]) / np.sqrt(2),
    }


def binary_metrics(y, p):
    p = np.clip(np.asarray(p), 1e-6, 1-1e-6)
    y = np.asarray(y)
    return {'nll': -y*np.log(p)-(1-y)*np.log1p(-p),
            'brier': (p-y)**2, 'accuracy': ((p >= .5) == y).astype(float)}
