"""Small MLP and R-Drop refinement for benchmark-specific success prediction."""
import copy
import time

import numpy as np
import torch
from torch import nn

from metrics import macro_nll


class SuccessMLP(nn.Module):
    def __init__(self, dimension, width=256, dropout=.3):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(dimension, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, 1))

    def forward(self, x):
        return self.network(x).squeeze(-1)


def symmetric_kl_logits(first, second):
    p, q = first.sigmoid(), second.sigmoid()
    log_p, log_q = nn.functional.logsigmoid(first), nn.functional.logsigmoid(second)
    log_np, log_nq = nn.functional.logsigmoid(-first), nn.functional.logsigmoid(-second)
    pq = p * (log_p - log_q) + (1 - p) * (log_np - log_nq)
    qp = q * (log_q - log_p) + (1 - q) * (log_nq - log_np)
    return .5 * (pq + qp)


def predict(model, x, indices, batch_size=1024):
    model.eval()
    values = []
    with torch.inference_mode():
        for offset in range(0, len(indices), batch_size):
            values.append(model(x[indices[offset:offset + batch_size]]).sigmoid().cpu().numpy())
    return np.concatenate(values).astype(np.float64)


def fit_mlp(x, y, train, dev, query, weights, dev_groups, config, seed, rdrop):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SuccessMLP(x.shape[1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=config['weight_decay'])
    best_score = float('inf')
    best_epoch = 0
    best_state = None
    trace = []
    started = time.monotonic()
    for epoch in range(100):
        model.train()
        order = rng.permutation(train)
        losses = []
        for offset in range(0, len(order), 128):
            indices = order[offset:offset + 128]
            local_weights = weights[indices]
            optimizer.zero_grad(set_to_none=True)
            first = model(x[indices])
            loss = (nn.functional.binary_cross_entropy_with_logits(first, y[indices], reduction='none')
                    * local_weights).mean()
            if rdrop:
                second = model(x[indices])
                loss = loss + (nn.functional.binary_cross_entropy_with_logits(second, y[indices], reduction='none')
                               * local_weights).mean()
                loss = loss + config['alpha'] * (symmetric_kl_logits(first, second) * local_weights).mean()
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
        dev_prediction = predict(model, x, dev)
        score = macro_nll(y[dev].cpu().numpy(), dev_prediction, dev_groups)
        trace.append({'epoch': epoch + 1, 'train_loss': float(np.mean(losses)), 'dev_nll': score})
        if score < best_score - 1e-7:
            best_score = score
            best_epoch = epoch + 1
            best_state = copy.deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})
        elif epoch + 1 - best_epoch >= 10:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    prediction = predict(model, x, query)
    return {'prediction': prediction, 'state': best_state,
            'fit': {'selected_epoch': best_epoch, 'dev_nll': best_score, 'trace': trace,
                    'seconds': time.monotonic() - started,
                    'trainable_parameters': sum(parameter.numel() for parameter in model.parameters())}}
