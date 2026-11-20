"""Small difficulty models and a source-outcome-trained full-task encoder."""
import copy
import time

import numpy as np
import torch
from torch import nn


class FullTaskEncoder(nn.Module):
    def __init__(self, encoder, adaptation=None):
        super().__init__()
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(
            encoder['model'], revision=encoder['revision'], torch_dtype=torch.bfloat16,
            attn_implementation='sdpa', reference_compile=False)
        if adaptation:
            from peft import LoraConfig, get_peft_model
            self.backbone = get_peft_model(self.backbone, LoraConfig(
                r=adaptation['lora_rank'], lora_alpha=adaptation['lora_alpha'],
                lora_dropout=adaptation['lora_dropout'], target_modules=adaptation['target_modules'], bias='none'))
        self.head = nn.Linear(encoder['hidden_size'], 1)

    def forward(self, batch, features=False):
        h = self.backbone(**batch).last_hidden_state.float()
        mask = batch['attention_mask'].unsqueeze(-1)
        x = (h * mask).sum(1) / mask.sum(1)
        return x if features else self.head(x).squeeze(-1)


def token_batch(tokens, indices, pad):
    width = max(len(tokens[i]) for i in indices)
    ids = torch.full((len(indices), width), pad, dtype=torch.long, device='cuda')
    mask = torch.zeros_like(ids)
    for j, i in enumerate(indices):
        ids[j, :len(tokens[i])] = torch.as_tensor(tokens[i], device='cuda')
        mask[j, :len(tokens[i])] = 1
    return {'input_ids': ids, 'attention_mask': mask}


def encoder_predict(model, tokens, indices, pad, batch_size=8, features=False):
    model.eval()
    result = []
    with torch.inference_mode():
        for off in range(0, len(indices), batch_size):
            result.append(model(token_batch(tokens, indices[off:off + batch_size], pad),
                                features=features).float().cpu().numpy())
    return np.concatenate(result)


def trainable_state(model):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {n: v.detach().cpu().clone() for n, v in model.state_dict().items() if n in names}


def load_trainable(model, state):
    result = model.load_state_dict(state, strict=False)
    assert not result.unexpected_keys
    assert all(not p.requires_grad or name in state for name, p in model.named_parameters())


class DifficultyReader(nn.Module):
    def __init__(self, dimension, policy_dimension, config, *, memory=False, solver_dimension=0, prior=.5):
        super().__init__()
        width = config['width']
        self.task = nn.Sequential(nn.Linear(dimension, width), nn.GELU(), nn.LayerNorm(width))
        self.solver = nn.Sequential(nn.Linear(solver_dimension, width), nn.GELU(), nn.LayerNorm(width)) if solver_dimension else None
        out_dimension = width * (2 if self.solver is not None else 1) + policy_dimension
        self.readout = nn.Sequential(nn.Dropout(config['dropout']), nn.Linear(out_dimension, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.constant_(self.readout[-1].bias, float(np.log(prior / (1 - prior))))
        self.memory = memory
        if memory:
            self.gate = nn.Parameter(torch.tensor(float(config['history_gate_initial_logit'])))
            self.log_temperature = nn.Parameter(torch.tensor(float(np.log(config['history_temperature']))))
            self.prior_strength = config['history_prior_strength']

    def representation(self, task, policy, solver=None):
        parts = [self.task(task)]
        if self.solver is not None:
            parts.append(self.solver(solver))
        return torch.cat(parts + [policy], dim=-1)

    def forward(self, task, policy, solver=None, history=None, exclude=None):
        q = self.representation(task, policy, solver)
        z = self.readout(q).squeeze(-1)
        if self.memory:
            assert history is not None
            ht, hp, hs, hy, hw = history
            key = self.representation(ht, hp, hs)
            sim = nn.functional.normalize(q, dim=-1) @ nn.functional.normalize(key, dim=-1).T
            temperature = self.log_temperature.exp().clamp(.02, 2)
            scores = sim / temperature + hw.log()[None, :]
            if exclude is not None:
                scores = scores.masked_fill(exclude, -torch.inf)
            attention = scores.softmax(-1)
            assert torch.isfinite(attention).all()
            # Smooth using effective neighbor count, so a nearly one-hot match is not certain.
            effective_n = 1 / attention.square().sum(-1)
            local_mean = attention @ hy
            if exclude is None:
                prior = (hw * hy).sum() / hw.sum()
            else:
                allowed = (~exclude).to(hw.dtype) * hw[None, :]
                assert torch.all(allowed.sum(-1) > 0)
                prior = (allowed @ hy) / allowed.sum(-1)
            local = (effective_n * local_mean + self.prior_strength * prior) / (effective_n + self.prior_strength)
            correction = torch.logit(local.clamp(1e-5, 1 - 1e-5)) - torch.logit(prior.clamp(1e-5, 1 - 1e-5))
            z = z + self.gate.sigmoid() * correction
        return z


def fit_reader(model, task, policy, solver, y, train, dev, dev_groups, task_ids, weights, config, seed):
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    history = (task[train], policy[train], solver[train] if solver is not None else None,
               y[train], weights)
    group_ids = np.asarray(task_ids)
    best_score = float('inf')
    best_state = None
    trace = []
    started = time.monotonic()
    for epoch in range(config['epochs']):
        model.train()
        order = rng.permutation(len(train))
        losses = []
        for off in range(0, len(order), config['batch_size']):
            local = order[off:off + config['batch_size']]
            ii = train[local]
            exclude = torch.as_tensor(group_ids[ii, None] == group_ids[train][None, :], device=task.device)
            optimizer.zero_grad(set_to_none=True)
            z = model(task[ii], policy[ii], solver[ii] if solver is not None else None,
                      history=history if model.memory else None, exclude=exclude if model.memory else None)
            loss = (nn.functional.binary_cross_entropy_with_logits(z, y[ii], reduction='none') * weights[local]).mean()
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'])
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            # Recompute history keys after each update; source dev never enters memory.
            z = model(task[dev], policy[dev], solver[dev] if solver is not None else None,
                      history=history if model.memory else None)
            values = nn.functional.binary_cross_entropy_with_logits(z, y[dev], reduction='none').cpu().numpy()
        score = float(np.mean([values[dev_groups == g].mean() for g in sorted(set(dev_groups))]))
        trace.append({'epoch': epoch + 1, 'train_loss': float(np.mean(losses)), 'source_dev_macro_nll': score})
        if score < best_score - 1e-7:
            best_score = score
            best_epoch = epoch + 1
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        elif epoch + 1 - best_epoch >= config['patience']:
            break
    model.load_state_dict(best_state)
    model.eval()
    return {'seconds': time.monotonic() - started, 'selected_epoch': best_epoch,
            'source_dev_macro_nll': best_score, 'trace': trace,
            'trainable_parameters': sum(p.numel() for p in model.parameters())}
