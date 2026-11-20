"""Question-only LoRA value learning; all checkpoints stay on /runs."""
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scale_core import read_jsonl, scores, sha, utc, write_json


def load_base(protocol):
    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(protocol['model']['id'], revision=protocol['model']['revision'],
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').cuda()
    model.config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(protocol['model']['id'], revision=protocol['model']['revision'])
    return model, tokenizer


def batch(tokens, tokenizer):
    width = max(map(len, tokens)); pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    x = torch.full((len(tokens), width), pad, device='cuda', dtype=torch.long); mask = torch.zeros_like(x)
    for i, ids in enumerate(tokens): x[i, -len(ids):] = torch.tensor(ids, device='cuda'); mask[i, -len(ids):] = 1
    return {'input_ids': x, 'attention_mask': mask, 'position_ids': (mask.cumsum(-1)-1).clamp_min(0)}


class ValueHead(nn.Module):
    def __init__(self, mean, scale, w, b):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float32))
        self.linear = nn.Linear(len(mean), 1)
        with torch.no_grad():
            self.linear.weight.copy_(torch.as_tensor(w, dtype=torch.float32).reshape(1, -1))
            self.linear.bias.fill_(float(b))
    def forward(self, h):
        return self.linear((h.float()-self.mean)/self.scale).squeeze(-1)


def predict(model, head, tokens, tokenizer, size=8):
    model.eval(); head.eval(); predictions = []
    with torch.inference_mode():
        for off in range(0, len(tokens), size):
            h = model(**batch(tokens[off:off+size], tokenizer), use_cache=False).last_hidden_state[:, -1]
            predictions.extend(head(h).sigmoid().float().cpu().numpy())
    return np.asarray(predictions)


def extract(root, protocol, splits):
    root = Path(root); tag = 'fit' if splits == ['train', 'validation'] else 'test'; dest = root / f'features_{tag}.npz'
    if dest.exists(): return json.loads(dest.with_suffix('.json').read_text())
    start = time.monotonic(); model, tokenizer = load_base(protocol); model.eval()
    records = [r for r in read_jsonl(root / 'records.jsonl') if r['split'] in splits]
    ids = []; features = []
    with torch.inference_mode():
        for off in range(0, len(records), 16):
            rows = records[off:off+16]; tokens = [tokenizer.encode(r['prompt'], add_special_tokens=False) for r in rows]
            h = model(**batch(tokens, tokenizer), use_cache=False).last_hidden_state[:, -1].float().cpu().numpy()
            ids.extend(r['index'] for r in rows); features.append(h)
            if off % 512 == 0: print(json.dumps({'feature_questions': off+len(rows), 'total': len(records)}), flush=True)
    np.savez_compressed(dest, ids=np.array(ids), h=np.concatenate(features))
    meta = {'questions': len(ids), 'seconds': time.monotonic()-start, 'model': protocol['model'],
            'records_sha256': sha(root / 'records.jsonl'), 'feature': 'final RMS-normalized last prompt token, full 4096 dimensions, no generated answers'}
    write_json(dest.with_suffix('.json'), meta); return meta


def train(root, protocol, volume, smoke=False):
    from peft import LoraConfig, PeftModel, get_peft_model
    root = Path(root); work = root / 'smoke' if smoke else root / 'training'; work.mkdir(exist_ok=True)
    finished = work / 'result.json'
    if finished.exists(): return json.loads(finished.read_text())
    started = time.monotonic(); seed = protocol['seed']; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    all_records = read_jsonl(root / 'records.jsonl')
    labels = {r['index']: r for split in ['train', 'validation'] for r in json.loads((root / f'labels_{split}.json').read_text())['rows']}
    tr = [r for r in all_records if r['split'] == 'train']; va = [r for r in all_records if r['split'] == 'validation']
    if smoke: tr, va = tr[:32], va[:8]
    qt = np.array([labels[r['index']]['rate'] for r in tr]); qv = np.array([labels[r['index']]['rate'] for r in va])
    model, tokenizer = load_base(protocol)
    tt = [tokenizer.encode(r['prompt'], add_special_tokens=False) for r in tr]; vt = [tokenizer.encode(r['prompt'], add_special_tokens=False) for r in va]
    assert all(len(t) <= protocol['input_limit'] for t in tt+vt)
    if smoke:
        from sklearn.preprocessing import StandardScaler
        from scale_core import softlogistic
        model.eval(); h = []
        with torch.inference_mode():
            for off in range(0, len(tt), 8): h.append(model(**batch(tt[off:off+8], tokenizer), use_cache=False).last_hidden_state[:, -1].float().cpu().numpy())
        h = np.concatenate(h); scaler = StandardScaler().fit(h); lm = softlogistic(scaler.transform(h), qt, .001)
        arrays = {'mean': scaler.mean_, 'scale': scaler.scale_, 'w': lm.coef_[0], 'b': lm.intercept_[0]}
    else:
        with np.load(root / 'frozen_head.npz') as f: arrays = {k: f[k].copy() for k in ['mean', 'scale', 'w', 'b']}
    head = ValueHead(**arrays).cuda()
    before = predict(model, head, vt, tokenizer)
    config = protocol['lora']; latest = work / 'latest'; resume = None
    if (latest / 'state.pt').exists():
        model = PeftModel.from_pretrained(model, str(latest / 'adapter'), is_trainable=True)
        resume = torch.load(latest / 'state.pt', map_location='cpu', weights_only=False); head.load_state_dict(resume['head'])
    else:
        model = get_peft_model(model, LoraConfig(r=config['r'], lora_alpha=config['alpha'], lora_dropout=config['dropout'],
            target_modules=config['target_modules'], bias='none', init_lora_weights=True))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    trainable = [v for n, v in model.named_parameters() if v.requires_grad]
    assert trainable and all('lora_' in n for n, v in model.named_parameters() if v.requires_grad)
    optimizer = torch.optim.AdamW([{'params': trainable, 'lr': config['lr'], 'weight_decay': config['weight_decay']},
                                  {'params': list(head.parameters()), 'lr': config['head_lr'], 'weight_decay': config['weight_decay']}])
    initial = predict(model, head, vt, tokenizer)
    zero_error = float(np.max(np.abs(initial-before))) if resume is None else None
    if zero_error is not None: assert zero_error < 1e-5, zero_error
    state = {'step': 0, 'epoch': 0, 'next_batch': 0, 'best_nll': float('inf'), 'best_step': 0, 'history': []}
    if resume:
        optimizer.load_state_dict(resume['optimizer']); state.update(resume['progress'])
        torch.set_rng_state(resume['rng']); torch.cuda.set_rng_state(resume['cuda_rng'])
    micro = config['micro_batch']; accumulation = 1 if smoke else config['accumulation']; epochs = 1 if smoke else config['epochs']
    interval = 1 if smoke else config['eval_every_steps']; max_steps = 4 if smoke else math.ceil(len(tr)/micro/accumulation)*epochs
    def save(pred, metric, improved):
        temporary = work / 'latest.partial'
        if temporary.exists(): shutil.rmtree(temporary)
        temporary.mkdir(); model.save_pretrained(str(temporary / 'adapter'), save_embedding_layers=False)
        torch.save({'head': head.state_dict(), 'optimizer': optimizer.state_dict(), 'progress': state.copy(),
                    'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()}, temporary / 'state.pt')
        if latest.exists(): shutil.rmtree(latest)
        temporary.replace(latest)
        if improved:
            best = work / 'best'; temporary_best = work / 'best.partial'
            if temporary_best.exists(): shutil.rmtree(temporary_best)
            shutil.copytree(latest, temporary_best)
            if best.exists(): shutil.rmtree(best)
            temporary_best.replace(best)
            np.savez(work / 'validation_predictions.npz', ids=np.array([r['index'] for r in va]), p=pred, q=qv)
        write_json(work / 'progress.json', {'updated_utc': utc(), **state, 'validation': metric})
        volume.commit()
    if resume is None:
        metric = scores(initial, qv); state['best_nll'] = metric['nll']; state['history'].append({'step': 0, 'validation': metric})
        save(initial, metric, True)
    lora_gradient = state.get('max_lora_gradient_norm', 0.); loss_history = []
    for epoch in range(state['epoch'], epochs):
        order = np.random.default_rng(seed+epoch).permutation(len(tr)); slices = list(range(0, len(tr), micro))
        begin = state['next_batch'] if epoch == state['epoch'] else 0
        optimizer.zero_grad(set_to_none=True)
        for bi in range(begin, len(slices)):
            off = slices[bi]; ids = order[off:off+micro]; model.train(); head.train()
            h = model(**batch([tt[int(i)] for i in ids], tokenizer), use_cache=False).last_hidden_state[:, -1]
            logits = head(h); target = torch.tensor(qt[ids], device='cuda', dtype=torch.float32)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
            # Preserve an exact example mean, including a short final accumulation window.
            window_start = (bi//accumulation)*accumulation*micro
            window_examples = min(micro*accumulation, len(tr)-window_start)
            assert torch.isfinite(loss); (loss*len(ids)/window_examples).backward(); loss_history.append(float(loss.detach()))
            if (bi+1) % accumulation and bi+1 < len(slices): continue
            lora_gradient = max(lora_gradient, float(sum((v.grad.detach().float().square().sum() for v in trainable if v.grad is not None), torch.zeros((), device='cuda')).sqrt()))
            state['max_lora_gradient_norm'] = lora_gradient
            grad = nn.utils.clip_grad_norm_(trainable+list(head.parameters()), config['max_grad_norm']); assert torch.isfinite(grad)
            factor = min(1., (state['step']+1)/config['warmup_steps'])
            for group, lr in zip(optimizer.param_groups, [config['lr'], config['head_lr']]): group['lr'] = lr*factor
            optimizer.step(); optimizer.zero_grad(set_to_none=True); state['step'] += 1
            state['epoch'] = epoch; state['next_batch'] = bi+1
            if state['step'] % interval == 0 or bi+1 == len(slices) or state['step'] == max_steps:
                pred = predict(model, head, vt, tokenizer); metric = scores(pred, qv); improved = metric['nll'] < state['best_nll']-1e-6
                if improved: state['best_nll'] = metric['nll']; state['best_step'] = state['step']
                state['history'].append({'step': state['step'], 'epoch': epoch, 'recent_train_nll': float(np.mean(loss_history[-32:])), 'validation': metric})
                save(pred, metric, improved); print(json.dumps({'training_step': state['step'], 'best_step': state['best_step'], 'validation_nll': metric['nll'], 'best_nll': state['best_nll']}), flush=True)
            if state['step'] >= max_steps: break
        if state['step'] >= max_steps: break
        state['epoch'] = epoch+1; state['next_batch'] = 0
    assert lora_gradient > 0
    roundtrip = None
    if smoke:
        expected = predict(model, head, vt, tokenizer); base = model.unload()
        model = PeftModel.from_pretrained(base, str(latest / 'adapter'), is_trainable=True)
        restored = torch.load(latest / 'state.pt', map_location='cpu', weights_only=False); head.load_state_dict(restored['head'])
        actual = predict(model, head, vt, tokenizer); roundtrip = float(np.max(np.abs(expected-actual))); assert roundtrip < 1e-5
        with model.disable_adapter(): base_after = predict(model, ValueHead(**arrays).cuda(), vt, tokenizer)
        assert np.max(np.abs(base_after-before)) < 1e-5
        new_optimizer = torch.optim.AdamW([{'params': [v for v in model.parameters() if v.requires_grad]}, {'params': list(head.parameters())}])
        new_optimizer.load_state_dict(restored['optimizer'])
    result = {'completed_utc': utc(), 'smoke': smoke, 'seconds': time.monotonic()-started, 'steps': state['step'],
              'best_step': state['best_step'], 'best_validation_nll': state['best_nll'], 'lora_trainable_parameters': sum(v.numel() for v in trainable),
              'head_parameters': sum(v.numel() for v in head.parameters()), 'zero_initialization_prediction_error': zero_error,
              'max_observed_lora_gradient_norm': lora_gradient, 'checkpoint_prediction_roundtrip_error': roundtrip,
              'base_parameters_frozen': True, 'train_questions': len(tr), 'validation_questions': len(va),
              'history': state['history'], 'checkpoint_location': str(work / 'best')}
    write_json(finished, result); volume.commit(); return result


def predict_test(root, protocol, volume):
    import joblib
    from peft import PeftModel
    from public_core import prior_predictions
    from scale_core import calibrate, calibration
    root = Path(root); lockpath = root / 'PREDICTIONS_LOCK.json'
    if lockpath.exists():
        lock = json.loads(lockpath.read_text()); assert sha(root / 'test_predictions.npz') == lock['sha256']; return lock
    model_lock = json.loads((root / 'MODEL_LOCK.json').read_text())
    for name, expected in model_lock['sha256'].items(): assert sha(root / name) == expected
    all_records = read_jsonl(root / 'records.jsonl')
    records = [r for r in all_records if r['split'] == 'test']
    validation = [r for r in all_records if r['split'] == 'validation']
    model, tokenizer = load_base(protocol)
    tokens = [tokenizer.encode(r['prompt'], add_special_tokens=False) for r in records]
    with np.load(root / 'frozen_head.npz') as f: arrays = {k: f[k].copy() for k in ['mean', 'scale', 'w', 'b']}
    head = ValueHead(**arrays).cuda(); predictions = {'frozen': predict(model, head, tokens, tokenizer)}
    model = PeftModel.from_pretrained(model, str(root / 'training/best/adapter'))
    state = torch.load(root / 'training/best/state.pt', map_location='cpu', weights_only=False); head.load_state_dict(state['head'])
    predictions['lora'] = predict(model, head, tokens, tokenizer)
    baseline = json.loads((root / 'baselines.json').read_text()); predictions['constant'] = np.full(len(tokens), baseline['prior'])
    text = joblib.load(root / 'text_baseline.joblib'); predictions['tfidf'] = text['model'].predict_proba(text['vector'].transform([r['problem'] for r in records]))[:, 1]
    prior = json.loads((root / 'priors.json').read_text()); predictions.update(prior_predictions(records, prior))
    with np.load(root / 'validation_baselines.npz') as f: dev = {k: f[k].copy() for k in f.files}
    assert np.array_equal(dev['ids'], np.array([r['index'] for r in validation]))
    with np.load(root / 'training/validation_predictions.npz') as f:
        assert np.array_equal(f['ids'], dev['ids']); dev['lora'] = f['p'].copy()
    dev.update(prior_predictions(validation, prior))
    vd = np.array([r['domain'] for r in validation]); td = np.array([r['domain'] for r in records])
    params = {}
    for name in list(predictions):
        params[name] = {}; adjusted = np.empty(len(records))
        for domain in sorted(set(td)):
            vmask = vd == domain; tmask = td == domain
            pars = calibration(dev[name][vmask], dev['q'][vmask]); params[name][domain] = pars
            adjusted[tmask] = calibrate(predictions[name][tmask], pars)
        predictions[name+'_calibrated'] = adjusted
    np.savez(root / 'test_predictions.npz', ids=np.array([r['index'] for r in records]), **predictions)
    lock = {'created_utc': utc(), 'sha256': sha(root / 'test_predictions.npz'), 'public_test_outcomes_already_exist': True,
            'test_labels_used_for_fit_or_selection': False, 'calibration': 'Separate affine-logit fits on each domain validation partition only',
            'calibration_parameters': params, 'model_lock_sha256': sha(root / 'MODEL_LOCK.json')}
    write_json(lockpath, lock); volume.commit(); return lock
