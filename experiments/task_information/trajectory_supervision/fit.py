"""Historical assistant-token training and locked, answer-free prediction."""

import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from data import EXEC, REVISION, load, read, sha
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parent
FILES = ('data.py', 'fit.py', 'scoring.py', 'protocol.json', 'remote.py')


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def config():
    return read(CODE / 'protocol.json')


def hashes():
    return {name: sha(CODE / name) for name in FILES}


def digest(indices):
    return hashlib.sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()


def nll(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def split(records, opts):
    source = [r['index'] for r in records if r['role'] == 'train']
    dev = np.array([r['index'] for r in records if r['role'] == 'dev'])
    query = np.array([r['index'] for r in records if r['role'] == 'query'])
    supports = {f: [r['index'] for r in records if r['family'] == f and r['role'] == 'support']
                for f in ('ifeval', 'ifbench')}
    sizes = opts['fit_pool']
    assert len(source) == sizes['mmlu_train'] and len(dev) == sizes['mmlu_dev']
    assert all(len(ids) == sizes[f + '_support'] for f, ids in supports.items())
    assert Counter(records[i]['suite'] for i in query) == opts['queries']
    cases = {name: np.array(source + [i for f in families for i in supports[f]])
             for name, families in opts['conditions'].items()}
    assert all(not (set(train) & (set(dev) | set(query))) for train in cases.values())
    return cases, dev, query


def family_weights(records, indices):
    values = [records[i]['family'] for i in indices]
    counts = Counter(values)
    return np.array([len(values) / (len(counts) * counts[f]) for f in values], dtype=np.float32)


def policy_features(records):
    policies = [r['payload']['generation_policy'] for r in records]
    return np.array([[p['temperature'], np.log2(p['max_new_tokens']) / 13, int(p['thinking'])]
                     for p in policies], dtype=np.float32)


def readout(hidden, policies, y, groups, train, dev, query, weights):
    scale = StandardScaler().fit(hidden[train])
    x = np.column_stack((scale.transform(hidden), policies))
    trials = []
    with threadpool_limits(limits=4):
        for c in (.0001, .001, .01):
            model = LogisticRegression(C=c * 600 / len(train), max_iter=3000, tol=1e-5)
            model.fit(x[train], y[train], sample_weight=weights)
            costs = nll(y[dev], model.predict_proba(x[dev])[:, 1])
            score = np.mean([costs[groups[dev] == g].mean() for g in sorted(set(groups[dev]))])
            trials.append((float(score), c, model))
        score, c, model = min(trials, key=lambda t: t[0])
        p = model.predict_proba(x[query])[:, 1]
    params = {'mean': np.asarray(scale.mean_), 'scale': np.asarray(scale.scale_),
              'coef': np.asarray(model.coef_), 'bias': np.asarray(model.intercept_)}
    return p, params, {'source_dev_nll': score, 'c_ref': c,
                       'dev_c_grid': {str(cc): value for value, cc, _ in trials}}


def shuffled_donors(train, records, traces, y, response, seed):
    """Rotate within small nearby-length strata of the same origin/subject/outcome."""
    rng = np.random.default_rng(seed + 779)
    by = defaultdict(list)
    for i in train:
        by[traces[i].origin, records[i]['group'], int(y[i])].append(int(i))
    donor = {int(i): int(i) for i in train}
    for group in sorted(by):
        indices = sorted(by[group], key=lambda i: (len(response[i]), i))
        for offset in range(0, len(indices), 16):
            block = indices[offset:offset + 16]
            if len(block) == 1 and offset:
                # Insert the trailing singleton in the preceding permutation cycle.
                a, b = indices[offset - 1], block[0]
                donor[a], donor[b] = b, donor[a]
            elif len(block) >= 2:
                order = rng.permutation(block).tolist()
                donor.update(zip(order, order[1:] + order[:1], strict=True))
    assert set(donor) == set(donor.values()) == set(train)
    return donor


def batches(indices, lengths, opts):
    batch = []
    maximum = 0
    for i in indices:
        length = lengths[i]
        if batch and (len(batch) == opts['max_batch_rows'] or
                      max(length, maximum) * (len(batch) + 1) > opts['max_padded_tokens']):
            yield batch
            batch, maximum = [], 0
        batch.append(i)
        maximum = max(maximum, length)
    if batch:
        yield batch


def pack(torch, batch, prompt, response, donor, padded_token):
    from torch.nn.utils.rnn import pad_sequence  # pyright: ignore[reportMissingImports]

    sequences = [prompt[i] + (response[donor[i]] if donor is not None else []) for i in batch]
    x = pad_sequence([torch.tensor(t, dtype=torch.long) for t in sequences], batch_first=True,
                     padding_value=padded_token).to('cuda')
    sizes = torch.as_tensor([len(t) for t in sequences], device='cuda')
    offsets = torch.as_tensor([len(prompt[i]) - 1 for i in batch], device='cuda')
    pos = torch.arange(x.shape[1], device='cuda')
    mask = pos[None, :] < sizes[:, None]
    return x, mask, offsets


def transformer(model):
    return model.get_base_model() if hasattr(model, 'get_base_model') else model


def forward(model, torch, batch, prompt, response, donor, pad):
    x, attn, offsets = pack(torch, batch, prompt, response, donor, pad)
    core = transformer(model)
    h = core.model(input_ids=x, attention_mask=attn, use_cache=False).last_hidden_state
    hv = h[torch.arange(len(batch), device='cuda'), offsets].float()
    text = None
    if donor is not None:
        # The last prompt position predicts the first assistant token. There is
        # no prompt-side CE, no padding CE and no synthetic EOS target.
        pred = (torch.arange(x.shape[1] - 1, device='cuda')[None, :] >= offsets[:, None]) & attn[:, 1:]
        if pred.any():
            logits = core.lm_head(h[:, :-1][pred])
            value = torch.nn.functional.cross_entropy(logits.float(), x[:, 1:][pred], reduction='none')
            text = torch.zeros_like(x[:, 1:], dtype=torch.float32).masked_scatter(pred, value)
            text = text.sum(dim=1) / pred.sum(dim=1).clamp_min(1)
    return hv, text


def training_order(train, upper_bound, opts):
    rng = np.random.default_rng(opts['seed'])
    order = sorted(train.tolist(), key=lambda i: (upper_bound[i], rng.random()))
    size = opts['effective_rows']
    steps = [order[i:i + size] for i in range(0, len(order), size)]
    return [steps[i] for i in rng.permutation(len(steps))]


def tune(model, torch, name, obj, steps, prompt, response, donor, upper_bound, pad,
         policies, labels, weights, opts):
    torch.manual_seed(opts['seed'])
    model.train()
    head = torch.nn.Linear(transformer(model).config.hidden_size + policies.shape[1], 1, device='cuda')
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    adapters = [p for p in model.parameters() if p.requires_grad]
    assert adapters
    trainable = adapters + (list(head.parameters()) if obj['outcome_bce'] else [])
    optimizer = torch.optim.AdamW(trainable, lr=opts['learning_rate'], weight_decay=0)
    # Give the zero-initialized readout a useful step size without increasing adapter LR.
    if obj['outcome_bce']:
        optimizer.param_groups[0]['params'] = adapters
        optimizer.add_param_group({'params': list(head.parameters()), 'lr': 0.001})
    donor = donor if obj['assistant_ce'] else None
    started = time.monotonic()
    total_loss = 0.
    assert opts['epochs'] == 1
    for k, step in enumerate(steps, 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = torch.zeros((), device='cuda')
        for batch in batches(step, upper_bound, opts):
            h, text = forward(model, torch, batch, prompt, response, donor, pad)
            loss = torch.zeros(len(batch), device='cuda')
            if text is not None:
                loss = loss + obj['assistant_ce'] * text
            if obj['outcome_bce']:
                x = torch.cat([h, policies[batch]], dim=1)
                bce = torch.nn.functional.binary_cross_entropy_with_logits(head(x)[:, 0], labels[batch], reduction='none')
                loss = loss + obj['outcome_bce'] * bce
            if loss.requires_grad:
                cost = (loss * weights[batch]).sum() / len(step)
                cost.backward()
                step_loss += cost.detach()
        torch.nn.utils.clip_grad_norm_(trainable, opts['gradient_norm'], error_if_nonfinite=True)
        optimizer.step()
        total_loss += step_loss.item()
        if k in (1, len(steps)) or k % 32 == 0:
            print(f'{name} step {k}/{len(steps)} mean_weighted_loss={total_loss / k:.4f} '
                  f'elapsed={time.monotonic() - started:.1f}s', flush=True)
    return {'train_weighted_loss': total_loss / len(steps), 'train_seconds': time.monotonic() - started,
            'optimizer_steps': len(steps), 'trainable_adapter_parameters': sum(p.numel() for p in adapters)}


def inference(model, torch, indices, prompt, response, pad, opts):
    model.eval()
    use_text = response is not None
    lengths = {i: len(prompt[i]) + (len(response[i]) if use_text else 0) for i in indices}
    donor = {i: i for i in indices} if use_text else None
    ordered = sorted(indices, key=lengths.__getitem__)
    out, ce, used = [], [], []
    with torch.inference_mode():
        for batch in batches(ordered, lengths, opts):
            h, loss = forward(model, torch, batch, prompt, response, donor, pad)
            out.append(h.cpu().numpy())
            used.extend(batch)
            if use_text:
                ce.append(np.zeros(len(batch)) if loss is None else loss.cpu().numpy())
    assert not use_text or len(indices) == sum(len(e) for e in ce)
    reverse = {i: j for j, i in enumerate(used)}
    at = [reverse[i] for i in indices]
    return np.concatenate(out)[at], (np.concatenate(ce)[at] if use_text else None)


def run(commit):
    import torch  # pyright: ignore[reportMissingImports]
    from peft import LoraConfig, get_peft_model  # pyright: ignore[reportMissingImports]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # pyright: ignore[reportMissingImports]

    cfg = config()
    opts = cfg['train']
    assert cfg['revision'] == REVISION
    root = Path(cfg['run'])
    root.mkdir(parents=True, exist_ok=True)
    final = root / 'prediction_lock.json'
    if final.exists():
        old = read(final)
        assert old['code'] == hashes() and old['prediction_sha256'] == sha(root / 'predictions.npz')
        return old
    records, y, traces, lineage = load()
    cases, dev, query = split(records, cfg)
    assert set(traces).isdisjoint(query) and np.isnan(y[query]).all()
    assert set(traces) == set(dev) | set().union(*map(set, cases.values()))
    token = AutoTokenizer.from_pretrained(cfg['target'], revision=REVISION, local_files_only=True)
    pad = token.pad_token_id
    assert isinstance(pad, int)
    texts = [r['payload']['task']['text'] for r in records]
    prompt = token(texts, add_special_tokens=False, truncation=False)['input_ids']
    for i, trace in traces.items():
        assert tuple(prompt[i]) == trace.prompt_tokens, ('cached generation token mismatch', i)
    raw_answers = token([traces[i].response for i in sorted(traces)], add_special_tokens=False,
                        truncation=False)['input_ids']
    response = {i: t[:opts['answer_token_cap']] for i, t in zip(sorted(traces), raw_answers, strict=True)}
    lengths = [len(t) for t in prompt]
    assert min(lengths) > 0
    scopes = {'prompt_tokens_max': max(lengths), 'historical_prompt_ids_verified': len(traces),
              'assistant_tokens_unclipped': sum(map(len, raw_answers)),
              'assistant_tokens_used': sum(map(len, response.values())),
              'assistant_rows_clipped': sum(len(t) > opts['answer_token_cap'] for t in raw_answers),
              'assistant_rows_empty': sum(not t for t in raw_answers),
              'response_length_quantiles': np.quantile(list(map(len, raw_answers)), [0, .5, .9, .99, 1]).tolist()}
    registration = {'code': hashes(), 'lineage': lineage, 'scope': scopes,
                    'train_indices_sha256': {k: digest(v) for k, v in cases.items()},
                    'dev_sha256': digest(dev), 'query_order_sha256': digest(query),
                    'expected_prediction_vectors': len(cases) * len(cfg['methods'])}
    path = root / 'registration.json'
    if path.exists():
        assert registration == {k: v for k, v in read(path).items() if k != 'registered_unix'}
    else:
        write(path, {'registered_unix': time.time(), **registration})
        commit()
    print(json.dumps(scopes), flush=True)
    groups = np.array([r['group'] for r in records])
    policy = policy_features(records)
    policies = torch.as_tensor(policy, device='cuda')
    labels = torch.as_tensor(y.astype(np.float32), device='cuda')
    base_features = np.load(EXEC / 'solver.npy').astype(np.float32)
    variants = tuple(cfg['methods'])
    all_indices = list(range(len(records)))
    pred, info = {}, {}
    base_model = AutoModelForCausalLM.from_pretrained(cfg['target'], revision=REVISION, local_files_only=True,
                                                      torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    base_model.to('cuda')
    assert max(lengths) < base_model.config.max_position_embeddings
    sample = sorted(dev, key=lambda i: lengths[i])[len(dev) // 2:len(dev) // 2 + 8]
    base_h, _ = inference(base_model, torch, sample, prompt, None, pad, opts)
    old_h = base_features[sample]
    cosine = (base_h * old_h).sum(1) / (np.linalg.norm(base_h, axis=1) * np.linalg.norm(old_h, axis=1))
    assert float(cosine.min()) > .99, cosine
    boundary, _ = inference(base_model, torch, sample, prompt, response, pad, opts)
    cosine_boundary = (base_h * boundary).sum(1) / (np.linalg.norm(base_h, axis=1) * np.linalg.norm(boundary, axis=1))
    # Changing the sequence shape can change BF16 kernel rounding. Verify
    # causality separately with different suffix content in the same shape.
    assert float(cosine_boundary.min()) > .999, cosine_boundary
    replacement = {i: [(t + 1) % base_model.config.vocab_size for t in response[i]] for i in sample}
    alternate_boundary, _ = inference(base_model, torch, sample, prompt, replacement, pad, opts)
    np.testing.assert_array_equal(boundary, alternate_boundary)
    _, base_ce = inference(base_model, torch, list(dev), prompt, response, pad, opts)
    assert base_ce is not None
    check = {'min_cosine_vs_existing_exact_prefill': float(cosine.min()),
             'min_causal_boundary_cosine_with_answer': float(cosine_boundary.min()),
             'same_shape_boundary_exact_under_suffix_replacement': True,
             'base_dev_assistant_ce': float(base_ce.mean()), 'device': torch.cuda.get_device_name(0)}
    print(json.dumps(check), flush=True)
    lora = LoraConfig(r=opts['rank'], lora_alpha=opts['alpha'], target_modules=opts['modules'],
                     lora_dropout=0, bias='none')
    for case, train in cases.items():
        current = root / case
        current.mkdir(exist_ok=True)
        weight = family_weights(records, train)
        w = np.zeros(len(records), dtype=np.float32)
        w[train] = weight
        train_weights = torch.as_tensor(w, device='cuda')
        identity = {i: i for i in train}
        shuffled = shuffled_donors(train, records, traces, y, response, opts['seed'])
        moved = np.mean([i != j for i, j in shuffled.items()])
        changed = np.mean([response[i] != response[j] for i, j in shuffled.items()])
        assert moved > .95
        upper_bound = {i: lengths[i] + max(len(response[i]), len(response[shuffled[i]])) for i in train}
        steps = training_order(train, upper_bound, opts)
        info[case] = {'train_n': len(train), 'shuffle_row_fraction': float(moved),
                      'shuffle_changed_token_sequence_fraction': float(changed), 'methods': {}}
        for name in variants:
            artifact = current / name
            artifact.mkdir(exist_ok=True)
            progress = artifact / 'completed.json'
            ppath = artifact / 'prediction.npy'
            if progress.exists():
                details = read(progress)
                assert details['prediction_sha256'] == sha(ppath)
                p = np.load(ppath)
            else:
                obj = cfg['methods'][name]
                details = {'dev_assistant_ce': check['base_dev_assistant_ce']}
                hidden = base_features
                if obj['updates']:
                    torch.manual_seed(opts['seed'])
                    model = get_peft_model(base_model, lora)
                    details.update(tune(model, torch, case + '/' + name, obj, steps, prompt, response,
                                        shuffled if name == 'sft_shuffled' else identity, upper_bound, pad,
                                        policies, labels, train_weights, opts))
                    start = time.monotonic()
                    hidden, _ = inference(model, torch, all_indices, prompt, None, pad, opts)
                    details['prompt_only_extraction_seconds'] = time.monotonic() - start
                    _, dev_ce = inference(model, torch, list(dev), prompt, response, pad, opts)
                    assert dev_ce is not None
                    details['dev_assistant_ce'] = float(dev_ce.mean())
                    model.save_pretrained(artifact / 'adapter')
                    np.save(artifact / 'features.npy', hidden)
                    base_model = model.unload()  # Restore the same non-merged base for the next arm.
                    del model
                p, params, rinfo = readout(hidden, policy, y, groups, train, dev, query, weight)
                details.update(rinfo)
                np.savez(artifact / 'readout.npz', **params)
                np.save(ppath, p)
                details['prediction_sha256'] = sha(ppath)
                write(progress, details)
                commit()
            info[case]['methods'][name] = details
            assert len(p) == len(query) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
            pred[f'{case}__{name}'] = p
            print(json.dumps({'case': case, 'method': name, **details}), flush=True)
    assert len(pred) == registration['expected_prediction_vectors']
    np.savez(root / 'predictions.npz', **pred)
    result = {'locked_unix': time.time(), 'code': hashes(), 'registration_sha256': sha(path),
              'prediction_sha256': sha(root / 'predictions.npz'), 'query_order_sha256': digest(query),
              'query_outcome_file_opened': False, 'new_answer_generation': False,
              'prediction_vectors': len(pred), 'fit_checks': check, 'scope': scopes, 'fits': info}
    write(final, result)
    commit()
    return result
