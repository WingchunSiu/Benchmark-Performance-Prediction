"""Pinned outcome ingestion, leakage-safe splits, and held-out evaluation."""
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scale_core import digest, read_jsonl, scores, sha, utc, write_json, calibration, calibrate


def canonical_stem(prompt, domain):
    body = prompt.split('\n\n\n', 1)[-1] if domain == 'mmlu' else prompt
    body = re.sub(r'^Question:\s*', '', body).strip()
    body = re.sub(r'\s*Answer:\s*$', '', body)
    stem = re.split(r'\nA\.\s', body, maxsplit=1)[0]
    key = re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', stem)).strip().casefold()
    assert key, 'Empty canonical question'
    return stem, key


def prepare(root, protocol):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    if (root/'manifest.json').exists():
        m = json.loads((root/'manifest.json').read_text())
        assert m['protocol_sha256'] == digest(protocol) and m['records_sha256'] == sha(root/'records.jsonl')
        for s, h in m['label_sha256'].items(): assert sha(root/f'labels_{s}.json') == h
        return m
    tokenizer = AutoTokenizer.from_pretrained(protocol['model']['id'], revision=protocol['model']['revision'])
    groups = defaultdict(list); source_stats = {}
    for domain, source in protocol['sources'].items():
        path = Path(hf_hub_download(source['id'], 'graded_dataset_generations.jsonl', repo_type='dataset', revision=source['revision'], cache_dir='/runs/gcm-audit-v1/raw_cache'))
        assert sha(path) == source['sha256']
        raw = read_jsonl(path)
        source_stats[domain] = {'rows': len(raw), 'bytes': path.stat().st_size, 'sha256': sha(path)}
        for i, r in enumerate(raw):
            assert r['is_correct'] in ['yes','no'] and r['split'] in ['train','calibration','test']
            assert isinstance(r['input_prompt'], str) and r['input_prompt'].strip()
            stem, key = canonical_stem(r['input_prompt'], domain)
            groups[key].append({'domain': domain, 'source_row': i, 'raw': r, 'stem': stem, 'key': key})
    kept = []; discarded = defaultdict(Counter); cross_groups = 0; within_groups = 0
    for key, group in groups.items():
        if len({r['raw']['split'] for r in group}) > 1:
            cross_groups += 1
            for r in group: discarded[r['domain']]['cross_split_stem'] += 1
            continue
        # The selection key depends on source row identity and seed, never label/response.
        chosen = min(group, key=lambda r: digest([protocol['seed'], r['domain'], r['source_row']]))
        kept.append(chosen)
        if len(group) > 1: within_groups += 1
        for r in group:
            if r is not chosen: discarded[r['domain']]['within_split_duplicate'] += 1
    rng = np.random.default_rng(protocol['seed']); splitmap = {'train':'train','calibration':'validation','test':'test'}
    records = []; labels = defaultdict(list); counts = defaultdict(Counter); token_lengths = []
    for split in ['train','validation','test']:
        rows = [r for r in kept if splitmap[r['raw']['split']] == split]
        for j in rng.permutation(len(rows)):
            item = rows[int(j)]; raw = item['raw']; domain = item['domain']
            prompt = tokenizer.apply_chat_template([{'role':'user','content':raw['input_prompt']}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            n = len(tokenizer.encode(prompt, add_special_tokens=False)); assert n <= protocol['input_limit']
            subject = raw.get('subject')
            if isinstance(subject, list): subject = '|'.join(str(x) for x in subject)
            record = {'index':len(records), 'split':split, 'source_index':f"{domain}:{item['source_row']}",
                'group_id':hashlib.sha256(item['key'].encode()).hexdigest(), 'domain':domain, 'subject':f'{domain}:{subject}',
                'raw_question':item['stem'], 'problem':raw['input_prompt'], 'prompt':prompt, 'input_tokens':n, 'samples':1}
            y = int(raw['is_correct']=='yes'); records.append(record); token_lengths.append(n)
            labels[split].append({'index':record['index'], 'split':split, 'domain':domain, 'subject':record['subject'], 'rate':float(y),
                'samples':[{'label':y,'method':'published_is_correct','finish_reason':'not_published','tokens':None}]})
            counts[split+':'+domain]['success' if y else 'failure'] += 1
    assert len({r['group_id'] for r in records}) == len(records)
    assert len({r['source_index'] for r in records}) == len(records)
    # Predictor records deliberately exclude all three target/answer columns.
    assert all(not {'is_correct','cleaned_model_completion','correct_answer'} & r.keys() for r in records)
    (root/'records.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    for split, rows in labels.items():
        write_json(root/f'labels_{split}.json', {'rows':rows,'questions':len(rows),'answers':len(rows),
            'question_mean_success':float(np.mean([r['rate'] for r in rows]))})
    write_json(root/'protocol.json', protocol)
    m = {'created_utc':utc(), 'protocol_sha256':digest(protocol), 'records_sha256':sha(root/'records.jsonl'),
        'label_sha256':{s:sha(root/f'labels_{s}.json') for s in labels}, 'sources':source_stats,
        'questions':len(records), 'splits':dict(Counter(r['split'] for r in records)),
        'domain_split_counts':{k:dict(v) for k,v in counts.items()}, 'discarded':{k:dict(v) for k,v in discarded.items()},
        'quarantined_cross_split_groups':cross_groups, 'deduplicated_within_split_groups':within_groups,
        'remaining_cross_split_stems':0, 'max_input_tokens':max(token_lengths),
        'selection_uses_outcome':False, 'original_split_preserved':True, 'new_generation_answers':0}
    write_json(root/'manifest.json',m); return m


def fit_priors(root, protocol):
    root=Path(root); records=read_jsonl(root/'records.jsonl')
    lab={r['index']:r['rate'] for r in json.loads((root/'labels_train.json').read_text())['rows']}
    tr=[r for r in records if r['split']=='train']; global_p=float(np.mean(list(lab.values())))
    def table(field, strength, fallback):
        values=defaultdict(list)
        for r in tr: values[r[field]].append(lab[r['index']])
        return {k:(sum(v)+strength*fallback(k))/(len(v)+strength) for k,v in values.items()}
    domain=table('domain',2,lambda _:global_p)
    subject=table('subject',protocol['subject_prior_strength'],lambda k:domain[k.split(':',1)[0]])
    out={'global':global_p,'domain':domain,'subject':subject}
    write_json(root/'priors.json',out); return out


def prior_predictions(rows, prior):
    domain=np.array([prior['domain'].get(r['domain'],prior['global']) for r in rows])
    return {'domain_prior':domain,'subject_prior':np.array([prior['subject'].get(r['subject'],p) for r,p in zip(rows,domain)])}


def evaluate(root, protocol):
    root=Path(root); lock=json.loads((root/'PREDICTIONS_LOCK.json').read_text())
    assert sha(root/'test_predictions.npz')==lock['sha256']
    manifest=json.loads((root/'manifest.json').read_text())
    assert sha(root/'labels_test.json')==manifest['label_sha256']['test']
    records={r['index']:r for r in read_jsonl(root/'records.jsonl')}
    labels={r['index']:r for r in json.loads((root/'labels_test.json').read_text())['rows']}
    with np.load(root/'test_predictions.npz') as f: saved={k:f[k].copy() for k in f.files}
    ids=saved.pop('ids'); y=np.array([labels[int(i)]['rate'] for i in ids]); domains=np.array([records[int(i)]['domain'] for i in ids])
    strata={'all':np.ones(len(y),dtype=bool), **{d:domains==d for d in sorted(set(domains))}}
    results={}; rng=np.random.default_rng(protocol['seed'])
    for domain, mask in strata.items():
        yy=y[mask]; pp={k:v[mask] for k,v in saved.items()}; methods={k:scores(v,yy) for k,v in pp.items()}; comparisons={}
        pairs=[('lora',b) for b in ['frozen','constant','tfidf','domain_prior','subject_prior']]+[('lora_calibrated','frozen_calibrated')]
        for a,b in pairs:
            for metric in ['nll','brier']:
                def point(p):
                    p=np.clip(p,1e-7,1-1e-7)
                    return -yy*np.log(p)-(1-yy)*np.log1p(-p) if metric=='nll' else (p-yy)**2
                diff=point(pp[a])-point(pp[b]); bs=[float(diff[rng.integers(0,len(yy),len(yy))].mean()) for _ in range(2000)]
                comparisons[f'{a}_minus_{b}_{metric}']={'difference':float(diff.mean()),'paired_question_ci95':np.percentile(bs,[2.5,97.5]).tolist()}
        results[domain]={'questions':len(yy),'successes':int(yy.sum()),'methods':methods,'comparisons':comparisons}
    out={'completed_utc':utc(),'primary':'raw held-out Bernoulli NLL','strata':results,'new_rollouts':0,
        'scope':protocol['target'],'label_source':'Published is_correct; no independent regrading in primary metrics.',
        'variance_floor':None,'variance_floor_reason':'One retained historical observation per question.',
        'uncertainty':protocol['uncertainty'],'manifest_sha256':sha(root/'manifest.json'),'prediction_lock_sha256':sha(root/'PREDICTIONS_LOCK.json')}
    write_json(root/'metrics.json',out)
    lines=['# Public-outcome Qwen3 pre-generation forecasting','',
        'Inputs: original question/prompt only. Targets: published Qwen3 historical acceptance. Joint MMLU + TriviaQA training; preserved source splits after duplicate quarantine. No new solver generations.','',
        '| Dataset | Predictor | NLL | Brier | AUROC | Accuracy @ .5 |','|---|---|---:|---:|---:|---:|']
    for d,res in results.items():
        for name,s in res['methods'].items():
            auc=f"{s['auroc']:.4f}" if s['auroc'] is not None else 'n/a'
            lines.append(f"| {d} | {name} | {s['nll']:.5f} | {s['brier']:.5f} | {auc} | {s['accuracy_at_0_5']:.3%} |")
    lines+=['','Raw NLL is primary; calibrated predictions are validation-only secondary analyses. All checkpoint choices use validation NLL. Paired intervals hold fitted models fixed. Public label and generation provenance limit interpretation; these are not fresh 16k-thinking rollouts.','',
        'Model weights, adapters, optimizer states, feature arrays and corpus remain on Modal volumes.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n'); return out
