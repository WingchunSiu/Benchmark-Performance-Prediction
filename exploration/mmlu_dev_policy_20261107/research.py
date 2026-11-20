"""Independent MMLU development diagnosis. Raw data stay on Modal."""
import hashlib
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
ROOT = Path('/runs/cs467-mmlu-dev-policy-20261107-v1')
BASE = Path('/runs/cs467-smaller-solver-20261106-v1')
CALIBRATION = Path('/runs/cs467-calibration-20261107-v1')
REVISION = 'c30699e8356da336a370243923dbaf21066bb9fe'
SUBJECTS = {
    'mmlu_math': ['abstract_algebra', 'college_mathematics', 'high_school_mathematics', 'elementary_mathematics'],
    'mmlu_science': ['high_school_biology', 'high_school_chemistry', 'high_school_physics', 'astronomy'],
}


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canon(text): return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text)).casefold()
def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); temporary.replace(path)


def history():
    seen = set(); sources = {}
    candidates = list(Path('/runs').glob('cs467-*/records.jsonl')) + list(Path('/runs').glob('cs467-*/reserve.jsonl'))
    for path in sorted(candidates):
        if path.parent == ROOT: continue
        count = 0
        for line in path.open():
            row = json.loads(line); count += 1
            for key in ['problem', 'stem', 'question']:
                if isinstance(row.get(key), str):
                    text = row[key]; seen.add(canon(text))
                    if '\nA.' in text: seen.add(canon(text.split('\nA.', 1)[0]))
        sources[str(path)] = {'questions': count, 'sha256': sha(path)}
    return seen, sources


def load_source(subject, split='test'):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    path = hf_hub_download('cais/mmlu', f'{subject}/{split}-00000-of-00001.parquet',
                           repo_type='dataset', revision=REVISION, cache_dir=str(ROOT / 'source_cache'))
    return pd.read_parquet(path), sha(path)


def inventory(commit):
    ROOT.mkdir(parents=True, exist_ok=True); seen, sources = history(); counts = {}; files = {}
    for group, subjects in SUBJECTS.items():
        for subject in subjects:
            df, digest = load_source(subject); files[subject] = digest
            eligible = [r for _, r in df.iterrows() if canon(r['question']) not in seen]
            counts[subject] = {'group': group, 'official_test_questions': len(df),
                               'unused_questions': len(eligible), 'previously_seen_questions': len(df) - len(eligible)}
    result = {'source': 'cais/mmlu', 'revision': REVISION, 'subjects': counts,
              'excluded_runs': sources, 'source_sha256': files,
              'selection': 'Inventory only. No questions selected and no new outcomes inspected.'}
    write(ROOT / 'inventory.json', result); commit(); return result


def config(): return read(CODE / 'protocol.json')
def rows(): return [json.loads(line) for line in (ROOT / 'records.jsonl').open()]
def code_hashes(): return {n: sha(CODE / n) for n in ['research.py', 'remote.py', 'choice_grader.py', 'protocol.json', 'grade_policy.py', 'normalization.py']}
def source_hashes():
    files = [BASE / n for n in ['protocol.json', 'prediction_lock.json', 'fit_qwen17.json', 'evaluate.json']]
    files += [BASE / 'fits/qwen17' / (n + '.joblib') for n in ['final_logistic', 'length', 'tfidf']]
    files += [CALIBRATION / n for n in ['protocol.json', 'calibration_lock.json', 'fit_summary.json', 'coefficients_qwen17.npz']]
    return {str(p): sha(p) for p in files}


def prepare(commit):
    from transformers import AutoTokenizer
    from choice_grader import normalize, sanity
    if (ROOT / 'manifest.json').exists():
        assert read(ROOT / 'protocol.json') == config()
        return read(ROOT / 'manifest.json')
    c = config(); seen, sources = history(); rng = np.random.default_rng(c['seed'])
    tok = AutoTokenizer.from_pretrained(c['solver'], revision=c['revision'])
    selected = []; reserved = []; rejected = Counter(); source_files = {}
    for group, subjects in c['subjects'].items():
        for subject in subjects:
            df, digest = load_source(subject); source_files[subject] = digest; accepted = 0
            for source_row in rng.permutation(len(df)):
                item = df.iloc[int(source_row)]; stem = item['question']; choices = list(item['choices'])
                if canon(stem) in seen: rejected[subject + '/prior_or_duplicate'] += 1; continue
                normalized = [normalize(option) for option in choices]
                if len(set(normalized)) != 4 or any(not s or s in ['a', 'b', 'c', 'd'] for s in normalized) or any(r'\boxed{' in option for option in choices):
                    rejected[subject + '/ambiguous_option_text'] += 1; continue
                problem = stem + '\n' + '\n'.join(f'{chr(65+j)}. {option}' for j, option in enumerate(choices))
                prompts = {style: tok.apply_chat_template([{'role': 'user', 'content': problem + '\n\n' + suffix}],
                            tokenize=False, add_generation_prompt=True, enable_thinking=False) for style, suffix in c['styles'].items()}
                counts = {style: len(tok.encode(prompt, add_special_tokens=False)) for style, prompt in prompts.items()}
                if max(counts.values()) > 2048: rejected[subject + '/prompt_length'] += 1; continue
                seen.add(canon(stem)); base = {'subject': subject, 'group': group, 'source_row': int(source_row),
                    'source_split': 'test', 'stem': stem, 'problem': problem, 'choices': choices, 'gold_index': int(item['answer'])}
                if accepted < c['questions_per_subject']:
                    qindex = len(selected) // 2
                    for style in c['styles']:
                        selected.append(dict(base, index=len(selected), qindex=qindex, style=style,
                            role='diagnostic_development', prompt=prompts[style], prompt_tokens=counts[style],
                            sample_seed=c['seed'] + 1009 * qindex, n_samples=c['samples_per_prompt']))
                else:
                    reserved.append(dict(base, role='reserved_confirmation'))
                accepted += 1
                if accepted == c['questions_per_subject'] + c['reserved_per_subject']: break
            assert accepted == 40, (subject, accepted, dict(rejected))
    assert len(selected) == 320 and len(reserved) == 160
    assert len({canon(r['stem']) for r in selected}) == 160
    assert not ({canon(r['stem']) for r in selected} & {canon(r['stem']) for r in reserved})
    for filename, data in [('records.jsonl', selected), ('reserve.jsonl', reserved)]:
        (ROOT / filename).write_text(''.join(json.dumps(r) + '\n' for r in data))
    write(ROOT / 'protocol.json', c)
    result = {'base_questions': 160, 'prompts': 320, 'answers_planned': 640, 'reserved_questions': 160,
              'groups': dict(Counter(r['group'] + '/' + r['style'] for r in selected)),
              'subject_questions': dict(Counter(r['subject'] for r in selected if r['style'] == 'letter')),
              'rejected': dict(rejected), 'history_sources': sources, 'source_file_sha256': source_files,
              'source_artifacts_sha256': source_hashes(), 'records_sha256': sha(ROOT / 'records.jsonl'),
              'reserve_sha256': sha(ROOT / 'reserve.jsonl'), 'code_sha256': code_hashes(),
              'grader_sanity': sanity(), 'scope': c['scope']}
    destination = ROOT / 'code'; destination.mkdir(exist_ok=True)
    for name in code_hashes(): (destination / name).write_bytes((CODE / name).read_bytes())
    write(ROOT / 'manifest.json', result); commit(); return result


def extract(commit):
    import torch
    from transformers import AutoModel, AutoTokenizer
    if (ROOT / 'features.json').exists(): return read(ROOT / 'features.json')
    c = config(); rr = rows(); tok = AutoTokenizer.from_pretrained(c['solver'], revision=c['revision'])
    tokens = [tok.encode(r['prompt'], add_special_tokens=False) for r in rr]
    model = AutoModel.from_pretrained(c['solver'], revision=c['revision'], torch_dtype=torch.bfloat16,
                                      attn_implementation='sdpa').cuda().eval()
    assert len(model.layers) == 28 and model.config.hidden_size == 2048
    features = np.empty((len(rr), 2048), dtype=np.float16); start = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(rr), 32):
            ii = list(range(offset, min(offset + 32, len(rr)))); width = max(len(tokens[i]) for i in ii)
            ids = torch.full((len(ii), width), tok.pad_token_id, device='cuda', dtype=torch.long); mask = torch.zeros_like(ids)
            for j, i in enumerate(ii):
                ids[j, -len(tokens[i]):] = torch.tensor(tokens[i], device='cuda'); mask[j, -len(tokens[i]):] = 1
            out = model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1)-1).clamp_min(0), use_cache=False)
            features[ii] = out.last_hidden_state[:, -1].float().cpu().numpy()
    assert np.isfinite(features).all(); np.save(ROOT / 'features.npy', features)
    result = {'shape': list(features.shape), 'sha256': sha(ROOT / 'features.npy'), 'seconds': time.monotonic()-start,
              'gpu': torch.cuda.get_device_name(0), 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'feature_rule': c['features']}
    write(ROOT / 'features.json', result); commit(); return result


def predict(commit):
    import joblib
    from scipy.special import expit
    if (ROOT / 'prediction_lock.json').exists(): return read(ROOT / 'prediction_summary.json')
    c = config(); rr = rows(); manifest = read(ROOT / 'manifest.json')
    assert source_hashes() == manifest['source_artifacts_sha256'] and code_hashes() == manifest['code_sha256']
    features = np.load(ROOT / 'features.npy').astype(np.float32)
    length = np.array([[np.log1p(r['prompt_tokens']), np.log1p(len(r['problem'])),
                       np.log1p(sum(ch.isdigit() for ch in r['problem'])), np.log1p(r['problem'].count('\n'))] for r in rr])
    probabilities = {}; logits = {}; coefficients = np.load(CALIBRATION / 'coefficients_qwen17.npz')
    for name in ['final_logistic', 'length', 'tfidf']:
        fitted = joblib.load(BASE / 'fits/qwen17' / (name + '.joblib'))
        raw = [r['problem'] for r in rr] if name == 'tfidf' else (length if name == 'length' else features)
        x = fitted['transform'].transform(raw); z = fitted['head'].decision_function(x)
        logits[name] = z; probabilities[name] = fitted['head'].predict_proba(x)[:, 1]
        a, b = coefficients[name]; logits[name + '_calibrated'] = a*z+b
        probabilities[name + '_calibrated'] = expit(a*z+b)
    rate = read(BASE / 'fit_qwen17.json')['training_rate']; devrate = float(coefficients['dev_rate_constant'][0])
    for name, value in [('training_constant', rate), ('dev_rate_constant', devrate)]:
        probabilities[name] = np.full(len(rr), value); logits[name] = np.full(len(rr), np.log(value/(1-value)))
    for data in [probabilities, logits]: assert all(np.isfinite(v).all() for v in data.values())
    assert np.array_equal(probabilities['tfidf'][::2], probabilities['tfidf'][1::2])
    np.savez(ROOT / 'predictions.npz', **probabilities); np.savez(ROOT / 'logits.npz', **logits)
    summary = {'prompts': len(rr), 'methods': list(probabilities), 'models_fitted': 0, 'new_labels_used': 0,
               'means': {name: {g + '/' + s: float(p[[r['group']==g and r['style']==s for r in rr]].mean())
                          for g in c['subjects'] for s in c['styles']} for name, p in probabilities.items()}}
    write(ROOT / 'prediction_summary.json', summary)
    lock = {'locked_at_unix': time.time(), 'records_sha256': sha(ROOT / 'records.jsonl'),
            'reserve_sha256': sha(ROOT / 'reserve.jsonl'), 'features_sha256': sha(ROOT / 'features.npy'),
            'predictions_sha256': sha(ROOT / 'predictions.npz'), 'logits_sha256': sha(ROOT / 'logits.npz'),
            'source_artifacts_sha256': source_hashes(), 'code_sha256': code_hashes(),
            'answers_already_exist': bool(list((ROOT / 'answers').glob('*.jsonl')))}
    assert not lock['answers_already_exist']
    write(ROOT / 'prediction_lock.json', lock); commit(); return summary


def outputs():
    data = {}
    for path in sorted((ROOT / 'answers').glob('batch_*.jsonl')):
        for line in path.open():
            r = json.loads(line); assert r['index'] not in data; data[r['index']] = r
    return data


def generate(commit):
    import torch
    from vllm import LLM, SamplingParams
    c = config(); lock = read(ROOT / 'prediction_lock.json'); rr = rows(); complete = outputs()
    assert sha(ROOT / 'predictions.npz') == lock['predictions_sha256']
    if not (ROOT / 'generation_started.json').exists():
        write(ROOT / 'generation_started.json', {'unix_time': time.time(), 'prediction_lock_sha256': sha(ROOT / 'prediction_lock.json')}); commit()
    pending = [r for r in rr if r['index'] not in complete]
    if not pending: return read(ROOT / 'generation.json')
    hw = c['hardware']
    llm = LLM(model=c['solver'], revision=c['revision'], tokenizer_revision=c['revision'], dtype='bfloat16',
              max_model_len=hw['max_model_len'], gpu_memory_utilization=hw['gpu_memory_utilization'],
              max_num_seqs=hw['max_num_seqs'], max_num_batched_tokens=hw['max_num_batched_tokens'],
              enable_chunked_prefill=True, enforce_eager=True, seed=c['seed'], generation_config='vllm', enable_prefix_caching=False)
    tok = llm.get_tokenizer(); start = time.monotonic(); new_tokens = 0; batch_size = hw['outer_batch_prompts']
    (ROOT / 'answers').mkdir(exist_ok=True)
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset:offset+batch_size]
        result = llm.generate([{'prompt_token_ids': tok.encode(r['prompt'], add_special_tokens=False)} for r in batch],
                             [SamplingParams(n=r['n_samples'], seed=r['sample_seed'], **c['sampling']) for r in batch], use_tqdm=False)
        generated = [{'index': r['index'], 'samples': [{'text': s.text, 'tokens': len(s.token_ids), 'finish_reason': s.finish_reason} for s in v.outputs]}
                     for r, v in zip(batch, result)]
        path = ROOT / 'answers' / f'batch_{batch[0]["index"]:05d}.jsonl'; assert not path.exists()
        path.write_text(''.join(json.dumps(row)+'\n' for row in generated)); new_tokens += sum(s['tokens'] for r in generated for s in r['samples'])
        commit(); print(json.dumps({'completed_prompts': len(complete)+min(offset+batch_size,len(pending)), 'total_prompts':len(rr),
                                   'seconds': round(time.monotonic()-start)}), flush=True)
    result = {'prompts': len(rr), 'answers': len(rr)*2, 'new_tokens': new_tokens, 'seconds': time.monotonic()-start,
              'gpu': torch.cuda.get_device_name(0), 'hardware': hw, 'no_reserved_outcomes': True}
    write(ROOT / 'generation.json', result); commit(); return result


def grade(commit):
    from choice_grader import grade as identify
    from grade_policy import grade_answer
    rr = rows(); generated = outputs(); assert len(generated) == 320
    grades = []; quality = defaultdict(Counter)
    for r in rr:
        samples = []
        for s in generated[r['index']]['samples']:
            result = identify(s['text'], r['choices'], r['gold_index'], r['style'])
            if r['style'] == 'letter':
                legacy_row = dict(r, role='test', gold='\\boxed{'+chr(65+r['gold_index'])+'}', original_gold='\\boxed{'+chr(65+r['gold_index'])+'}')
                result['legacy_correct'] = grade_answer(legacy_row, s)['correct']
            result.update(truncated=s['finish_reason']=='length', tokens=s['tokens']); samples.append(result)
            key = r['group']+'/'+r['style']; quality[key].update(answers=1, successes=int(result['correct']), mapped=int(result['mapped']),
                unmapped=int(not result['mapped']), format_compliant=int(result['format_compliant']), truncated=int(result['truncated']),
                legacy_successes=int(result.get('legacy_correct', False)), legacy_differences=int(result.get('legacy_correct', result['correct']) != result['correct']))
        grades.append({'index': r['index'], 'qindex': r['qindex'], 'successes': sum(s['correct'] for s in samples), 'n': len(samples), 'samples': samples})
    write(ROOT / 'grades.json', grades)
    result = {'groups': {key: dict(v) for key,v in quality.items()}, 'grader': config()['grading']}
    write(ROOT / 'grading.json', result); commit(); return result


def metrics(y, p, z):
    from sklearn.metrics import roc_auc_score
    bounded = np.clip(p, .005, .995); loss = -y*np.log(bounded)-(1-y)*np.log1p(-bounded)
    auc = float(roc_auc_score(np.r_[np.ones(len(y)),np.zeros(len(y))], np.r_[z,z], sample_weight=np.r_[y,1-y])) if 0<y.mean()<1 else None
    return {'questions': len(y), 'predicted':float(p.mean()), 'observed':float(y.mean()), 'bias':float(p.mean()-y.mean()),
            'nll':float(loss.mean()), 'brier':float((bounded**2-2*bounded*y+y).mean()), 'auroc':auc}, loss


def evaluate(commit):
    c=config(); rr=rows(); grades={g['index']:g for g in read(ROOT/'grades.json')}; quality=read(ROOT/'grading.json')
    probabilities=np.load(ROOT/'predictions.npz'); logits=np.load(ROOT/'logits.npz'); rng=np.random.default_rng(c['seed']+1)
    result={'groups':{}, 'paired_policy_effects':{}, 'quality':quality, 'scope':c['scope']}
    interval=lambda a:np.quantile(a,[.025,.975]).tolist()
    for group,subjects in c['subjects'].items():
        letter=[r for r in rr if r['group']==group and r['style']=='letter']; content=[r for r in rr if r['group']==group and r['style']=='content']
        assert [r['qindex'] for r in letter]==[r['qindex'] for r in content]
        strata={s:[j for j,r in enumerate(letter) if r['subject']==s] for s in subjects}
        draws=np.column_stack([rng.choice(ids,size=(2000,len(ids)),replace=True) for ids in strata.values()])
        data={}; result['groups'][group]={}; result['paired_policy_effects'][group]={}
        for style,records in [('letter',letter),('content',content)]:
            ii=np.array([r['index'] for r in records]); y=np.array([grades[int(i)]['successes']/2 for i in ii]); data[style]={'ids':ii,'y':y}
            result['groups'][group][style]={}
            for name in probabilities.files:
                p=probabilities[name][ii]; z=logits[name][ii]; value,_=metrics(y,p,z); error=p-y
                value.update(bias_ci95=interval(error[draws].mean(axis=1)), observed_ci95=interval(y[draws].mean(axis=1)))
                unmapped=quality['groups'][group+'/'+style]['unmapped']; value['observed_if_all_unmapped_correct']=float(y.mean()+unmapped/(2*len(y)))
                value['bias_if_all_unmapped_correct']=value['predicted']-value['observed_if_all_unmapped_correct']
                if style=='letter':
                    legacy=np.array([sum(s['legacy_correct'] for s in grades[int(i)]['samples'])/2 for i in ii])
                    value['legacy_observed']=float(legacy.mean()); value['legacy_bias']=float(p.mean()-legacy.mean())
                result['groups'][group][style][name]=value
        observed=data['content']['y']-data['letter']['y']
        for name in probabilities.files:
            forecast=probabilities[name][data['content']['ids']]-probabilities[name][data['letter']['ids']]; difference=forecast-observed
            result['paired_policy_effects'][group][name]={'observed_shift':float(observed.mean()),'observed_shift_ci95':interval(observed[draws].mean(axis=1)),
                'forecast_shift':float(forecast.mean()),'forecast_shift_ci95':interval(forecast[draws].mean(axis=1)),
                'bias_shift':float(difference.mean()),'bias_shift_ci95':interval(difference[draws].mean(axis=1))}
    result['generation']=read(ROOT/'generation.json'); result['frozen_methods']=list(probabilities.files)
    write(ROOT/'evaluate.json',result);commit();return result


def verify(commit):
    rr=rows(); manifest=read(ROOT/'manifest.json'); lock=read(ROOT/'prediction_lock.json'); generated=outputs(); ev=read(ROOT/'evaluate.json')
    reserve=[json.loads(line) for line in (ROOT/'reserve.jsonl').open()]; p=np.load(ROOT/'predictions.npz')
    checks={'fixed_records':sha(ROOT/'records.jsonl')==lock['records_sha256']==manifest['records_sha256'],
        'reserve_unchanged':sha(ROOT/'reserve.jsonl')==lock['reserve_sha256']==manifest['reserve_sha256'],
        'source_artifacts_unchanged':source_hashes()==manifest['source_artifacts_sha256']==lock['source_artifacts_sha256'],
        'code_unchanged':code_hashes()==manifest['code_sha256']==lock['code_sha256'],
        'features_locked':sha(ROOT/'features.npy')==lock['features_sha256'],
        'predictions_locked':sha(ROOT/'predictions.npz')==lock['predictions_sha256'],
        'logits_locked':sha(ROOT/'logits.npz')==lock['logits_sha256'],
        'predictions_before_answers':not lock['answers_already_exist'] and lock['locked_at_unix']<=read(ROOT/'generation_started.json')['unix_time'],
        'answer_budget':len(generated)==320 and sum(len(r['samples']) for r in generated.values())==640,
        'complete_once':set(generated)==set(range(320)),
        'reserve_disjoint':not ({canon(r['stem']) for r in rr}&{canon(r['stem']) for r in reserve}),
        'paired_content_and_choices':all(rr[j]['problem']==rr[j+1]['problem'] and rr[j]['choices']==rr[j+1]['choices'] and rr[j]['sample_seed']==rr[j+1]['sample_seed'] for j in range(0,320,2)),
        'tfidf_policy_negative_control':np.array_equal(p['tfidf'][::2],p['tfidf'][1::2]),
        'eight_subjects_balanced':all(v==20 for v in Counter(r['subject'] for r in rr if r['style']=='letter').values()),
        'no_parameter_fitting':read(ROOT/'prediction_summary.json')['models_fitted']==0,
        'choice_grader_sanity':all(read(ROOT/'manifest.json')['grader_sanity'].values())}
    for g in ev['groups']:
        for style in ev['groups'][g]:
            checks[g+'/'+style+'/questions']=all(r['questions']==80 for r in ev['groups'][g][style].values())
    assert all(checks.values()),[k for k,v in checks.items() if not v]
    result={'checks':{k:bool(v) for k,v in checks.items()},'evaluation_sha256':sha(ROOT/'evaluate.json'),'scope':config()['scope']}
    write(ROOT/'verification.json',result);commit();return result


def audit_examples(commit):
    from choice_grader import boxed
    rr=rows(); out=outputs(); grades={g['index']:g for g in read(ROOT/'grades.json')}; p=np.load(ROOT/'predictions.npz')['final_logistic']
    rng=np.random.default_rng(config()['seed']+2); selected=[]
    for group in config()['subjects']:
        for style in config()['styles']:
            for correct in [True,False]:
                pairs=[(r['index'],j) for r in rr if r['group']==group and r['style']==style for j,s in enumerate(grades[r['index']]['samples']) if s['correct']==correct]
                if not pairs:continue
                i,j=pairs[int(rng.integers(len(pairs)))];r=rr[i];sample=out[i]['samples'][j]
                selected.append({'index':i,'qindex':r['qindex'],'sample':j,'group':group,'style':style,'correct':correct,'predicted':float(p[i]),
                    'question':r['problem'][:1400],'reference_letter':chr(65+r['gold_index']),'reference_content':r['choices'][r['gold_index']],
                    'boxed_content':boxed(sample['text']),'response_tail':sample['text'][-1400:]})
    write(ROOT/'manual_examples.json',selected);commit();return selected
