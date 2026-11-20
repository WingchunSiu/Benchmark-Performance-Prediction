"""Remote-only data/model work; return aggregates, never question/answer rows."""
import contextlib
import copy
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import time
import unicodedata
from collections import Counter
from types import SimpleNamespace

import numpy as np

CODE = Path('/root/research')
ROOT = Path('/runs/cs467-official-coverage-20261107-v1')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config():
    return read(CODE / 'protocol.json')


def canon(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text)).casefold()


def code_hashes():
    names = ['research.py', 'remote.py', 'protocol.json', 'DESIGN.md', 'official_sources.json',
             'official/evaluate_from_local.py', 'official/cot_prompt_lib/initial_prompt.txt', 'official/LICENSE']
    return {n: sha(CODE / n) for n in names}


def official():
    source = read(CODE / 'official_sources.json')
    for name, info in source['files'].items():
        assert sha(CODE / 'official' / name) == info['sha256'], name
    spec = importlib.util.spec_from_file_location('mmlu_pro_author', CODE / 'official/evaluate_from_local.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.args = SimpleNamespace(ntrain=5, gpu_util='0.8', lora_path=None, selected_subjects='all')
    os.chdir(CODE / 'official')
    return module


def rows():
    return [json.loads(line) for line in (ROOT / 'records.jsonl').open()]


def prompts(solver):
    return [json.loads(line) for line in (ROOT / solver / 'prompts.jsonl').open()]


def fit_prompt(module, tok, examples, row):
    # Same author loop; fail prospectively if even k=0 exceeds the input budget.
    for k in range(5, -1, -1):
        text = module.generate_cot_prompt(examples, row, k)
        ids = tok(text)['input_ids']
        if len(ids) < module.max_model_length - module.max_new_tokens:
            return {'text': text, 'tokens': ids, 'demonstrations': k}
    raise ValueError('Official exemplar backoff cannot fit a selected question; stop before outcomes')


def prepare(commit):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    import pandas as pd
    ROOT.mkdir(exist_ok=True)
    if (ROOT / 'manifest.json').exists():
        result = read(ROOT / 'manifest.json'); assert result['code_sha256'] == code_hashes()
        return result
    c = config(); module = official(); data = {}; source_hash = {}
    for split in ['test', 'validation']:
        p = hf_hub_download(c['dataset'], f'data/{split}-00000-of-00001.parquet', repo_type='dataset',
                            revision=c['dataset_revision'], cache_dir=str(ROOT / 'source_cache'))
        records = pd.read_parquet(p).to_dict('records')
        for record in records:
            record['options'] = list(record['options'])
            record['answer_index'] = int(record['answer_index'])
            record['question_id'] = int(record['question_id'])
        data[split] = module.preprocess(records); source_hash[split] = sha(p)
    reserved = set(); reserve_sources = {}
    for p in sorted(Path('/runs').glob('cs467-*/reserve.jsonl')):
        reserve_sources[str(p)] = sha(p)
        for line in p.open():
            r = json.loads(line); reserved.add(canon(r.get('stem', r.get('problem', ''))))
    selected = []; seen = set(); rejected = Counter()
    for cat in sorted(set(c['dev']) | set(c['test'])):
        pool = sorted([r for r in data['test'] if r['category'] == cat], key=lambda r: r['question_id'])
        random.Random(str(c['seed']) + '/' + cat).shuffle(pool)
        count = 600 if cat == 'math' else (200 if cat in c['dev'] else c['test'][cat])
        wanted = count + c['dev'].get(cat, 0); chosen = []
        for r in pool:
            stem = canon(r['question'])
            if stem in reserved: rejected['reserved'] += 1; continue
            if stem in seen: rejected['duplicate_stem'] += 1; continue
            seen.add(stem); chosen.append(copy.deepcopy(r))
            if len(chosen) == wanted: break
        assert len(chosen) == wanted
        for j, r in enumerate(chosen):
            role = 'test' if cat in c['test'] else ('train' if j < count else 'dev')
            membership = []
            if role == 'train':
                if cat == 'math': membership.append('math_only')
                if cat != 'math' or j < 200: membership.append('mixed')
            selected.append({'index': len(selected), 'role': role, 'recipes': membership, 'official': r})
    assert len(selected) == 1692 and len({r['official']['question_id'] for r in selected}) == 1692
    (ROOT / 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in selected))
    write(ROOT / 'validation.json', data['validation'])
    prompt_stats = {}
    for solver, spec in c['solvers'].items():
        tok = AutoTokenizer.from_pretrained(spec['model'], revision=spec['revision'])
        prepared = [fit_prompt(module, tok, data['validation'], r['official']) for r in selected]
        dest = ROOT / solver; dest.mkdir(exist_ok=True)
        (dest / 'prompts.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in prepared))
        lengths = [len(p['tokens']) for p in prepared]
        prompt_stats[solver] = {'sha256': sha(dest/'prompts.jsonl'), 'min_tokens': min(lengths),
                                'max_tokens': max(lengths), 'mean_tokens': float(np.mean(lengths)),
                                'exemplar_counts': dict(Counter(p['demonstrations'] for p in prepared))}
    result = {'prepared_unix': time.time(), 'outcomes_exist': False, 'code_sha256': code_hashes(),
              'source_sha256': source_hash, 'reserve_sources': reserve_sources,
              'records_sha256': sha(ROOT/'records.jsonl'), 'validation_sha256': sha(ROOT/'validation.json'),
              'counts': dict(Counter(r['role']+'/'+r['official']['category'] for r in selected)),
              'recipe_counts': {recipe: sum(recipe in r['recipes'] for r in selected) for recipe in c['train']},
              'unique_questions': len(selected), 'rejected_before_outcomes': dict(rejected),
              'prompts': prompt_stats, 'scope': c['scope']}
    for name in code_hashes():
        dst = ROOT/'code'/name; dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes((CODE/name).read_bytes())
    write(ROOT/'manifest.json', result); commit(); return result


def extract(solver, commit):
    import torch
    from transformers import AutoModel, AutoTokenizer
    dest = ROOT/solver
    if (dest/'features.json').exists(): return read(dest/'features.json')
    spec = config()['solvers'][solver]; pp = prompts(solver); start = time.monotonic()
    model = AutoModel.from_pretrained(spec['model'], revision=spec['revision'], torch_dtype=torch.bfloat16,
                                      attn_implementation='sdpa').cuda().eval()
    assert len(model.layers) == spec['layers'] and model.config.hidden_size == spec['hidden_size']
    tok = AutoTokenizer.from_pretrained(spec['model'], revision=spec['revision'])
    features = np.empty((len(pp), spec['hidden_size']), dtype=np.float16)
    order = sorted(range(len(pp)), key=lambda i: len(pp[i]['tokens']))
    batch_size = 32 if solver == 'qwen17' else 16
    with torch.inference_mode():
        for offset in range(0, len(order), batch_size):
            ii = order[offset:offset+batch_size]; width = max(len(pp[i]['tokens']) for i in ii)
            ids = torch.full((len(ii), width), tok.pad_token_id, device='cuda', dtype=torch.long)
            mask = torch.zeros_like(ids)
            for j, i in enumerate(ii):
                ids[j,-len(pp[i]['tokens']):] = torch.tensor(pp[i]['tokens'], device='cuda')
                mask[j,-len(pp[i]['tokens']):] = 1
            output = model(input_ids=ids, attention_mask=mask,
                           position_ids=(mask.cumsum(-1)-1).clamp_min(0), use_cache=False)
            features[ii] = output.last_hidden_state[:,-1].float().cpu().numpy()
            del output
    assert np.isfinite(features).all(); np.save(dest/'features.npy', features)
    result = {'shape': list(features.shape), 'sha256': sha(dest/'features.npy'),
              'seconds': time.monotonic()-start, 'gpu': torch.cuda.get_device_name(0),
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'rule': config()['features']}
    write(dest/'features.json', result); commit()
    del model; gc.collect(); torch.cuda.empty_cache()
    return result


def json_state(state):
    return [state[0], list(state[1]), state[2]]


def tuple_state(state):
    return (state[0], tuple(state[1]), state[2])


def replay_author_labels(records, state):
    """Replay two unchanged save_res calls; retain labels from returned second pass."""
    rng = random.Random(); rng.setstate(tuple_state(state))
    for _ in range(2):
        labels = []
        for r in records:
            if not r['pred']:
                labels.append(int(rng.randint(0, len(r['options'])-1) == r['answer_index']))
            else:
                labels.append(int(r['pred'] == r['answer']))
    return labels, json_state(rng.getstate())


class Capture:
    def __init__(self, llm, expected):
        self.llm = llm; self.expected = expected

    def generate(self, batch, sampling, **kwargs):
        assert batch == [p['text'] for p in self.expected], 'Official prompt mismatch'
        start = time.monotonic()
        output = self.llm.generate(batch, sampling, **kwargs)
        self.state = json_state(random.getstate())
        assert len(output) == len(self.expected)
        for out, p in zip(output, self.expected):
            assert list(out.prompt_token_ids) == p['tokens'], 'Feature/generation token mismatch'
        self.stats = {'seconds': time.monotonic()-start,
                      'generated_tokens': sum(len(o.outputs[0].token_ids) for o in output),
                      'finish_reasons': dict(Counter(o.outputs[0].finish_reason for o in output))}
        return output


def run_category(solver, cat, module, model, tok, commit):
    dest = ROOT/solver; summary_path = dest/'categories'/f'{cat}.json'
    if summary_path.exists():
        result = read(summary_path); random.setstate(tuple_state(read(dest/'rng'/f'{cat}.json')['after']))
        return result
    rr = rows(); ii = [r['index'] for r in rr if r['official']['category'] == cat]
    pp = prompts(solver); capture = Capture(model[0], [pp[i] for i in ii])
    examples = read(ROOT/'validation.json'); output_path = dest/'answers'/f'{cat}.json'
    output_path.parent.mkdir(exist_ok=True); (dest/'logs').mkdir(exist_ok=True)
    with (dest/'logs'/f'{cat}.txt').open('w') as log, contextlib.redirect_stdout(log):
        accuracy, correct, wrong = module.eval_cot(cat, (capture, model[1], model[2]), tok, examples,
                                                  [copy.deepcopy(rr[i]['official']) for i in ii], str(output_path))
    records = read(output_path); labels, state_after = replay_author_labels(records, capture.state)
    assert sum(labels) == correct and len(labels)-sum(labels) == wrong
    assert state_after == json_state(random.getstate()), 'Official RNG replay mismatch'
    write(dest/'labels'/f'{cat}.json', {'indices': ii, 'labels': labels})
    write(dest/'rng'/f'{cat}.json', {'before': capture.state, 'after': state_after})
    result = {'category': cat, 'questions': len(ii), 'accuracy': accuracy, 'correct': int(correct),
              'wrong': int(wrong), 'unparsed_random_fallback': sum(not r['pred'] for r in records),
              'answers_sha256': sha(output_path), 'labels_sha256': sha(dest/'labels'/f'{cat}.json'),
              'official_prompt_and_token_assertions': len(ii), 'returned_second_pass_replayed': True,
              **capture.stats, 'completed_unix': time.time()}
    write(summary_path, result); commit()
    print(json.dumps({'solver':solver, **result}), flush=True)
    return result


def label_array(solver):
    y = np.full(len(rows()), np.nan)
    for path in (ROOT/solver/'labels').glob('*.json'):
        value = read(path); y[value['indices']] = value['labels']
    return y


def loss(y, z):
    return np.logaddexp(0., z)-y*z


def fit(solver, commit):
    import joblib
    from scipy.special import expit
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    dest = ROOT/solver
    if (dest/'prediction_lock.json').exists(): return read(dest/'fit.json')
    c = config(); rr = rows(); pp = prompts(solver); y = label_array(solver)
    train = np.array([r['role']=='train' for r in rr]); dev = np.array([r['role']=='dev' for r in rr])
    test = np.array([r['role']=='test' for r in rr]); assert np.isfinite(y[train|dev]).all() and np.isnan(y[test]).all()
    features = np.load(dest/'features.npy').astype(np.float32)
    body = [r['official']['question']+'\n'+'\n'.join(r['official']['options']) for r in rr]
    length = np.array([[np.log1p(len(p['tokens'])), np.log1p(len(text)),
                        np.log1p(sum(ch.isdigit() for ch in text)), np.log1p(text.count('\n'))]
                       for p,text in zip(pp,body)])
    transforms = {'final_logistic': StandardScaler().fit(features[train]),
                  'length': StandardScaler().fit(length[train]),
                  'tfidf': TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=30000,
                                           sublinear_tf=True).fit([body[i] for i in np.where(train)[0]])}
    xs = {'final_logistic': transforms['final_logistic'].transform(features),
          'length': transforms['length'].transform(length), 'tfidf':transforms['tfidf'].transform(body)}
    categories = np.array([r['official']['category'] for r in rr]); z_all = {}; details = {}
    for recipe in c['train']:
        use = np.array([recipe in r['recipes'] for r in rr]); assert use.sum() == 600
        rate = float(y[use].mean()); assert 0 < rate < 1
        z_all[recipe+'__training_constant'] = np.full(len(rr), np.log(rate/(1-rate)))
        details[recipe] = {'training_questions': int(use.sum()), 'successes': int(y[use].sum()),
                           'training_rate':rate,'methods':{}}
        for name, x in xs.items():
            candidates = []; heads = []
            for C in c['C_grids'][name]:
                head = LogisticRegression(C=C, max_iter=3000, tol=1e-5, solver='lbfgs', random_state=c['seed'])
                head.fit(x[use], y[use]); z = head.decision_function(x)
                by_category = {cat:float(loss(y[dev&(categories==cat)], z[dev&(categories==cat)]).mean())
                               for cat in c['dev']}
                candidates.append({'C':C,'macro_dev_nll':float(np.mean(list(by_category.values()))),
                                    'category_dev_nll':by_category, 'iterations':int(head.n_iter_[0])})
                heads.append(head)
            best = min(range(len(candidates)), key=lambda j:candidates[j]['macro_dev_nll'])
            head = heads[best]; z_all[recipe+'__'+name] = head.decision_function(x)
            path = dest/'fits'/f'{recipe}__{name}.joblib'; path.parent.mkdir(exist_ok=True)
            joblib.dump({'transform':transforms[name], 'head':head}, path)
            details[recipe]['methods'][name] = {'selected_C':candidates[best]['C'],
                                               'dev_candidates':candidates,'fit_sha256':sha(path)}
    assert all(np.isfinite(z).all() for z in z_all.values())
    np.savez(dest/'logits.npz', **z_all)
    write(dest/'fit.json', {'recipes':details,'transform_train_union':int(train.sum()),
                           'shared_dev_questions':int(dev.sum()), 'test_forecast_means':
                           {key:{cat:float(expit(z[categories==cat]).mean()) for cat in c['test']}
                            for key,z in z_all.items()}})
    lock = {'locked_unix':time.time(), 'code_sha256':code_hashes(),
            'records_sha256':sha(ROOT/'records.jsonl'), 'features_sha256':sha(dest/'features.npy'),
            'logits_sha256':sha(dest/'logits.npz'), 'fit_sha256':sha(dest/'fit.json'),
            'source_labels_sha256':{p.name:sha(p) for p in (dest/'labels').glob('*.json')},
            'test_outcomes_exist':any((dest/'categories'/f'{cat}.json').exists() for cat in c['test'])}
    assert not lock['test_outcomes_exist']; write(dest/'prediction_lock.json',lock); commit()
    print(json.dumps({'solver':solver,'heads_frozen':True,'training_rates':
                     {r:v['training_rate'] for r,v in details.items()}}),flush=True)
    return read(dest/'fit.json')


def pipeline_solver(solver, commit):
    import torch
    from huggingface_hub import snapshot_download
    assert solver in config()['solvers']
    manifest = read(ROOT/'manifest.json'); assert manifest['code_sha256'] == code_hashes()
    dest = ROOT/solver
    if (dest/'complete.json').exists(): return read(dest/'complete.json')
    feature_summary = extract(solver,commit)
    module = official(); spec = config()['solvers'][solver]
    weights = snapshot_download(spec['model'], revision=spec['revision'],
                                allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken','merges.txt'])
    module.args.model = weights
    author_llm = module.LLM
    # Resource scheduling only: leave all author model/sampling/protocol arguments intact.
    def resource_llm(**kwargs):
        return author_llm(**kwargs,max_num_seqs=64,max_num_batched_tokens=8192)
    module.LLM = resource_llm
    model,tok = module.load_model()
    assert model[1].temperature == 0 and model[1].max_tokens == 2048 and model[1].stop == ['Question:']
    generation = {}
    for cat in sorted(config()['dev']): generation[cat] = run_category(solver,cat,module,model,tok,commit)
    fit_summary = fit(solver,commit)
    lock = read(dest/'prediction_lock.json')
    assert lock['logits_sha256'] == sha(dest/'logits.npz') and lock['code_sha256'] == code_hashes()
    for cat in sorted(config()['test']): generation[cat] = run_category(solver,cat,module,model,tok,commit)
    result = {'solver':solver,'features':feature_summary,'generation':generation,
              'fit':fit_summary,'gpu':torch.cuda.get_device_name(0),'completed_unix':time.time()}
    write(dest/'complete.json',result); commit(); return result


def metric(y,z):
    from scipy.special import expit
    from sklearn.metrics import roc_auc_score
    p = expit(z); mean = float(p.mean()); observed = float(y.mean())
    return {'questions':len(y),'predicted':mean,'observed':observed,'bias_pp':100*(mean-observed),
            'nll':float(loss(y,z).mean()),'brier':float(np.mean((p-y)**2)),
            'auroc':float(roc_auc_score(y,z)) if 0 < observed < 1 else None}


def ci(values):
    return [float(x) for x in np.quantile(values,[.025,.975])]


def evaluate(commit):
    from scipy.special import expit
    c = config(); rr = rows(); test = np.array([r['role']=='test' for r in rr]); n = int(test.sum())
    cats = np.array([r['official']['category'] for r in rr])[test]
    rng = np.random.default_rng(c['seed']); draws = np.concatenate([
        rng.choice(np.where(cats==cat)[0], (c['bootstrap_draws'], int((cats==cat).sum())), replace=True)
        for cat in c['test']],axis=1)
    result = {'scope':c['scope'],'test_questions':n,'solvers':{},'primary':{},'size_interaction':{}}
    differences = {}; differences_boot = {}; boot_curves = {}
    for solver in c['solvers']:
        dest = ROOT/solver; assert (dest/'complete.json').exists()
        y = label_array(solver)[test]; assert np.isfinite(y).all()
        zz = np.load(dest/'logits.npz'); metrics = {}; auxiliary = {}; all_losses = {}
        for key in zz.files:
            z = zz[key][test]; p = expit(z); ll = loss(y,z); all_losses[key] = ll
            metrics[key] = {'overall':metric(y,z),'categories':{cat:metric(y[cats==cat],z[cats==cat]) for cat in c['test']}}
            err = 100*(p-y); score_boot = err[draws].mean(axis=1)
            metrics[key]['overall']['bias_ci_pp'] = ci(score_boot)
            metrics[key]['overall']['nll_ci'] = ci(ll[draws].mean(axis=1))
            metrics[key]['macro_score_mae_pp'] = float(np.mean([abs(v['bias_pp']) for v in metrics[key]['categories'].values()]))
            metrics[key]['reliability'] = []
            for low in np.arange(0,1,.1):
                mask = (p>=low)&(p<low+.1 if low<.9 else p<=1)
                if mask.any(): metrics[key]['reliability'].append({'low':float(low),'n':int(mask.sum()),
                    'predicted':float(p[mask].mean()),'observed':float(y[mask].mean())})
        for method in c['heads']:
            a='math_only__'+method; b='mixed__'+method; delta = all_losses[b]-all_losses[a]
            boot = delta[draws].mean(axis=1); differences[(solver,method)] = float(delta.mean())
            differences_boot[(solver,method)] = boot
            auxiliary[method] = {'mixed_minus_math_nll':float(delta.mean()),'paired_95_ci':ci(boot)}
            if method != 'training_constant':
                d_a=all_losses[a]-all_losses['math_only__training_constant']
                d_b=all_losses[b]-all_losses['mixed__training_constant']
                auxiliary[method].update({'math_head_minus_constant_nll':float(d_a.mean()),
                    'mixed_head_minus_constant_nll':float(d_b.mean()),
                    'change_in_head_minus_constant_nll':float((d_b-d_a).mean()),
                    'change_in_head_minus_constant_95_ci':ci((d_b-d_a)[draws].mean(axis=1))})
        result['solvers'][solver] = {'methods':metrics,'coverage_comparison':auxiliary,
                                     'fit':read(dest/'fit.json'),
                                     'official_generation':read(dest/'complete.json')['generation']}
        result['primary'][solver] = auxiliary['final_logistic']
        result['primary'][solver]['support_criterion_met'] = auxiliary['final_logistic']['paired_95_ci'][1] < 0
    for method in c['heads']:
        result['size_interaction'][method] = {'effect_qwen17_minus_qwen8':
            differences[('qwen17',method)]-differences[('qwen8',method)],'paired_95_ci':
            ci(differences_boot[('qwen17',method)]-differences_boot[('qwen8',method)])}
    result['bootstrap'] = {'draws':len(draws),'unit':'Questions, stratified by held-out category, paired across methods and solvers',
                           'conditions_on':'Fixed training sample, fitted heads and greedy official outcomes'}
    write(ROOT/'evaluation.json',result); commit(); return result


def verify(commit):
    c = config(); rr = rows(); manifest = read(ROOT/'manifest.json'); checks = {}
    checks['code_matches_pre_outcome_manifest'] = manifest['code_sha256']==code_hashes()
    checks['records_unchanged'] = manifest['records_sha256']==sha(ROOT/'records.jsonl')
    checks['unique_ids'] = len({r['official']['question_id'] for r in rr})==1692
    checks['unique_stems'] = len({canon(r['official']['question']) for r in rr})==1692
    checks['recipes_equal_budget'] = all(sum(recipe in r['recipes'] for r in rr)==600 for recipe in c['train'])
    checks['test_domains_unseen_in_predictor_labels'] = all(r['official']['category'] not in c['test']
                                                           for r in rr if r['role']!='test')
    for solver in c['solvers']:
        dest = ROOT/solver; lock = read(dest/'prediction_lock.json'); yy = label_array(solver)
        checks[solver+'/all_binary_labels'] = bool(np.isin(yy,[0,1]).all())
        checks[solver+'/features_unchanged'] = sha(dest/'features.npy')==lock['features_sha256']
        checks[solver+'/predictions_unchanged'] = sha(dest/'logits.npz')==lock['logits_sha256']
        checks[solver+'/heads_unchanged'] = sha(dest/'fit.json')==lock['fit_sha256']
        checks[solver+'/no_test_labels_at_lock'] = not lock['test_outcomes_exist']
        checks[solver+'/source_labels_unchanged'] = all(sha(dest/'labels'/n)==h for n,h in lock['source_labels_sha256'].items())
        for cat in sorted(set(c['dev'])|set(c['test'])):
            summary = read(dest/'categories'/f'{cat}.json'); answers = read(dest/'answers'/f'{cat}.json')
            state = read(dest/'rng'/f'{cat}.json'); labels = read(dest/'labels'/f'{cat}.json')
            replay,after = replay_author_labels(answers,state['before'])
            checks[solver+'/'+cat+'/score_replay'] = replay==labels['labels'] and after==state['after']
            checks[solver+'/'+cat+'/official_counts'] = sum(replay)==summary['correct'] and len(replay)==summary['questions']
            checks[solver+'/'+cat+'/answers_unchanged'] = sha(dest/'answers'/f'{cat}.json')==summary['answers_sha256']
            if cat in c['test']: checks[solver+'/'+cat+'/generated_after_lock'] = summary['completed_unix']>lock['locked_unix']
    result = {'checks':checks,'passed':sum(checks.values()),'total':len(checks),'all_passed':all(checks.values())}
    write(ROOT/'verification.json',result); commit(); assert result['all_passed']; return result
