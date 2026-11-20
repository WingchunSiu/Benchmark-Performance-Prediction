"""Matched solver-size replication. Raw data and fitted weights stay on Modal."""
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from grade_policy import VERSION, grade_answer

CODE = Path('/root/experiment')
ROOT = Path('/runs/cs467-smaller-solver-20261106-v1')
OLD = Path('/runs/cs467-data-quality-20261028-v1')
TEST = Path('/runs/cs467-evaluation-20261106-v1')


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def config(): return read(CODE/'protocol.json')
def rows(): return [json.loads(s) for s in (ROOT/'records.jsonl').open()]
def write(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def code_snapshot():
    files=[CODE/n for n in ['experiment.py','remote.py','grade_policy.py','normalization.py','protocol.json']]
    hashes={p.name:sha(p) for p in files}
    key=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()[:16]
    dest=ROOT/'code'/key;dest.mkdir(parents=True,exist_ok=True)
    for p in files: (dest/p.name).write_bytes(p.read_bytes())
    return hashes


def prepare(commit):
    import numpy as np
    from transformers import AutoConfig, AutoTokenizer
    from math_verify import parse,verify
    cfg=config();ROOT.mkdir(exist_ok=True)
    if (ROOT/'manifest.json').exists():
        assert read(ROOT/'protocol.json')==cfg
        assert sha(ROOT/'records.jsonl')==read(ROOT/'manifest.json')['records_sha256']
        return read(ROOT/'manifest.json')
    model_cfg=AutoConfig.from_pretrained(cfg['solver'],revision=cfg['revision'])
    assert model_cfg.hidden_size==cfg['hidden_size'] and model_cfg.num_hidden_layers==cfg['layers']
    tok=AutoTokenizer.from_pretrained(cfg['solver'],revision=cfg['revision'])
    old=[json.loads(s) for s in (OLD/'records.jsonl').open()]
    test=[json.loads(s) for s in (TEST/'records.jsonl').open()]
    excluded=set(read(OLD/'quality_decisions.json')['exclude_training_indices'])
    selected=[]
    for source,items in [('controlled',old),('latest_test',test)]:
        for r in items:
            if source=='controlled' and (r['role'] not in ['train','dev_id','dev_ood'] or r['index'] in excluded):continue
            item=dict(r);item.update(index=len(selected),source_index=r['index'],origin=source,
                                    role='test' if source=='latest_test' else r['role'],original_gold=r['gold'])
            if source=='controlled' and r['index']==cfg['reference_fix']['source_index']:
                assert item['role']=='train' and verify(parse(r['gold']),parse(r'\boxed{30}'))
                item['gold']=r'\boxed{15^\circ}'
                item['reference_correction']='verified-trigonometry-reference-20261106'
            suffix=('Answer the question. Put only the option letter in \\boxed{...}.' if item['group'].startswith('mmlu_')
                    else 'Solve the problem. Put your final answer in \\boxed{...}.')
            prompt=tok.apply_chat_template([{'role':'user','content':item['problem']+'\n\n'+suffix}],tokenize=False,
                                           add_generation_prompt=True,enable_thinking=False)
            assert prompt==r['prompt'], (source,r['index'],'template_changed')
            item['prompt']=prompt;item['prompt_tokens']=len(tok.encode(prompt,add_special_tokens=False))
            item['sample_seed']=r['sample_seed'] if source=='latest_test' else 4671028+1009*r['index']
            item['n_samples']=cfg['outcomes_per_question'][item['role']]
            item['cohort']=('gsm8k' if item['source']=='gsm8k' else 'easy_math' if item.get('level',0)<=2 else 'harder_math') if item['role']=='train' else item['group']
            selected.append(item)
    counts=dict(Counter(r['role'] for r in selected));assert counts==cfg['questions'],counts
    text_hash=[hashlib.sha256(re.sub(r'\s+',' ',r['problem']).strip().encode()).hexdigest() for r in selected]
    assert len(text_hash)==len(set(text_hash))
    rng=np.random.default_rng(cfg['seed']);pilot=[]
    for cohort in ['gsm8k','easy_math','harder_math']:
        ii=[r['index'] for r in selected if r['role']=='train' and r['cohort']==cohort]
        pilot.extend(int(i) for i in rng.choice(ii,cfg['pilot']['questions_per_training_cohort'],replace=False))
    (ROOT/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
    write(ROOT/'protocol.json',cfg);write(ROOT/'pilot_indices.json',sorted(pilot))
    result={'questions':len(selected),'answers':sum(r['n_samples'] for r in selected),'roles':counts,
            'training_cohorts':dict(Counter(r['cohort'] for r in selected if r['role']=='train')),
            'test_groups':dict(Counter(r['group'] for r in selected if r['role']=='test')),
            'pilot_questions':len(pilot),'all_prompts_match_8b':True,'label_policy':VERSION,
            'verified_reference_corrections':sum(r.get('reference_correction') is not None for r in selected),
            'solver':cfg['solver'],'revision':cfg['revision'],'layers':model_cfg.num_hidden_layers,'hidden_size':model_cfg.hidden_size,
            'records_sha256':sha(ROOT/'records.jsonl'),'protocol_sha256':sha(ROOT/'protocol.json'),
            'source_hashes':{str(p):sha(p) for p in [OLD/'records.jsonl',TEST/'records.jsonl',OLD/'grades.json',TEST/'fresh_grades.json']},
            'code_sha256':code_snapshot(),'scope':cfg['scope']}
    write(ROOT/'manifest.json',result);commit();return result


def outputs17():
    out={}
    for path in sorted((ROOT/'answers').glob('batch_*.jsonl')):
        for item in map(json.loads,path.open()):
            assert item['index'] not in out
            out[item['index']]=item
    return out


def cached8b(which):
    rr=rows();wanted={r['source_index']:r['index'] for r in rr if (r['role']=='test')==(which=='test')}
    paths=sorted((TEST/'shard_0').glob('batch_*.jsonl')) if which=='test' else sorted(OLD.glob('shard_*/batch_*.jsonl'))
    result={}
    for path in paths:
        for item in map(json.loads,path.open()):
            if item['index'] in wanted:
                i=wanted[item['index']];assert i not in result
                result[i]=dict(item,index=i)
    assert len(result)==len(wanted),(which,len(result),len(wanted))
    return result


def generate(part,commit):
    from vllm import LLM, SamplingParams
    cfg=config();rr=rows()
    if part=='pilot':wanted=set(read(ROOT/'pilot_indices.json'))
    else:wanted={r['index'] for r in rr if (r['role']=='test')==(part=='test')}
    assert part in ['pilot','train_dev','test']
    if part=='test':
        lock=read(ROOT/'prediction_lock.json')
        assert sha(ROOT/'predictions_17.npz')==lock['prediction_sha256']['qwen17']
        if not (ROOT/'test_generation_started.json').exists():
            write(ROOT/'test_generation_started.json',{'unix_time':time.time(),'prediction_lock_sha256':sha(ROOT/'prediction_lock.json')})
            commit()
    complete=outputs17();pending=[rr[i] for i in sorted(wanted-set(complete))]
    path=ROOT/('generate_'+part+'.json')
    if not pending:
        if path.exists():return read(path)
        result={'part':part,'questions':len(wanted),'answers':sum(rr[i]['n_samples'] for i in wanted),'new_questions':0,'new_tokens':0,'seconds':0}
        write(path,result);commit();return result
    llm=LLM(model=cfg['solver'],revision=cfg['revision'],tokenizer_revision=cfg['revision'],dtype='bfloat16',
            max_model_len=10240,gpu_memory_utilization=.85,max_num_seqs=48,max_num_batched_tokens=8192,
            enable_chunked_prefill=True,enforce_eager=True,seed=cfg['seed'],generation_config='vllm',enable_prefix_caching=False)
    tok=llm.get_tokenizer();dest=ROOT/'answers';dest.mkdir(exist_ok=True)
    start=time.monotonic();tokens=0
    batch_size=256
    for offset in range(0,len(pending),batch_size):
        batch=pending[offset:offset+batch_size]
        produced=llm.generate([{'prompt_token_ids':tok.encode(r['prompt'],add_special_tokens=False)} for r in batch],
                              [SamplingParams(n=r['n_samples'],seed=r['sample_seed'],**cfg['sampling']) for r in batch],use_tqdm=False)
        data=[{'index':r['index'],'samples':[{'text':s.text,'tokens':len(s.token_ids),'finish_reason':s.finish_reason} for s in a.outputs]}
              for r,a in zip(batch,produced)]
        outpath=dest/f'batch_{batch[0]["index"]:05d}.jsonl';assert not outpath.exists()
        outpath.write_text(''.join(json.dumps(item)+'\n' for item in data))
        tokens+=sum(s['tokens'] for item in data for s in item['samples'])
        commit();print(json.dumps({'part':part,'done':len(wanted&set(complete))+min(offset+batch_size,len(pending)),
                                   'total':len(wanted),'seconds':round(time.monotonic()-start)}),flush=True)
    result={'part':part,'questions':len(wanted),'answers':sum(rr[i]['n_samples'] for i in wanted),
            'new_questions':len(pending),'new_tokens':tokens,'seconds':time.monotonic()-start,
            'outer_batch_questions':batch_size,'code_sha256':code_snapshot()}
    write(path,result);commit();return result


def grade_rows(solver,which):
    rr=rows()
    if which=='pilot':wanted=set(read(ROOT/'pilot_indices.json'))
    else:wanted={r['index'] for r in rr if (r['role']=='test')==(which=='test')}
    out=outputs17() if solver=='qwen17' else cached8b(which)
    assert wanted<=set(out)
    original_grades=None
    if solver=='qwen8':
        source=TEST/'fresh_grades.json' if which=='test' else OLD/'grades.json'
        original_grades={g['index']:g for g in read(source)}
    grades=[];quality=defaultdict(Counter);replay_differences=[]
    for i in sorted(wanted):
        r=rr[i];assert len(out[i]['samples'])==r['n_samples']
        ss=[grade_answer(r,s) for s in out[i]['samples']]
        if original_grades is not None:
            for j,s in enumerate(ss):
                if s['legacy_correct'] != original_grades[r['source_index']]['samples'][j]['correct']:
                    replay_differences.append({'index':i,'sample':j,'source_index':r['source_index']})
        grades.append({'index':i,'successes':sum(s['correct'] for s in ss),'n':len(ss),'samples':ss})
        keys=[r['role'],r['cohort'] if r['role']=='train' else r['group']]
        for key in set(keys):
            quality[key]['questions']+=1
            for s in ss:
                quality[key].update(answers=1,successes=int(s['correct']),failures=int(not s['correct']),
                                    legacy_successes=int(s['legacy_correct']),label_changes=int(s['label_changed']),
                                    truncated=int(s['truncated']),unparsed=int(not s['parsed']),missing_box=int(s['missing_box']),
                                    percent_unit_fixes=int(s['percent_unit_fixed']),canonical_choices=int(s['canonical_choice'] is not None))
    assert not replay_differences, ('Legacy grading replay differs; inspect before comparison.',replay_differences[:12])
    result={'solver':solver,'part':which,'label_policy':VERSION,'groups':{k:dict(v,success_rate=v['successes']/v['answers']) for k,v in quality.items()},
            'legacy_replay_differences':len(replay_differences) if original_grades is not None else None,
            'questions':len(grades),'answers':sum(g['n'] for g in grades)}
    write(ROOT/f'grades_{solver}_{which}.json',grades);write(ROOT/f'grading_{solver}_{which}.json',result)
    return result


def pilot_report(commit):
    result=grade_rows('qwen17','pilot')
    assert result['questions']==96 and result['answers']==192
    result['pipeline_valid']=all(r['unparsed']/r['answers']<.2 for k,r in result['groups'].items() if k in ['gsm8k','easy_math','harder_math'])
    write(ROOT/'pilot_report.json',result);commit();return result


def pilot_examples(commit):
    import numpy as np
    rr=rows();out=outputs17();gg=read(ROOT/'grades_qwen17_pilot.json')
    rng=np.random.default_rng(config()['seed']+1);samples=[]
    for cohort in ['gsm8k','easy_math','harder_math']:
        for correct in [True,False]:
            pairs=[(g['index'],j) for g in gg if rr[g['index']]['cohort']==cohort
                   for j,s in enumerate(g['samples']) if s['correct']==correct]
            if not pairs:continue
            i,j=pairs[int(rng.integers(len(pairs)))];r=rr[i];s=out[i]['samples'][j]
            from normalization import boxed
            samples.append({'index':i,'cohort':cohort,'correct':correct,'question':r['problem'][:1200],
                            'reference':r['gold'],'answer':boxed(s['text']),'response_tail':s['text'][-1500:]})
    write(ROOT/'pilot_manual_examples.json',samples);commit();return samples


def grade_train(commit):
    result=grade_rows('qwen17','train_dev');commit();return result


def grade_test(commit):
    assert (ROOT/'prediction_lock.json').exists()
    result={'qwen17':grade_rows('qwen17','test'),'qwen8':grade_rows('qwen8','test')}
    commit();return result


def extract(commit):
    import numpy as np
    import torch
    from transformers import AutoModel,AutoTokenizer
    if (ROOT/'extract.json').exists():return read(ROOT/'extract.json')
    cfg=config();rr=rows();tok=AutoTokenizer.from_pretrained(cfg['solver'],revision=cfg['revision'])
    tokens=[tok.encode(r['prompt'],add_special_tokens=False) for r in rr]
    model=AutoModel.from_pretrained(cfg['solver'],revision=cfg['revision'],torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    assert len(model.layers)==cfg['layers'] and model.config.hidden_size==cfg['hidden_size']
    features=np.empty((len(rr),cfg['hidden_size']),dtype=np.float16)
    order=sorted(range(len(rr)),key=lambda i:len(tokens[i]));start=time.monotonic()
    with torch.inference_mode():
        for offset in range(0,len(order),32):
            ii=order[offset:offset+32];width=max(len(tokens[i]) for i in ii)
            ids=torch.full((len(ii),width),tok.pad_token_id,device='cuda',dtype=torch.long);mask=torch.zeros_like(ids)
            for j,i in enumerate(ii):ids[j,-len(tokens[i]):]=torch.tensor(tokens[i],device='cuda');mask[j,-len(tokens[i]):]=1
            output=model(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False)
            features[ii]=output.last_hidden_state[:,-1].float().cpu().numpy()
    assert np.isfinite(features).all();np.save(ROOT/'features_17.npy',features)
    result={'shape':list(features.shape),'seconds':time.monotonic()-start,'sha256':sha(ROOT/'features_17.npy'),
            'feature_rule':cfg['features'],'code_sha256':code_snapshot()}
    write(ROOT/'extract.json',result);commit();return result


def fit_heads(solver,features):
    import joblib
    import numpy as np
    from scipy.sparse import vstack,issparse
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    import warnings
    threadpool_limits(6)
    cfg=config();rr=rows();gg={g['index']:g for g in read(ROOT/f'grades_{solver}_train_dev.json')}
    train=np.array([r['index'] for r in rr if r['role']=='train'])
    dev=np.array([r['index'] for r in rr if r['role']=='dev_id']);geometry=np.array([r['index'] for r in rr if r['role']=='dev_ood'])
    target=np.full(len(rr),np.nan)
    for i,g in gg.items():target[i]=g['successes']/g['n']
    assert len(train)==2396 and np.isfinite(target[np.r_[train,dev,geometry]]).all()
    def devscore(p):
        p=np.clip(p,1e-7,1-1e-7);loss=-target*np.log(p)-(1-target)*np.log1p(-p)
        groups=sorted({rr[int(i)]['group'] for i in dev})
        return float(.5*np.mean([loss[[int(i) for i in dev if rr[int(i)]['group']==g]].mean() for g in groups])+.5*loss[geometry].mean())
    length=np.array([[np.log1p(r['prompt_tokens']),np.log1p(len(r['problem'])),np.log1p(sum(c.isdigit() for c in r['problem'])),np.log1p(r['problem'].count('\n'))] for r in rr])
    predictions={};logits={};results={};model_hashes={};start=time.monotonic()
    for name in ['final_logistic','length','tfidf']:
        if name=='tfidf':
            trans=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=20000,sublinear_tf=True)
            trans.fit([rr[int(i)]['problem'] for i in train]);x=trans.transform([r['problem'] for r in rr])
        else:
            raw=length if name=='length' else np.asarray(features,dtype=np.float32)
            trans=StandardScaler().fit(raw[train]);x=trans.transform(raw)
        xx=vstack([x[train],x[train]]) if issparse(x) else np.concatenate([x[train],x[train]])
        binary=np.r_[np.ones(len(train)),np.zeros(len(train))];weights=np.r_[target[train],1-target[train]]
        trials=[];best=None
        for c in cfg['C_grids'][name]:
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning)
                head=LogisticRegression(C=c,max_iter=cfg['head_fit']['max_iter'],tol=cfg['head_fit']['tol']).fit(xx,binary,sample_weight=weights)
            p=head.predict_proba(x)[:,1];value=devscore(p);trials.append({'C':c,'development_nll':value})
            if best is None or value<best[0]:best=(value,c,head,p)
        loss,c,head,p=best;predictions[name]=p;logits[name]=head.decision_function(x)
        path=ROOT/'fits'/solver/(name+'.joblib');path.parent.mkdir(parents=True,exist_ok=True)
        joblib.dump({'transform':trans,'head':head,'feature':name},path);model_hashes[name]=sha(path)
        results[name]={'C':c,'development_nll':loss,'trials':trials,'train_questions':len(train),
                       'feature_dimensions':x.shape[1],'parameters':len(head.coef_[0])+1}
    rate=float(target[train].mean());assert 0<rate<1
    predictions['training_constant']=np.full(len(rr),rate)
    logits['training_constant']=np.full(len(rr),np.log(rate/(1-rate)))
    np.savez(ROOT/f'predictions_{"17" if solver=="qwen17" else "8b"}.npz',**predictions)
    np.savez(ROOT/f'logits_{solver}.npz',**logits)
    result={'solver':solver,'training_rate':rate,'training_successes':sum(gg[int(i)]['successes'] for i in train),
            'training_answers':sum(gg[int(i)]['n'] for i in train),'methods':results,'model_sha256':model_hashes,
            'seconds':time.monotonic()-start,'label_policy':VERSION,'test_labels_used':False}
    write(ROOT/f'fit_{solver}.json',result);return result


def baseline8b(commit):
    import numpy as np
    if (ROOT/'fit_qwen8.json').exists():return read(ROOT/'fit_qwen8.json')
    grade_rows('qwen8','train_dev')
    old=np.load(OLD/'features.npy',mmap_mode='r');test=np.load(TEST/'features.npy',mmap_mode='r')
    x=np.stack([(old if r['origin']=='controlled' else test)[r['source_index'],1] for r in rows()])
    result=fit_heads('qwen8',x);commit();return result


def fit(commit):
    import numpy as np
    if (ROOT/'prediction_lock.json').exists():return read(ROOT/'fit_qwen17.json')
    completed=set(outputs17())
    assert not any(r['role']=='test' for r in rows() if r['index'] in completed)
    result=fit_heads('qwen17',np.load(ROOT/'features_17.npy',mmap_mode='r'))
    lock={'records_sha256':sha(ROOT/'records.jsonl'),'features_sha256':sha(ROOT/'features_17.npy'),
          'locked_at_unix_time':time.time(),
          'protocol_sha256':sha(ROOT/'protocol.json'),'label_policy':VERSION,
          'prediction_sha256':{'qwen17':sha(ROOT/'predictions_17.npz'),'qwen8':sha(ROOT/'predictions_8b.npz')},
          'training_grade_sha256':{m:sha(ROOT/f'grades_{m}_train_dev.json') for m in ['qwen17','qwen8']},
          'fit_sha256':{m:sha(ROOT/f'fit_{m}.json') for m in ['qwen17','qwen8']},
          'code_sha256':code_snapshot(),'small_test_answers_exist':False}
    write(ROOT/'prediction_lock.json',lock);commit();return result


def status(commit):
    out=outputs17();rr=rows();counts=Counter(rr[i]['role'] for i in out)
    return {'completed_questions':dict(counts),'total_questions':len(out),
            'artifacts':{n:(ROOT/n).exists() for n in ['pilot_report.json','fit_qwen8.json','extract.json','grades_qwen17_train_dev.json','prediction_lock.json','evaluate.json']}}


def score_group(c,n,raw,logit):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    c,n,raw,logit=map(np.asarray,[c,n,raw,logit]);y=c/n;p=np.clip(raw,.005,.995)
    loss=-y*np.log(p)-(1-y)*np.log1p(-p)
    auc=None
    if 0<y.mean()<1:
        auc=float(roc_auc_score(np.r_[np.ones(len(y)),np.zeros(len(y))],np.r_[logit,logit],sample_weight=np.r_[y,1-y]))
    return {'questions':len(y),'answers':int(n.sum()),'successes':int(c.sum()),'failures':int((n-c).sum()),
            'predicted':float(raw.mean()),'observed':float(y.mean()),'forecast_error':float(raw.mean()-y.mean()),
            'nll':float(loss.mean()),'brier':float(np.mean(p*p-2*p*y+y)),'auroc':auc}


def sanity(commit):
    import numpy as np
    def row(question,gold,old=None,group='math'):
        return {'index':0,'problem':question,'gold':gold,'original_gold':old or gold,'role':'test' if group.startswith('mmlu') else 'train','group':group}
    def sample(text):return {'text':text,'finish_reason':'stop','tokens':20}
    conic='Which two conic types? C for circle, E for ellipse, H for hyperbola, P for parabola.'
    cases=[
        (row('What percentage is this?',r'$20$'),r'\boxed{20\%}',True),
        (row('Find the integer.',r'$20$'),r'\boxed{20\%}',False),
        (row(conic,r'\boxed{\text{H, E}}'),r'\boxed{E,H}',True),
        (row(conic,r'\boxed{\text{H, E}}'),r'\boxed{E,P}',False),
        (row('How many degrees in the angle?',r'\boxed{30^\circ.}'),r'\boxed{30^\circ}',True),
        (row('How many degrees in the angle?',r'\boxed{30^\circ.}'),r'\boxed{15^\circ}',False),
        (row('Find the smallest angle in degrees.',r'\boxed{15^\circ}',r'\boxed{30^\circ}'),r'\boxed{15}',True),
        (row('Find the smallest angle in degrees.',r'\boxed{15^\circ}',r'\boxed{30^\circ}'),r'\boxed{30}',False),
        (row('Choose an option.',r'\boxed{A}',group='mmlu_math'),r'\boxed{A}',True),
        (row('Choose an option.',r'\boxed{A}',group='mmlu_math'),r'\boxed{B}',False),
        (row('Choose an option.',r'\boxed{A}',group='mmlu_math'),'A',False),
        (row('Yes or No?',r'\boxed{Yes}'),r'\boxed{\text{Yes, the condition holds}}',True),
        (row('Yes or No?',r'\boxed{Yes}'),r'\boxed{No}',False),
    ]
    for i,(r,s,expected) in enumerate(cases):
        actual=grade_answer(r,sample(s))['correct'];assert actual==expected,(i,actual,expected)
    metric=score_group([1],[2],[.8],[np.log(4)])
    assert np.isclose(metric['brier'],.34)
    assert np.isclose(metric['nll'],-.5*np.log(.8)-.5*np.log(.2))
    assert metric['auroc']==.5
    metric=score_group([1],[1],[.9999],[10])
    assert metric['predicted']==.9999 and metric['auroc'] is None
    result={'checker_cases_passed':len(cases),'metric_cases_passed':4,'label_policy':VERSION}
    write(ROOT/'sanity.json',result);commit();return result


def evaluate(commit):
    import numpy as np
    cfg=config();rr=rows();lock=read(ROOT/'prediction_lock.json')
    assert sha(ROOT/'records.jsonl')==lock['records_sha256']
    test=[r for r in rr if r['role']=='test'];ii=np.array([r['index'] for r in test])
    groups=sorted({r['group'] for r in test});rng=np.random.default_rng(cfg['seed']+2)
    draws={};membership={}
    for group in groups:
        jj=np.array([j for j,r in enumerate(test) if r['group']==group]);membership[group]=jj
        strata=defaultdict(list)
        for local,j in enumerate(jj):
            r=test[int(j)];strata[r.get('subject',r['topic']) if group.startswith('mmlu_') else 'all'].append(local)
        draws[group]=np.column_stack([rng.choice(v,size=(cfg['bootstrap']['draws'],len(v)),replace=True) for v in strata.values()])
    result={};quality={};summary_draws={}
    for solver,suffix in [('qwen17','17'),('qwen8','8b')]:
        assert sha(ROOT/f'predictions_{suffix}.npz')==lock['prediction_sha256'][solver]
        gg={g['index']:g for g in read(ROOT/f'grades_{solver}_test.json')}
        c=np.array([gg[int(i)]['successes'] for i in ii]);n=np.array([gg[int(i)]['n'] for i in ii]);y=c/n
        probabilities=np.load(ROOT/f'predictions_{suffix}.npz');logits=np.load(ROOT/f'logits_{solver}.npz')
        fit=read(ROOT/f'fit_{solver}.json');rate=fit['training_rate'];methods={}
        for method in cfg['heads']:
            p=probabilities[method][ii];z=logits[method][ii];panels={};errors=[];loss_draw=[];const_draw=[];error_draw=[]
            for group in groups:
                jj=membership[group];yy=y[jj];pp=p[jj];dd=draws[group]
                panel=score_group(c[jj],n[jj],pp,z[jj]);clipped=np.clip(pp,.005,.995)
                loss=-yy*np.log(clipped)-(1-yy)*np.log1p(-clipped)
                const=-yy*np.log(rate)-(1-yy)*np.log1p(-rate)
                delta=loss-const;error=pp-yy
                panel.update(forecast_error_ci95=np.quantile(error[dd].mean(axis=1),[.025,.975]).tolist(),
                             observed_ci95=np.quantile(yy[dd].mean(axis=1),[.025,.975]).tolist(),
                             nll_difference_vs_constant=float(delta.mean()),
                             nll_difference_ci95=np.quantile(delta[dd].mean(axis=1),[.025,.975]).tolist())
                panel['nll_gain_vs_own_constant']=1-float(loss.mean()/const.mean())
                panel['nll_gain_ci95']=np.quantile(1-loss[dd].mean(axis=1)/const[dd].mean(axis=1),[.025,.975]).tolist()
                auc_draw=[]
                for sample in dd[:cfg['bootstrap']['auroc_draws']]:
                    value=score_group(c[jj][sample],n[jj][sample],pp[sample],z[jj][sample])['auroc']
                    if value is not None:auc_draw.append(value)
                panel['auroc_ci95']=np.quantile(auc_draw,[.025,.975]).tolist() if auc_draw else None
                bins=[]
                for q,bin_ids in enumerate(np.array_split(np.argsort(z[jj],kind='stable'),4),1):
                    by=yy[bin_ids];bp=pp[bin_ids]
                    bd=rng.integers(len(bin_ids),size=(2000,len(bin_ids)))
                    bins.append({'quartile':q,'questions':len(bin_ids),'predicted':float(bp.mean()),'observed':float(by.mean()),
                                 'observed_ci95':np.quantile(by[bd].mean(axis=1),[.025,.975]).tolist()})
                panel['risk_quartiles']=bins;panels[group]=panel;errors.append(abs(panel['forecast_error']))
                loss_draw.append(loss[dd].mean(axis=1));const_draw.append(const[dd].mean(axis=1));error_draw.append(np.abs(error[dd].mean(axis=1)))
            full=score_group(c,n,p,z)
            full.update(groups=panels,equal_group_nll=float(np.mean([v['nll'] for v in panels.values()])),
                        equal_group_brier=float(np.mean([v['brier'] for v in panels.values()])),
                        score_mae=float(np.mean(errors)),score_mae_ci95=np.quantile(np.mean(error_draw,axis=0),[.025,.975]).tolist())
            constant_nll=float(np.mean([(-y[membership[g]]*np.log(rate)-(1-y[membership[g]])*np.log1p(-rate)).mean() for g in groups]))
            gains=1-np.mean(loss_draw,axis=0)/np.mean(const_draw,axis=0)
            full['nll_gain_vs_own_constant']=1-full['equal_group_nll']/constant_nll
            full['nll_gain_ci95']=np.quantile(gains,[.025,.975]).tolist()
            methods[method]=full
        result[solver]={'training_rate':rate,'methods':methods,'fit':fit}
        quality[solver]=read(ROOT/f'grading_{solver}_test.json')
    out={'manifest':read(ROOT/'manifest.json'),'label_policy':VERSION,'solvers':result,'quality':quality,
         'training_quality':{m:read(ROOT/f'grading_{m}_train_dev.json') for m in ['qwen17','qwen8']},
         'pilot':read(ROOT/'pilot_report.json'),
         'generation':{part:read(ROOT/('generate_'+part+'.json')) for part in ['pilot','train_dev','test']},
         'prediction_lock_sha256':sha(ROOT/'prediction_lock.json'),'scope':cfg['scope'],
         'new_model_test_questions':800,'new_model_test_answers':1600,'subset_baseline':'deferred',
         'uncertainty':'Whole-question bootstrap conditional on fixed heads; MMLU subject allocation preserved. No training-variation intervals.',
         'code_sha256':code_snapshot()}
    write(ROOT/'evaluate.json',out);commit();return out


def error_examples(commit):
    import numpy as np
    from normalization import boxed
    rr=rows();gg=read(ROOT/'grades_qwen17_test.json');out=outputs17()
    p=np.load(ROOT/'predictions_17.npz')['final_logistic'];rng=np.random.default_rng(config()['seed']+3);result=[]
    for group in sorted({rr[g['index']]['group'] for g in gg}):
        for correct in [True,False]:
            pairs=[(g['index'],j) for g in gg if rr[g['index']]['group']==group for j,s in enumerate(g['samples']) if s['correct']==correct]
            if not pairs:continue
            i,j=pairs[int(rng.integers(len(pairs)))];r=rr[i];s=out[i]['samples'][j]
            result.append({'index':i,'source_index':r['source_index'],'sample':j,'group':group,'correct':correct,'predicted':float(p[i]),'question':r['problem'][:1400],
                           'reference':r['gold'],'answer':boxed(s['text']),'response_tail':s['text'][-1600:]})
    write(ROOT/'manual_test_examples.json',result);commit();return result


def verify_run(commit):
    import numpy as np
    cfg=config();rr=rows();manifest=read(ROOT/'manifest.json');lock=read(ROOT/'prediction_lock.json');ev=read(ROOT/'evaluate.json')
    out=outputs17();pilot=read(ROOT/'pilot_indices.json')
    checks={
        'fixed_question_counts':dict(Counter(r['role'] for r in rr))==cfg['questions'],
        'all_questions_completed_once':set(out)=={r['index'] for r in rr},
        'pilot_reused_in_training':len(pilot)==96 and all(rr[i]['role']=='train' for i in pilot),
        'answer_budget':sum(len(v['samples']) for v in out.values())==7952,
        'fixed_record_hash':sha(ROOT/'records.jsonl')==manifest['records_sha256']==lock['records_sha256'],
        'fixed_protocol_hash':sha(ROOT/'protocol.json')==manifest['protocol_sha256']==lock['protocol_sha256'],
        'feature_hash':sha(ROOT/'features_17.npy')==lock['features_sha256'],
        'feature_shape':list(np.load(ROOT/'features_17.npy',mmap_mode='r').shape)==[3456,2048],
        'exact_prompt_match':manifest['all_prompts_match_8b'],
        'test_prediction_before_generation':lock['locked_at_unix_time']<=read(ROOT/'test_generation_started.json')['unix_time'],
        'test_lock_identity':read(ROOT/'test_generation_started.json')['prediction_lock_sha256']==sha(ROOT/'prediction_lock.json'),
        'no_test_answers_at_fitting':lock['small_test_answers_exist'] is False,
        'old_features_match_source_lock':sha(OLD/'features.npy')==read(OLD/'extract.json')['sha256'],
        'test_features_match_source_lock':sha(TEST/'features.npy')==read(TEST/'prediction_lock.json')['features_sha256'],
    }
    for path,digest in manifest['source_hashes'].items():checks['source_unchanged/'+path]=sha(path)==digest
    for solver,suffix,dimension in [('qwen17','17',2048),('qwen8','8b',4096)]:
        fit=read(ROOT/f'fit_{solver}.json');pred=np.load(ROOT/f'predictions_{suffix}.npz')
        checks[solver+'/prediction_hash']=sha(ROOT/f'predictions_{suffix}.npz')==lock['prediction_sha256'][solver]
        checks[solver+'/training_grade_hash']=sha(ROOT/f'grades_{solver}_train_dev.json')==lock['training_grade_sha256'][solver]
        checks[solver+'/fit_hash']=sha(ROOT/f'fit_{solver}.json')==lock['fit_sha256'][solver]
        checks[solver+'/feature_dimensions']=fit['methods']['final_logistic']['feature_dimensions']==dimension
        checks[solver+'/own_training_rate']=np.allclose(pred['training_constant'],fit['training_rate'])
        checks[solver+'/no_test_fitting']=fit['test_labels_used'] is False
        checks[solver+'/all_methods']=set(pred.files)==set(cfg['heads'])
        for name,digest in fit['model_sha256'].items():checks[solver+'/model_hash/'+name]=sha(ROOT/'fits'/solver/(name+'.joblib'))==digest
        for part in ['train_dev','test']:
            grading=read(ROOT/f'grading_{solver}_{part}.json')
            checks[solver+'/common_checker/'+part]=grading['label_policy']==VERSION
            if solver=='qwen8':checks[solver+'/legacy_replay/'+part]=grading['legacy_replay_differences']==0
        for method,m in ev['solvers'][solver]['methods'].items():
            checks[solver+'/groups/'+method]=set(m['groups'])=={'gsm8k','math_level5','mmlu_math','mmlu_science'}
            checks[solver+'/group_counts/'+method]=all(g['questions']==200 and g['answers']==400 for g in m['groups'].values())
            checks[solver+'/mean_aggregation/'+method]=np.isclose(m['score_mae'],np.mean([abs(g['forecast_error']) for g in m['groups'].values()]))
    assert all(checks.values()),[k for k,v in checks.items() if not v]
    result={'checks':{k:bool(v) for k,v in checks.items()},'label_policy':VERSION,
            'resources':'Pipeline uses one H100 at a time; no paused expansion or subset baseline.',
            'evaluation_sha256':sha(ROOT/'evaluate.json'),'scope':cfg['scope']}
    write(ROOT/'verification.json',result);commit();return result


def training_snapshot(commit):
    """Matched training-outcome measurement; no fitted predictions or test labels."""
    import numpy as np
    rr=rows();out=outputs17();train=[r for r in rr if r['role']=='train']
    assert len(train)==2396 and {r['index'] for r in train}<=set(out)
    old={g['index']:g for g in read(ROOT/'grades_qwen8_train_dev.json')}
    measured={}
    for r in train:
        i=r['index'];ss=[grade_answer(r,s) for s in out[i]['samples']]
        measured[i]=sum(s['correct'] for s in ss)
    rng=np.random.default_rng(config()['seed']+4);summary={'qwen17':{},'qwen8':{}};paired={}
    for cohort in ['gsm8k','easy_math','harder_math']:
        ii=[r['index'] for r in train if r['cohort']==cohort]
        values={'qwen17':np.array([measured[i]/2 for i in ii]),'qwen8':np.array([old[i]['successes']/old[i]['n'] for i in ii])}
        dd=rng.integers(len(ii),size=(2000,len(ii)))
        for solver,y in values.items():
            successes=int(round(y.sum()*2));answers=len(ii)*2
            summary[solver][cohort]={'questions':len(ii),'answers':answers,'successes':successes,
                                     'failures':answers-successes,'success_rate':float(y.mean()),
                                     'observed_ci95':np.quantile(y[dd].mean(axis=1),[.025,.975]).tolist()}
        delta=values['qwen17']-values['qwen8']
        paired[cohort]={'difference':float(delta.mean()),'ci95':np.quantile(delta[dd].mean(axis=1),[.025,.975]).tolist()}
    result={'solvers':summary,'paired_difference_17_minus_8b':paired,'label_policy':VERSION,
            'scope':'Completed fixed training questions only; no predictor fitting or test evidence. Two answers per question, paired question bootstrap. This measures the observed outcome regime.',
            'records_sha256':sha(ROOT/'records.jsonl')}
    write(ROOT/'training_snapshot.json',result);commit();return result


def posthoc_checks(commit):
    """Frozen-data comparisons and bounded grading sensitivities; no refitting."""
    import numpy as np
    rr=[r for r in rows() if r['role']=='test'];ii=np.array([r['index'] for r in rr]);rng=np.random.default_rng(config()['seed']+5)
    groups=sorted({r['group'] for r in rr});draws={};membership={}
    for group in groups:
        jj=np.array([j for j,r in enumerate(rr) if r['group']==group]);membership[group]=jj;strata=defaultdict(list)
        for local,j in enumerate(jj):
            r=rr[int(j)];strata[r.get('subject',r['topic']) if group.startswith('mmlu_') else 'all'].append(local)
        draws[group]=np.column_stack([rng.choice(v,size=(2000,len(v)),replace=True) for v in strata.values()])
    data={};comparisons={};format_bound={};sensitivity={}
    for solver,suffix in [('qwen17','17'),('qwen8','8b')]:
        gg={g['index']:g for g in read(ROOT/f'grades_{solver}_test.json')};pp=np.load(ROOT/f'predictions_{suffix}.npz')
        y=np.array([gg[int(i)]['successes']/gg[int(i)]['n'] for i in ii]);raw={m:pp[m][ii] for m in pp.files}
        loss={m:-y*np.log(np.clip(p,.005,.995))-(1-y)*np.log1p(-np.clip(p,.005,.995)) for m,p in raw.items()}
        data[solver]={'y':y,'raw':raw}
        contrasts={}
        for other in ['length','tfidf']:
            boot=[];point=[];per={}
            for group in groups:
                jj=membership[group];delta=loss['final_logistic'][jj]-loss[other][jj];dd=draws[group]
                boot.append(delta[dd].mean(axis=1));point.append(delta.mean())
                per[group]={'difference':float(delta.mean()),'ci95':np.quantile(delta[dd].mean(axis=1),[.025,.975]).tolist()}
            contrasts[other]={'equal_group_nll_difference':float(np.mean(point)),
                              'ci95':np.quantile(np.mean(boot,axis=0),[.025,.975]).tolist(),'groups':per}
        comparisons[solver]=contrasts
        format_bound[solver]={};sensitivity[solver]={}
        for group in groups:
            jj=membership[group];unparsed=sum(not s['parsed'] for j in jj for s in gg[rr[int(j)]['index']]['samples'])
            answers=sum(gg[rr[int(j)]['index']]['n'] for j in jj)
            max_obs=float(y[jj].mean()+unparsed/answers)
            format_bound[solver][group]={'unparsed_answers':unparsed,'answers':answers,
                                         'observed_if_all_unparsed_counted_correct':max_obs,
                                         'remaining_overestimate':float(raw['final_logistic'][jj].mean()-max_obs)}
            keep=np.array([j for j in jj if rr[int(j)]['source_index'] not in [415,658]])
            sensitivity[solver][group]={'questions':len(keep),'observed':float(y[keep].mean()),
                                        'methods':{m:{'predicted':float(p[keep].mean()),'forecast_error':float(p[keep].mean()-y[keep].mean()),
                                                      'nll':float(loss[m][keep].mean())} for m,p in raw.items()}}
    ordering={}
    for group in groups:
        jj=membership[group];dd=draws[group]
        predicted=data['qwen17']['raw']['final_logistic'][jj]-data['qwen8']['raw']['final_logistic'][jj]
        observed=data['qwen17']['y'][jj]-data['qwen8']['y'][jj]
        ordering[group]={'predicted_17_minus_8b':float(predicted.mean()),'observed_17_minus_8b':float(observed.mean()),
                         'predicted_gap_ci95':np.quantile(predicted[dd].mean(axis=1),[.025,.975]).tolist(),
                         'observed_gap_ci95':np.quantile(observed[dd].mean(axis=1),[.025,.975]).tolist()}
    result={'head_minus_text_nll':comparisons,'unparsed_answer_upper_bound':format_bound,
            'known_reference_context_sensitivity':sensitivity,'solver_ordering':ordering,
            'scope':'Post-hoc diagnostics on the frozen completed run. No model or primary outcome changes. Excluded source IDs 415 and 658 are the two prior source-context flags, applied to all methods and both solvers.',
            'bounds_note':'The all-unparsed-correct calculation bounds only this recorded parsing-failure category; it does not certify source references or all possible grading errors.',
            'uncertainty':'2000 whole-question draws; preserve MMLU subjects; fixed heads; pointwise intervals.'}
    write(ROOT/'posthoc_checks.json',result);commit();return result


def reference_diagnostics(commit):
    """Bounded post-hoc source review; preserve official-label primary results."""
    import numpy as np
    import sympy as sp
    rr=rows();r=rr[3072]
    source={x['index']:x for x in (json.loads(line) for line in (TEST/'records.jsonl').open())}
    assert r['role']=='test' and r['group']=='mmlu_math'
    assert r['source_index']==416 and 'kernel is {0}' in r['problem']
    assert r['problem']==source[416]['problem'] and r['gold']==source[416]['gold']==r'\boxed{D}'
    assert sp.sqrt(2).is_rational is False
    primary=[ROOT/'evaluate.json',ROOT/'verification.json',ROOT/'prediction_lock.json']
    before={str(p):sha(p) for p in primary}
    selected=read(ROOT/'manual_test_examples.json')
    sample_ids=[]
    for ex in selected:
        record=rr[ex['index']]
        sample_ids.append({'index':ex['index'],'source_index':record['source_index'],
                           'group':ex['group'],'correct_under_official_label':ex['correct']})
    diagnostics={}
    for solver,suffix in [('qwen17','17'),('qwen8','8b')]:
        grades={g['index']:g for g in read(ROOT/f'grades_{solver}_test.json')}
        predictions=np.load(ROOT/f'predictions_{suffix}.npz')
        group=[x for x in rr if x['role']=='test' and x['group']=='mmlu_math']
        diagnostics[solver]={}
        for name,excluded in [('new_reference_only',{416}),('prior_flags_and_new_reference',{415,416,658})]:
            keep=[x for x in group if x['source_index'] not in excluded];ids=np.array([x['index'] for x in keep])
            y=np.array([grades[x['index']]['successes']/grades[x['index']]['n'] for x in keep])
            diagnostics[solver][name]={'questions':len(keep),'observed':float(y.mean()),'methods':{}}
            for method in predictions.files:
                raw=predictions[method][ids];p=np.clip(raw,.005,.995)
                diagnostics[solver][name]['methods'][method]={
                    'predicted':float(raw.mean()),'forecast_error':float(raw.mean()-y.mean()),
                    'nll':float((-y*np.log(p)-(1-y)*np.log1p(-p)).mean())}
    assert all(sha(Path(path))==digest for path,digest in before.items())
    result={'record':{'index':3072,'source_index':416,'group':'mmlu_math',
                      'source_record_matches':True,'official_option':'D','review_option':'C'},
            'evidence':[
                'Injectivity iff kernel zero follows from the additive-group homomorphism property; it does not require a choice of unital ring convention.',
                'Under the usual Q=rationals and R=reals notation, 1 is in Q but sqrt(2)*1 is not in Q, so Q is not an ideal of R.',
                'Thus the statements are True, False. This is separate from the prior ring-convention flag at source index 415.'
            ],
            'theorem_source':'https://sites.lsa.umich.edu/kesmith/wp-content/uploads/sites/1309/2024/07/RingHomomorphism2018.pdf',
            'selected_manual_record_ids':sample_ids,'sensitivity':diagnostics,
            'primary_hashes_unchanged':before,
            'scope':'Post-hoc manual review and exclusions only. Primary official labels, predictions, weights and metrics are unchanged. This selected sample does not estimate reference-error prevalence.'}
    write(ROOT/'reference_diagnostics.json',result);commit();return result
