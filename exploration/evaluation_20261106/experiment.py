"""Fixed-head evaluation. No fitting, calibration, or training expansion."""
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path('/runs/cs467-evaluation-20261106-v1')
OLD=Path('/runs/cs467-data-quality-20261028-v1')
BROAD=Path('/runs/cs467-generalization-eval-20261028-v1')
FRESH=Path('/runs/cs467-frozen-eval-20261101-v1')
STYLE=Path('/runs/cs467-prompt-domain-20261101-v1')
CODE=Path('/root/experiment')

def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(root=ROOT): return [json.loads(line) for line in (root/'records.jsonl').open()]
def write(p,v):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n'); t.replace(p)
def cfg(): return read(CODE/'protocol.json')

def inventory(commit):
    import joblib
    import numpy as np
    out={'runs':{},'frozen_models':{}}
    for root in [OLD,BROAD,FRESH,STYLE]:
        rr=rows(root)
        out['runs'][root.name]={'questions':len(rr),'groups':dict(Counter(r.get('group',r.get('panel','')) for r in rr)),
          'features':list(np.load(root/'features.npy',mmap_mode='r').shape),
          'files':{n:(root/n).exists() for n in ['manifest.json','prediction_lock.json','lock.json','evaluate.json','grades.json','fresh_grades.json']}}
    for name in ['all_data_final','all_data','all_data_length','all_data_tfidf']:
        p=OLD/'fits'/name/'model.joblib'; obj=joblib.load(p)
        out['frozen_models'][name]={'sha256':sha(p),'keys':list(obj),'feature':obj.get('feature'),
          'train_questions':len(np.load(p.parent/'train_indices.npy'))}
    ROOT.mkdir(exist_ok=True)
    write(ROOT/'inventory.json',out); commit(); return out

def prepare(commit):
    import numpy as np
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from math_verify import parse, verify
    from transformers import AutoTokenizer
    from scale_engine import canon, boxed
    config=cfg(); ROOT.mkdir(exist_ok=True)
    if (ROOT/'manifest.json').exists():
        assert read(ROOT/'protocol.json')==config
        assert sha(ROOT/'records.jsonl')==read(ROOT/'manifest.json')['records_sha256']
        return read(ROOT/'manifest.json')
    roots=[OLD,BROAD,FRESH,STYLE,Path('/runs/cs467-predictor-scale-20261101-v1'),
      Path('/runs/cs467-balanced-math-20261027-v2'),Path('/runs/cs467-math-swe-idbd-20261030-v1'),
      Path('/runs/cs467-future-qwen3-20261021-v1')]
    seen=set(); excluded_roots={}
    for root in roots:
        if not (root/'records.jsonl').exists(): continue
        rr=rows(root); excluded_roots[root.name]={'questions':len(rr),'records_sha256':sha(root/'records.jsonl')}
        for row in rr:
            for key in ['problem','stem','question']:
                if isinstance(row.get(key),str): seen.add(canon(row[key]))
    rng=np.random.default_rng(config['seed']); tok=AutoTokenizer.from_pretrained(config['solver'],revision=config['revision'])
    selected=[]; rejected=Counter(); source_hashes={}
    def load(source,part):
        dataset,revision=config['sources'][source]
        path=hf_hub_download(dataset,part,repo_type='dataset',revision=revision,cache_dir=str(ROOT/'source_cache'))
        source_hashes[source+'/'+part]=sha(path)
        return pd.read_parquet(path)
    def accept(row,group):
        keys={canon(row['problem']),canon(row.get('stem',row['problem']))}
        if keys & seen: rejected[group+'|prior_or_duplicate']+=1; return False
        gold=parse(row['gold'])
        if not gold or not verify(gold,gold): rejected[group+'|reference_parse']+=1; return False
        suffix=('Answer the question. Put only the option letter in \\boxed{...}.' if group.startswith('mmlu_')
          else 'Solve the problem. Put your final answer in \\boxed{...}.')
        prompt=tok.apply_chat_template([{'role':'user','content':row['problem']+'\n\n'+suffix}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        nt=len(tok.encode(prompt,add_special_tokens=False))
        if nt>2048: rejected[group+'|prompt_length']+=1; return False
        row.update(index=len(selected),group=group,panel=group,role='fresh_test',reused=False,
          n_samples=config['samples_per_question'],prompt=prompt,prompt_tokens=nt,
          question_hash=hashlib.sha256(canon(row['problem']).encode()).hexdigest(),
          sample_seed=config['seed']+1009*len(selected))
        selected.append(row); seen.update(keys); return True
    def sample(pool,n,group):
        count=0
        for i in rng.permutation(len(pool)):
            count+=int(accept(dict(pool[int(i)]),group))
            if count==n: return
        raise ValueError((group,n,count))
    gsm=load('gsm8k','main/test-00000-of-00001.parquet')
    sample([dict(source='gsm8k',topic='word_problem',level=0,source_row=int(i),source_split='test',
      problem=r['question'],gold='$'+r['answer'].split('####')[-1].strip()+'$') for i,r in gsm.iterrows()],config['groups']['gsm8k'],'gsm8k')
    pools={}
    for topic in config['math_topics']:
        df=load('math',topic+'/test-00000-of-00001.parquet')
        pools[topic]=[dict(source='math',topic=topic,level=5,source_row=int(i),source_split='test',
          problem=r['problem'],gold=boxed(r['solution'])) for i,r in df.iterrows() if r['level']=='Level 5']
        rng.shuffle(pools[topic])
    target=config['groups']['math_level5']; count=0
    while count<target:
        progress=False
        for topic in config['math_topics']:
            while pools[topic]:
                row=pools[topic].pop()
                if accept(row,'math_level5'):
                    count+=1; progress=True; break
            if count==target: break
        if not progress: raise ValueError('Insufficient eligible level-5 math questions')
    for group in ['mmlu_math','mmlu_science']:
        subjects=config[group+'_subjects']; per=config['groups'][group]//len(subjects)
        assert per*len(subjects)==config['groups'][group]
        for subject in subjects:
            df=load('mmlu',subject+'/test-00000-of-00001.parquet')
            pool=[]
            for i,r in df.iterrows():
                choices=list(r['choices']); assert len(choices)==4
                pool.append(dict(source='mmlu',topic=subject,subject=subject,level=0,source_row=int(i),source_split='test',
                  stem=r['question'],problem=r['question']+'\n'+'\n'.join(f'{chr(65+j)}. {c}' for j,c in enumerate(choices)),
                  gold='\\boxed{'+chr(65+int(r['answer']))+'}'))
            sample(pool,per,group)
    assert dict(Counter(r['group'] for r in selected))==config['groups']
    assert len({r['question_hash'] for r in selected})==len(selected)
    (ROOT/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
    write(ROOT/'protocol.json',config)
    result={'questions':len(selected),'answers':sum(r['n_samples'] for r in selected),
      'groups':config['groups'],'topics':dict(Counter(r['group']+'|'+r['topic'] for r in selected)),
      'rejected':dict(rejected),'excluded_runs':excluded_roots,'source_file_sha256':source_hashes,
      'records_sha256':sha(ROOT/'records.jsonl'),'protocol_sha256':sha(ROOT/'protocol.json'),
      'scope':config['scope'],'new_training_examples':0}
    write(ROOT/'manifest.json',result)
    snapshot=ROOT/'code'; snapshot.mkdir(exist_ok=True)
    for p in [CODE/'experiment.py',CODE/'remote.py',Path('/root/scale_engine.py'),Path('/root/style_engine.py')]:
        (snapshot/p.name).write_bytes(p.read_bytes())
    commit(); return result

def extract(commit):
    import style_engine
    style_engine.ROOT=ROOT; style_engine.CODE=CODE
    return style_engine.extract(commit)

def predict(commit):
    import sys
    sys.path.insert(0,'/root')
    import joblib
    import numpy as np
    from predictor.model import SuccessPredictor
    if (ROOT/'prediction_lock.json').exists():
        lock=read(ROOT/'prediction_lock.json')
        assert sha(ROOT/'predictions.npz')==lock['predictions_sha256']
        return lock
    assert not (ROOT/'fresh_grades.json').exists()
    rr=rows(); x=np.load(ROOT/'features.npy',mmap_mode='r'); out={}; logits={}; hashes={}
    for name,fit,column in [('final_logistic','all_data_final',1),('layer24_logistic','all_data',0)]:
        path=OLD/'fits'/fit/'model.joblib'; obj=joblib.load(path)
        if name=='final_logistic': assert sha(path)==read('/root/predictor/baseline.json')['source_model_sha256']
        model=SuccessPredictor.from_sklearn(obj['transform'],obj['head'])
        out[name]=model.predict(x[:,column],bounds=None)
        z=obj['transform'].transform(np.array(x[:,column],dtype=np.float32))
        logits[name]=obj['head'].decision_function(z); hashes[name]=sha(path)
    length=np.array([[np.log1p(r['prompt_tokens']),np.log1p(len(r['problem'])),np.log1p(sum(c.isdigit() for c in r['problem'])),np.log1p(r['problem'].count('\n'))] for r in rr])
    for name,fit,raw in [('length','all_data_length',length),('tfidf','all_data_tfidf',[r['problem'] for r in rr])]:
        path=OLD/'fits'/fit/'model.joblib'; obj=joblib.load(path); z=obj['transform'].transform(raw)
        out[name]=obj['head'].predict_proba(z)[:,1]; logits[name]=obj['head'].decision_function(z); hashes[name]=sha(path)
    p=4399/4792; out['training_constant']=np.full(len(rr),p); logits['training_constant']=np.full(len(rr),np.log(p/(1-p)))
    np.savez(ROOT/'predictions.npz',**out); np.savez(ROOT/'logits.npz',**logits)
    for source in [CODE/'experiment.py',CODE/'remote.py',Path('/root/scale_engine.py'),Path('/root/style_engine.py')]:
        (ROOT/'code'/source.name).write_bytes(source.read_bytes())
    lock={'head_sha256':hashes,'records_sha256':sha(ROOT/'records.jsonl'),'features_sha256':sha(ROOT/'features.npy'),
      'predictions_sha256':sha(ROOT/'predictions.npz'),'logits_sha256':sha(ROOT/'logits.npz'),
      'protocol_sha256':sha(ROOT/'protocol.json'),'code_sha256':sha(CODE/'experiment.py'),'no_fitting':True}
    write(ROOT/'prediction_lock.json',lock); commit(); return lock

def generate(commit):
    from vllm import LLM, SamplingParams
    config=cfg(); rr=rows(); dest=ROOT/'shard_0'; dest.mkdir(exist_ok=True)
    if (dest/'complete.json').exists(): return read(dest/'complete.json')
    assert (ROOT/'prediction_lock.json').exists()
    done={r['index'] for p in dest.glob('batch_*.jsonl') for r in map(json.loads,p.open())}
    pending=[r for r in rr if r['index'] not in done]
    llm=LLM(model=config['solver'],revision=config['revision'],tokenizer_revision=config['revision'],dtype='bfloat16',
      max_model_len=10240,gpu_memory_utilization=.85,max_num_seqs=48,max_num_batched_tokens=8192,
      enable_chunked_prefill=True,enforce_eager=True,seed=config['seed'],generation_config='vllm',enable_prefix_caching=False)
    tok=llm.get_tokenizer(); start=time.monotonic(); nt=0
    for offset in range(0,len(pending),48):
        batch=pending[offset:offset+48]
        answers=llm.generate([{'prompt_token_ids':tok.encode(r['prompt'],add_special_tokens=False)} for r in batch],
          [SamplingParams(n=r['n_samples'],seed=r['sample_seed'],**config['sampling']) for r in batch],use_tqdm=False)
        out=[{'index':r['index'],'samples':[{'text':s.text,'tokens':len(s.token_ids),'finish_reason':s.finish_reason} for s in a.outputs]} for r,a in zip(batch,answers)]
        path=dest/f"batch_{batch[0]['index']:05d}.jsonl"; assert not path.exists()
        path.write_text(''.join(json.dumps(r)+'\n' for r in out)); nt+=sum(s['tokens'] for a in out for s in a['samples'])
        commit(); print(json.dumps({'questions_done':len(done)+offset+len(batch),'questions_total':len(rr),'tokens_this_invocation':nt}),flush=True)
    result={'questions':len(rr),'answers':sum(r['n_samples'] for r in rr),'tokens_this_invocation':nt,'seconds_this_invocation':time.monotonic()-start}
    write(dest/'complete.json',result); commit(); return result

def grade(commit):
    import scale_engine
    scale_engine.ROOT=ROOT
    return scale_engine.grade(commit,fresh=True)

def summarize(rr,grades,forecasts,logits,seed):
    import sys
    sys.path.insert(0,'/root')
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from predictor.model import score
    n=len(rr); c=np.array([grades[r['index']]['successes'] for r in rr]); attempts=np.array([grades[r['index']]['n'] for r in rr]); y=c/attempts
    groups=np.array([r['group'] for r in rr]); rng=np.random.default_rng(seed)
    out={}; draws={}
    for group in sorted(set(groups)):
        ii=np.flatnonzero(groups==group); strata=defaultdict(list)
        for j,i in enumerate(ii): strata[rr[int(i)].get('subject','all')].append(j)
        draws[group]=np.column_stack([rng.choice(v,size=(2000,len(v)),replace=True) for v in strata.values()])
    constant=np.full(n,4399/4792)
    for name,raw in forecasts.items():
        p=np.clip(np.asarray(raw),.005,.995); metric=score(c,attempts,p,groups); errors=[]
        for group,row in metric['groups'].items():
            ii=np.flatnonzero(groups==group); pp=p[ii]; pr=np.asarray(raw)[ii]; yy=y[ii]; dd=draws[group]
            err=pr-yy; nll=-yy*np.log(pp)-(1-yy)*np.log1p(-pp)
            cnll=-yy*np.log(constant[ii])-(1-yy)*np.log1p(-constant[ii])
            def auc(v):
                yy2=yy[v]
                if not 0<yy2.mean()<1: return None
                return float(roc_auc_score(np.r_[np.ones(len(v)),np.zeros(len(v))],np.r_[np.asarray(logits[name])[ii][v],np.asarray(logits[name])[ii][v]],sample_weight=np.r_[yy2,1-yy2]))
            point=auc(np.arange(len(ii)))
            av=[v for d in dd[:500] if (v:=auc(d)) is not None]
            bins=[]
            for lo,hi in zip([0,.2,.4,.6,.8],[.2,.4,.6,.8,1.000001]):
                mask=(pr>=lo)&(pr<hi)
                if mask.any(): bins.append({'low':lo,'high':min(hi,1),'questions':int(mask.sum()),'predicted':float(pr[mask].mean()),'observed':float(yy[mask].mean())})
            quartiles=[]
            for q,local in enumerate(np.array_split(np.argsort(pr,kind='stable'),min(4,len(ii))),1):
                quartiles.append({'quartile':q,'questions':len(local),'predicted':float(pr[local].mean()),'observed':float(yy[local].mean())})
            first=np.array([grades[rr[int(i)]['index']]['samples'][0]['correct'] for i in ii],dtype=float)
            # Unbiased variance estimate for independent repeated Bernoulli answers,
            # conditional on these exact questions. Separate from population bootstrap.
            mc_se=float(np.sqrt(np.sum(yy*(1-yy)/(attempts[ii]-1)))/len(ii)) if np.all(attempts[ii]>1) else None
            row.update(mean_raw_prediction=float(pr.mean()),forecast_error=float(err.mean()),forecast_error_ci95=np.quantile(err[dd].mean(axis=1),[.025,.975]).tolist(),
              observed_ci95=np.quantile(yy[dd].mean(axis=1),[.025,.975]).tolist(),
              auroc=point,auroc_ci95=np.quantile(av,[.025,.975]).tolist() if av else None,
              nll_difference_vs_training_constant=float((nll-cnll).mean()),nll_difference_ci95=np.quantile((nll-cnll)[dd].mean(axis=1),[.025,.975]).tolist(),
              failures=int((attempts[ii]-c[ii]).sum()),questions_with_failure=int((c[ii]<attempts[ii]).sum()),
              hard_threshold_mean=float((pr>=.5).mean()),hard_threshold_forecast_error=float((pr>=.5).mean()-yy.mean()),
              first_outcome_observed=float(first.mean()),first_outcome_forecast_error=float(pr.mean()-first.mean()),
              fixed_question_rollout_standard_error=mc_se,valid_auroc_bootstrap_draws=len(av),
              bins=bins,risk_quartiles=quartiles)
            errors.append(float(err.mean()))
        metric['equal_group_mean_absolute_forecast_error']=float(np.mean(np.abs(errors)))
        metric['equal_group_brier']=float(np.mean([v['brier'] for v in metric['groups'].values()]))
        out[name]=metric
    return out

def evaluate(commit):
    import numpy as np
    from scale_engine import boxed
    rr=rows(); lock=read(ROOT/'prediction_lock.json')
    for f,k in [('records.jsonl','records_sha256'),('features.npy','features_sha256'),('predictions.npz','predictions_sha256'),('logits.npz','logits_sha256'),('protocol.json','protocol_sha256')]: assert sha(ROOT/f)==lock[k]
    grades={g['index']:g for g in read(ROOT/'fresh_grades.json')}; assert len(grades)==len(rr)
    assert all(grades[r['index']]['n']==cfg()['samples_per_question'] for r in rr)
    predictions=dict(np.load(ROOT/'predictions.npz')); logits=dict(np.load(ROOT/'logits.npz'))
    quality={g:Counter() for g in cfg()['groups']}
    answers={a['index']:a for p in (ROOT/'shard_0').glob('batch_*.jsonl') for a in map(json.loads,p.open())}
    assert set(answers)==set(grades)==set(range(len(rr)))
    for r in rr:
        q=quality[r['group']]; q['questions']+=1
        for sample,grade_item in zip(answers[r['index']]['samples'],grades[r['index']]['samples']):
            q['answers']+=1; q['tokens']+=sample['tokens']
            for flag in ['missing_box','truncated','percent_unit_fixed']: q[flag]+=int(grade_item[flag])
            q['unparsed']+=int(not grade_item['parsed'])
            if r['source']=='mmlu':
                final=boxed(sample['text']); match=re.fullmatch(r'\\boxed\{\s*([A-D])\s*\}',final)
                q['canonical_choices']+=int(match is not None)
                if match: q['canonical_grading_disagreements']+=int((match[1]==r['gold'][-2])!=grade_item['correct'])
    out={'manifest':read(ROOT/'manifest.json'),'prediction_lock_sha256':sha(ROOT/'prediction_lock.json'),
      'grades_sha256':sha(ROOT/'fresh_grades.json'),'metrics':summarize(rr,grades,predictions,logits,cfg()['seed']+1),
      'quality':quality,'generation':read(ROOT/'shard_0/complete.json'),'new_training_examples':0,
      'scope':cfg()['scope'],'uncertainty':cfg()['uncertainty']}
    write(ROOT/'evaluate.json',out); commit(); return out

def feature_audit(commit):
    import sys
    sys.path.insert(0,'/root')
    import joblib
    import numpy as np
    from predictor.model import SuccessPredictor
    obj=joblib.load(OLD/'fits/all_data_final/model.joblib'); model=SuccessPredictor.from_sklearn(obj['transform'],obj['head'])
    indices=np.load(OLD/'fits/all_data_final/train_indices.npy'); train_rows=rows(OLD)
    features=np.load(OLD/'features.npy',mmap_mode='r')[:,1]
    train=np.array(features[indices],dtype=np.float32); z=obj['transform'].transform(train)
    unit=train/np.linalg.norm(train,axis=1,keepdims=True)
    grade={g['index']:g for g in read(OLD/'grades.json')}; out={'training':{},'groups':{}}
    for cohort in ['gsm8k','easy_math','harder_math']:
        ii=[int(i) for i in indices if ('gsm8k' if train_rows[int(i)]['source']=='gsm8k' else 'easy_math' if train_rows[int(i)]['level']<=2 else 'harder_math')==cohort]
        c=sum(grade[i]['successes'] for i in ii); n=sum(grade[i]['n'] for i in ii)
        out['training'][cohort]={'questions':len(ii),'answers':n,'successes':c,'failures':n-c,'questions_with_failure':sum(grade[i]['successes']<grade[i]['n'] for i in ii)}
    for label,root in [('new',ROOT),('fresh500',FRESH),('broader',BROAD)]:
        rr=rows(root); h=np.array(np.load(root/'features.npy',mmap_mode='r')[:,1],dtype=np.float32)
        if label=='broader':
            use=read(root/'evaluate.json')['eligibility']['eligible_indices']; rr=[rr[i] for i in use]; h=h[use]
        gfile='grades.json' if label=='broader' else 'fresh_grades.json'; grades={g['index']:g for g in read(root/gfile)}
        std=obj['transform'].transform(h); norms=np.sqrt(np.mean(std*std,axis=1))
        normalized=h/np.linalg.norm(h,axis=1,keepdims=True)
        similarity=np.concatenate([np.max(normalized[i:i+128]@unit.T,axis=1) for i in range(0,len(h),128)])
        p=model.predict(h,bounds=None)
        for group in sorted({r.get('group',r.get('panel')) for r in rr}):
            mask=np.array([r.get('group',r.get('panel'))==group for r in rr]); ii=np.flatnonzero(mask)
            y=np.array([grades[rr[int(i)]['index']]['successes']/grades[rr[int(i)]['index']]['n'] for i in ii])
            out['groups'][label+'|'+group]={'questions':len(ii),'mean_standardized_feature_rms':float(norms[mask].mean()),
              'nearest_training_cosine_similarity_mean':float(similarity[mask].mean()),
              'nearest_training_cosine_similarity_quantiles':np.quantile(similarity[mask],[.1,.5,.9]).tolist(),
              'mean_logit':float(np.mean(std[mask]@model.coef+model.intercept)),
              'predicted':float(p[mask].mean()),'observed':float(y.mean()),'forecast_error':float((p[mask]-y).mean())}
    out['interpretation']='Descriptive representation-distance associations, not causal explanations or an OOD detector. Different frozen layer heads also differ in selected regularization. No test-driven fitting.'
    out['training_feature_rms_quantiles']=np.quantile(np.sqrt(np.mean(z*z,axis=1)),[.1,.5,.9]).tolist()
    write(ROOT/'feature_audit.json',out); commit(); return out

def historical_review(commit):
    import numpy as np
    old_rows=rows(OLD); old_grades={g['index']:g for g in read(OLD/'grades.json')}
    spec=[('first_test',OLD,lambda r:r['role'].startswith('test')),
      ('broader',BROAD,None),('fresh500',FRESH,None)]
    out={}
    for label,root,select in spec:
        rr=rows(root)
        if label=='first_test':
            ii=[r['index'] for r in rr if select(r)]; preds={'final_logistic':np.load(OLD/'fits/all_data_final/prediction.npy')[ii],
              'layer24_logistic':np.load(OLD/'fits/all_data/prediction.npy')[ii],
              'length':np.load(OLD/'fits/all_data_length/prediction.npy')[ii],
              'tfidf':np.load(OLD/'fits/all_data_tfidf/prediction.npy')[ii]}
            rr=[rr[i] for i in ii]; gg=old_grades
        elif label=='broader':
            ii=read(root/'evaluate.json')['eligibility']['eligible_indices']; rr=[rr[i] for i in ii]
            source=np.load(root/'predictions.npz')
            preds={name:source[key][ii] for name,key in [('final_logistic','all_data_final'),('layer24_logistic','all_data'),('length','all_data_length'),('tfidf','all_data_tfidf'),('verbal','verbal')]}
            gg={g['index']:g for g in read(root/'grades.json')}
        else:
            source=np.load(root/'predictions.npz'); preds={name:source[name] for name in ['final_logistic','layer24_logistic']}; gg={g['index']:g for g in read(root/'fresh_grades.json')}
        for r in rr: r['group']=r.get('group',r.get('panel'))
        preds['training_constant']=np.full(len(rr),4399/4792)
        logits={name:np.log(np.clip(p,1e-12,1-1e-12)/np.clip(1-p,1e-12,1)) for name,p in preds.items()}
        out[label]={'metrics':summarize(rr,gg,preds,logits,cfg()['seed']+2),
          'source_records_sha256':sha(root/'records.jsonl'),'scope':'Previously studied data. Retrospective audit, not a new confirmation.'}
    write(ROOT/'historical_review.json',out); commit(); return out

def audit_examples(commit):
    """Return bounded examples for manual review. Do not save raw examples locally."""
    import numpy as np
    from scale_engine import boxed
    rr=rows(); gg={g['index']:g for g in read(ROOT/'fresh_grades.json')}
    aa={a['index']:a for p in (ROOT/'shard_0').glob('batch_*.jsonl') for a in map(json.loads,p.open())}
    rng=np.random.default_rng(cfg()['seed']+3); out=[]
    for group in cfg()['groups']:
        for correct in [True,False]:
            pairs=[(r['index'],j) for r in rr if r['group']==group for j,s in enumerate(gg[r['index']]['samples']) if s['correct']==correct]
            if not pairs: continue
            i,j=pairs[int(rng.integers(len(pairs)))]; sample=aa[i]['samples'][j]
            out.append({'index':i,'sample':j,'group':group,'selection':'random_success' if correct else 'random_failure',
              'question':rr[i]['problem'][:1600],'reference':rr[i]['gold'],'answer':boxed(sample['text']),
              'response_tail':sample['text'][-1200:],'grade':gg[i]['samples'][j]})
    return out
