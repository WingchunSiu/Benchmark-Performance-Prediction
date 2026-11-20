"""Fixed-goal SWE pilot. Raw records and representations stay on Modal."""
import json, hashlib, time, tarfile
from pathlib import Path
from collections import Counter, defaultdict

ROOT=Path('/runs/cs467-swe-prediction-20261030-v1')
DATA_REV='111fa57da0c6d2039c330d0aa48e94ad3b5dac37'
BASE=f'https://huggingface.co/datasets/ZhuofengLi/Harbor-SWE-Trajectory/resolve/{DATA_REV}/'
SEED=20261030
MODEL='Qwen/Qwen3.5-9B'
MODEL_REV='c202236235762e1c871ad0ccb60c8ee5ba337b9a'

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2)+'\n')

def get(relative):
    import requests
    p=ROOT/'source'/relative
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        with requests.get(BASE+relative,stream=True,timeout=180) as r:
            r.raise_for_status()
            with p.with_suffix(p.suffix+'.tmp').open('wb') as f:
                total=0
                for b in r.iter_content(8*1024*1024):
                    f.write(b);total+=len(b)
                    if total%(128*1024*1024)==0:print(json.dumps({'download':relative,'bytes':total}),flush=True)
        p.with_suffix(p.suffix+'.tmp').replace(p)
    return p

def rows(model):
    return [json.loads(x) for x in get(f'data/{model}/train.jsonl').read_text().splitlines()]

def filter_outcomes(commit):
    """Exclude trials without a trustworthy final score; retain genuine scored failures."""
    summary={}
    for model in ['qwen3.5-9b','qwen3.5-4b']:
        raw=rows(model);kept=[];excluded=[]
        for r in raw:
            if r.get('reward') in [0,1] and r.get('outcome')=='scored':
                kept.append(r)
            else:
                excluded.append(r)
        directory=ROOT/'cleaned';directory.mkdir(exist_ok=True)
        for filename,records in [(model+'.jsonl',kept),(model+'_excluded.jsonl',excluded)]:
            (directory/filename).write_text(''.join(json.dumps(r)+'\n' for r in records))
        summary[model]={'input_records':len(raw),'retained_records':len(kept),'excluded_records':len(excluded),
            'successes':sum(r['reward']==1 for r in kept),'failures':sum(r['reward']==0 for r in kept),
            'distinct_tasks':len({r['task'] for r in kept}),
            'exclusion_categories':dict(Counter(str(r.get('recovery_classification') or r.get('exception_type') or r.get('outcome')) for r in excluded))}
        if model=='qwen3.5-9b':
            previous=json.loads((ROOT/'records.json').read_text())
            by_task=defaultdict(list)
            for r in kept:by_task[r['task']].append(r)
            assert all(r['scored']==len(by_task[r['task']]) and r['successes']==sum(x['reward'] for x in by_task[r['task']]) for r in previous)
            summary[model]['previous_training_labels_already_match_filtered_records']=True
    result={'policy':'Exclude unscored infrastructure/verifier failures from training and evaluation denominators; keep model failures with valid final scores.',
        'models':summary,'clean_data_directory':str(ROOT/'cleaned')}
    write(ROOT/'filter_outcomes.json',result);commit();return result

def shape(x,depth=0):
    if depth>4:return type(x).__name__
    if isinstance(x,dict):return {k:shape(v,depth+1) for k,v in x.items()}
    if isinstance(x,list):return {'length':len(x),'first':shape(x[0],depth+1) if x else None}
    return type(x).__name__

def status(commit):
    return {'files':[{ 'path':str(p.relative_to(ROOT)), 'bytes':p.stat().st_size} for p in ROOT.rglob('*') if p.is_file() and p.suffix in ['.tmp','.gz','.npz']]}

def inspect_collected_api(commit):
    paths=list((ROOT/'api_initial').rglob('*.json*'))
    info=json.loads((ROOT/'inspection/RUN_INFO.json').read_text())
    return {'count':len(paths),'expected_outputs':info['expected_outputs'],
        'examples':{str(p.relative_to(ROOT)):shape(json.loads(p.read_text())) for p in paths[:4]}}

def inspect_api_metadata(commit):
    p=ROOT/'api_initial/services/Qwen3.5-9B-513705/api/0001fc77b8de4e59bffa19ced397314b/metadata.json'
    meta=json.loads(p.read_text())
    config=json.loads((ROOT/'inspection/config.json').read_text())
    return {'metadata':meta,'session_id_example':rows('qwen3.5-9b')[0]['session_id'],
        'config':{k:v for k,v in config['agent']['kwargs'].items() if k!='api_base'}}

def scout(commit):
    summary={}
    for model in ['qwen3.5-9b','qwen3.5-4b']:
        rr=rows(model)
        summary[model]={'rows':len(rr),'schema':shape(rr[0]),'first_metadata':rr[0]}
    write(ROOT/'scout.json',summary);commit();return summary

def inspect_archive(commit):
    model='qwen3.5-9b'
    p=get(f'artifacts/{model}/qwen35-9b-n16-trajectories.tar.gz');commit()
    names=[];examples={}
    with tarfile.open(p,'r|gz') as tf:
        for m in tf:
            if not m.isfile():continue
            names.append(m.name)
            if m.size<2000000 and len(examples)<10 and (m.name.endswith('.json') or m.name.endswith('.jsonl')):
                raw=tf.extractfile(m).read().decode()
                try: obj=json.loads(raw) if m.name.endswith('.json') else json.loads(raw.splitlines()[0])
                except Exception:continue
                examples[m.name]={'schema':shape(obj)}
                write(ROOT/'inspection'/Path(m.name).name,obj)
            if len(names)>=100:break
    result={'first_paths':names,'examples':examples}
    write(ROOT/'inspect_archive.json',result);commit();return result

def inspect_trial(commit):
    rr=rows('qwen3.5-9b');prefix=rr[0]['archive_member']+'/'
    p=get(rr[0]['archive']);examples={};names=[]
    with tarfile.open(p,'r|gz') as tf:
        for m in tf:
            if not m.isfile() or not m.name.startswith(prefix):continue
            names.append({'path':m.name,'bytes':m.size})
            if m.name.endswith(('.json','.jsonl')):
                f=tf.extractfile(m)
                try:obj=json.loads(f.readline()) if m.name.endswith('.jsonl') else json.loads(f.read())
                except Exception:continue
                examples[m.name]={'schema':shape(obj)}
                write(ROOT/'inspection'/(m.name[len(prefix):].replace('/','__')),obj)
            if len(names)>=35:break
    info=json.loads((ROOT/'inspection/RUN_INFO.json').read_text())
    result={'paths':names,'examples':examples,'run':{k:info[k] for k in ['agent','context_length','max_output_tokens','attempt_interpretation','model_revisions','container_versions']}}
    write(ROOT/'inspect_trial.json',result);commit();return result

def collect_initial(commit):
    rr=rows('qwen3.5-9b');p=get(rr[0]['archive'])
    prefixes={r['archive_member']:r for r in rr}
    initial={};api_examples={};api_names=[];names=[];done=0
    with tarfile.open(p,'r|gz') as tf:
        for m in tf:
            if not m.isfile():continue
            names.append(m.name)
            if m.name.endswith('/agent/trajectory.json') and m.name[:-len('/agent/trajectory.json')] in prefixes:
                prefix=m.name[:-len('/agent/trajectory.json')];r=prefixes[prefix]
                obj=json.load(tf.extractfile(m));steps=obj['steps']
                users=[s for s in steps if s['source']=='user']
                assert users
                first_agent=next((s for s in steps if s['source']=='agent'),{})
                initial[r['trial']]={'trial':r['trial'],'task':r['task'],'first_user':users[0],
                    'agent_metadata':obj['agent'],'first_agent_metadata':{k:v for k,v in first_agent.items() if k in ['metrics','extra']},
                    'user_turns':len(users),'agent_steps':sum(s['source']=='agent' for s in steps)}
                done+=1
                if done%100==0:print(json.dumps({'initial_trajectories':done}),flush=True)
            is_api=('api' in m.name.lower() and m.name.endswith(('.jsonl','.json')) and not m.name.startswith('control/'))
            if is_api:
                api_names.append(m.name)
                # Store only the first record of log streams; full files stay in the archive.
                f=tf.extractfile(m)
                try:obj=json.loads(f.readline()) if m.name.endswith('.jsonl') else json.load(f)
                except Exception:continue
                dst=ROOT/'api_initial'/m.name
                write(dst,obj)
                if len(api_examples)<12:api_examples[m.name]=shape(obj)
    write(ROOT/'archive_paths.json',names);write(ROOT/'initial_trajectories.json',initial)
    info=json.loads((ROOT/'inspection/RUN_INFO.json').read_text())
    config=json.loads((ROOT/'inspection/config.json').read_text())
    result={'trajectories':len(initial),'api_files':len(api_names),'api_paths_first':api_names[:25],
        'api_schemas':api_examples,'expected_outputs':info['expected_outputs'],
        'first_user_schema':shape(next(iter(initial.values()))),
        'agent_configuration':{k:v for k,v in config['agent']['kwargs'].items() if k!='api_base'},
        'archive_file_count':len(names)}
    write(ROOT/'collect_initial.json',result);commit();return result

def prepare(commit):
    rr=rows('qwen3.5-9b');groups=defaultdict(list)
    for r in rr:groups[r['task']].append(r)
    chosen={t:sorted(rs,key=lambda r:r['trial'])[0] for t,rs in groups.items()}
    sessions={r['session_id']:t for t,r in chosen.items()}
    chosen_prefix={r['archive_member']:t for t,r in chosen.items()}
    p=get(rr[0]['archive']);found={};pending={};initial={};api_count=0
    def accept(prefix):
        v=pending[prefix];meta=v.get('metadata');req=v.get('request')
        if meta is None:return
        task=sessions.get(meta.get('session_id'))
        if task is None:
            pending.pop(prefix,None);return
        if req is None:return
        when=meta['started_at_utc']
        if task not in found or when<found[task]['started_at_utc']:
            found[task]={'request':req,'started_at_utc':when,'api_path':prefix,'archived_prompt_tokens':v.get('prompt_tokens')}
        pending.pop(prefix,None)
    with tarfile.open(p,'r|gz') as tf:
        for m in tf:
            if not m.isfile():continue
            if m.name.endswith('/agent/trajectory.json'):
                prefix=m.name[:-len('/agent/trajectory.json')]
                if prefix in chosen_prefix:
                    obj=json.load(tf.extractfile(m));steps=obj['steps'];task=chosen_prefix[prefix]
                    initial[task]={'first_user':next(s for s in steps if s['source']=='user')['message'],
                        'agent':obj['agent'],'first_metrics':next((s.get('metrics',{}) for s in steps if s['source']=='agent'),{})}
            if not m.name.startswith('services/') or '/api/' not in m.name:continue
            prefix,filename=m.name.rsplit('/',1)
            if filename=='metadata.json':
                obj=json.load(tf.extractfile(m));pending.setdefault(prefix,{})['metadata']=obj
                accept(prefix);api_count+=1
                if api_count%5000==0:print(json.dumps({'api_records_scanned':api_count,'tasks_found':len(found)}),flush=True)
            elif filename=='request.json' and m.size<200000:
                obj=json.load(tf.extractfile(m));messages=obj.get('messages',[])
                if messages and len(messages)<=2 and all(x['role'] in ['system','user'] for x in messages):
                    pending.setdefault(prefix,{})['request']=obj;accept(prefix)
            elif filename=='response.raw.json' and prefix in pending and pending[prefix].get('request'):
                obj=json.load(tf.extractfile(m));pending[prefix]['prompt_tokens']=obj.get('usage',{}).get('prompt_tokens')
                # A response may follow metadata; final usage can also be obtained from the trajectory metrics.
    assert len(initial)==len(found)==50,(len(initial),len(found),set(chosen)-set(found))
    records=[];settings=Counter();roles=Counter();consistency=[]
    for task in sorted(groups):
        rs=groups[task];scored=[r for r in rs if r['reward'] is not None]
        v=found[task];req=v['request'];messages=req['messages']
        user='\n'.join(m['content'] for m in messages if m['role']=='user')
        consistency.append(initial[task]['first_user'] in user or user in initial[task]['first_user'])
        settings[json.dumps({k:v for k,v in req.items() if k not in ['messages','model']},sort_keys=True)]+=1
        roles[','.join(m['role'] for m in messages)]+=1
        tokens=v['archived_prompt_tokens']
        if tokens is None:tokens=initial[task]['first_metrics'].get('prompt_tokens')
        records.append({'task':task,'repository':task.rsplit('-',1)[0],'successes':sum(r['reward'] for r in scored),
            'scored':len(scored),'attempts':len(rs),'chosen_trial':chosen[task]['trial'],'request':req,
            'api_path':v['api_path'],'initial_user_text':user,'archived_prompt_tokens':tokens})
    assert all(consistency),consistency
    assert len({hashlib.sha256(r['initial_user_text'].encode()).hexdigest() for r in records})==50
    write(ROOT/'records.json',records);write(ROOT/'selected_initial_trajectories.json',initial)
    info=json.loads((ROOT/'inspection/RUN_INFO.json').read_text());config=json.loads((ROOT/'inspection/config.json').read_text())
    result={'tasks':50,'scored':sum(r['scored'] for r in records),'successes':sum(r['successes'] for r in records),
        'chosen_input_rule':'lexicographically first trial ID per task, independent of outcome; earliest initial API request in that trial',
        'initial_trajectory_match':sum(consistency),'message_roles':dict(roles),'request_settings':dict(settings),
        'api_records_scanned':api_count,'repository_tasks':dict(Counter(r['repository'] for r in records)),
        'agent_settings':{k:v for k,v in config['agent']['kwargs'].items() if k!='api_base'},
        'model_revision':MODEL_REV,'dataset_revision':DATA_REV,
        'record_sha256':hashlib.sha256((ROOT/'records.json').read_bytes()).hexdigest()}
    write(ROOT/'prepare.json',result);commit();return result

def label_profile(commit):
    import numpy as np
    from scipy.stats import spearmanr
    result={};freqs={}
    for model in ['qwen3.5-9b','qwen3.5-4b']:
        rr=rows(model);groups=defaultdict(list)
        for r in rr:groups[r['task']].append(r)
        assert len(rr)==800 and len(groups)==50 and all(len(v)==16 for v in groups.values())
        counts=[];freqs[model]={}
        for task,rs in sorted(groups.items()):
            scored=[r for r in rs if r['reward'] is not None]
            assert all(r['reward'] in [0,1] for r in scored)
            k=sum(r['reward'] for r in scored);n=len(scored)
            counts.append((k,n));freqs[model][task]=k/n
        result[model]={'tasks':len(groups),'attempts':len(rr),'scored':sum(n for k,n in counts),
            'successes':sum(k for k,n in counts),'unscored':sum(16-n for k,n in counts),
            'task_weighted_success_rate':float(np.mean([k/n for k,n in counts])),
            'repository_tasks':dict(Counter(t.rsplit('-',1)[0] for t in groups)),
            'success_count_histogram':dict(Counter(str(int(k)) for k,n in counts)),
            'tasks_all_scored_fail':sum(k==0 for k,n in counts),
            'tasks_all_scored_succeed':sum(k==n for k,n in counts),
            'tasks_mixed_outcomes':sum(0<k<n for k,n in counts),
            'median_agent_steps':float(np.median([r['steps'] for r in rr]))}
    common=sorted(set(freqs['qwen3.5-9b'])&set(freqs['qwen3.5-4b']))
    result['matched_tasks']=len(common)
    result['cross_model_task_frequency_spearman']=float(spearmanr([freqs['qwen3.5-9b'][t] for t in common],[freqs['qwen3.5-4b'][t] for t in common]).statistic)
    write(ROOT/'label_profile.json',result);commit();return result

def label_reliability(commit):
    import numpy as np
    from scipy.stats import spearmanr
    rr=rows('qwen3.5-9b');groups=defaultdict(list)
    for r in rr:
        if r['reward'] is not None:groups[r['task']].append(float(r['reward']))
    rng=np.random.default_rng(SEED);corrs=[];maes=[]
    for repeat in range(200):
        a=[];b=[]
        for task,ys in sorted(groups.items()):
            vals=rng.permutation(ys);half=len(vals)//2
            a.append(vals[:half].mean());b.append(vals[half:].mean())
        corrs.append(spearmanr(a,b).statistic);maes.append(np.abs(np.array(a)-b).mean())
    result={'split_half_frequency_spearman_mean':float(np.mean(corrs)),
        'split_half_frequency_mae_mean':float(np.mean(maes)),
        'description':'200 random within-task splits of scored attempts into two halves; measures repeatability of empirical frequencies'}
    write(ROOT/'label_reliability.json',result);commit();return result

def extract(commit,pooling=False):
    import numpy as np
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    records=json.loads((ROOT/'records.json').read_text())
    variant='issue_' if pooling else ''
    if (ROOT/f'{variant}features.npz').exists():return json.loads((ROOT/f'{variant}extract.json').read_text())
    started=time.monotonic()
    tok=AutoTokenizer.from_pretrained(MODEL,revision=MODEL_REV)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,revision=MODEL_REV,dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa').eval()
    language=model.model.language_model
    assert len(language.layers)==32
    mid=[];final=[];token_counts=[];hashes=[];captured={};deltas=[];span=None;issue_token_counts=[]
    def save_mid(module,inp,out):
        h=out[0] if isinstance(out,tuple) else out
        captured['mid']=(h[0,span].float().mean(0) if pooling else h[0,-1].float()).detach().cpu().numpy()
    handle=language.layers[23].register_forward_hook(save_mid)
    load_time=time.monotonic()-started;compute_start=time.monotonic()
    for i,r in enumerate(records):
        req=r['request'];kwargs=dict(req.get('chat_template_kwargs') or {})
        if req.get('tools'):kwargs['tools']=req['tools']
        assert all(m['role'] in ['system','user'] for m in req['messages'])
        prompt=tok.apply_chat_template(req['messages'],tokenize=False,add_generation_prompt=True,**kwargs)
        tokens=tok(prompt,return_tensors='pt',add_special_tokens=False,return_offsets_mapping=pooling)
        if pooling:
            a=prompt.index('Task Description:\n')+len('Task Description:\n')
            b=prompt.index('\n\nWork efficiently and avoid repeating checks',a)
            offsets=tokens.pop('offset_mapping')[0]
            span=((offsets[:,1]>a)&(offsets[:,0]<b)).to('cuda')
            assert int(span.sum())>0
            issue_token_counts.append(int(span.sum()))
        tokens=tokens.to('cuda')
        nt=int(tokens.input_ids.shape[1]);token_counts.append(nt)
        hashes.append(hashlib.sha256(prompt.encode()).hexdigest())
        if r.get('archived_prompt_tokens') is not None:deltas.append(nt-int(r['archived_prompt_tokens']))
        with torch.inference_mode():out=language(**tokens,use_cache=False)
        mid.append(captured.pop('mid'));final.append((out.last_hidden_state[0,span].float().mean(0) if pooling else out.last_hidden_state[0,-1].float()).cpu().numpy())
        del out,tokens
        if i%10==0:print(json.dumps({'encoded':i+1,'tasks':len(records),'tokens':nt}),flush=True)
    handle.remove();torch.cuda.synchronize()
    x=np.stack(mid);z=np.stack(final)
    assert np.isfinite(x).all() and np.isfinite(z).all()
    np.savez(ROOT/f'{variant}features.npz',layer24=x.astype(np.float16),final32=z.astype(np.float16),token_counts=token_counts)
    result={'model':MODEL,'revision':MODEL_REV,'transformers':str(transformers.__version__),'torch':str(torch.__version__),
        'tasks':len(records),'shape':list(x.shape),'load_seconds':load_time,'prefill_seconds':time.monotonic()-compute_start,
        'total_prompt_tokens':sum(token_counts),'token_range':[min(token_counts),max(token_counts)],
        'archived_token_deltas':dict(Counter(str(v) for v in deltas)),
        'prompt_hashes':hashes,'gpu':'H100','features':('mean over issue-description tokens' if pooling else 'last prompt token')+' after layer 24 and final normalized layer 32',
        'issue_token_counts':issue_token_counts}
    write(ROOT/f'{variant}extract.json',result);commit();return result

def extraction_summary(commit):
    return json.loads((ROOT/'extract.json').read_text())

def fit_evaluate(commit,variant=''):
    started=time.monotonic()
    import numpy as np
    from scipy import sparse
    from scipy.stats import spearmanr
    from sklearn.model_selection import KFold, LeaveOneGroupOut
    from sklearn.preprocessing import StandardScaler, normalize
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    import joblib
    (ROOT/'heads').mkdir(exist_ok=True)
    records=json.loads((ROOT/'records.json').read_text())
    features=np.load(ROOT/f'{variant}features.npz')
    n=len(records);assert n==50
    ids=np.arange(n);rates=np.array([r['successes']/r['scored'] for r in records])
    successes=np.array([r['successes'] for r in records]);trials=np.array([r['scored'] for r in records])
    repos=np.array([r['repository'] for r in records])
    texts=[r['initial_user_text'] for r in records]
    lengths=np.array([[np.log1p(len(t)),np.log1p(t.count('\n')),np.log1p(t.count('```')),np.log1p(t.count('Traceback'))] for t in texts])
    hidden={'layer24':normalize(features['layer24'].astype(float)), 'final32':normalize(features['final32'].astype(float))}
    Cs=[.01,.1,1.,10.,100.]
    def loss(y,p):
        p=np.clip(p,1e-6,1-1e-6)
        return -(y*np.log(p)+(1-y)*np.log1p(-p))
    def fit(method,train,test,C):
        prior=(rates[train].sum()+.5)/(len(train)+1)
        if method=='constant':return np.full(len(test),prior),np.full(len(train),prior),None
        if method=='repository':
            def pred(ii):
                same=train[repos[train]==repos[ii]]
                return (rates[same].sum()+5*prior)/(len(same)+5)
            return np.array([pred(i) for i in test]),np.array([pred(i) for i in train]),None
        if method=='text':
            prep=TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=6000,sublinear_tf=True)
            xt=prep.fit_transform([texts[i] for i in train]);xv=prep.transform([texts[i] for i in test])
        elif method=='length':
            prep=StandardScaler();xt=prep.fit_transform(lengths[train]);xv=prep.transform(lengths[test])
        else:
            prep=None;xt=hidden[method][train];xv=hidden[method][test]
        # Two weighted outcomes per task implement the binomial likelihood,
        # with equal total weight per task rather than treating 16 repeats as 16 new tasks.
        xx=sparse.vstack([xt,xt]) if sparse.issparse(xt) else np.concatenate([xt,xt])
        yy=np.r_[np.ones(len(train)),np.zeros(len(train))]
        ww=np.r_[rates[train],1-rates[train]]
        head=LogisticRegression(C=C,solver='lbfgs',max_iter=2000,tol=1e-8)
        head.fit(xx,yy,sample_weight=ww)
        return head.predict_proba(xv)[:,1],head.predict_proba(xt)[:,1],(prep,head)
    def choose(method,train,seed,by_repo=False):
        if method in ['constant','repository']:return None,[]
        splitter=LeaveOneGroupOut().split(train,groups=repos[train]) if by_repo and len(set(repos[train]))>2 else KFold(4,shuffle=True,random_state=seed).split(train)
        splits=[(train[a],train[b]) for a,b in splitter]
        scores=[]
        for C in Cs:
            all_losses=[]
            for a,b in splits:
                pred,_,_=fit(method,a,b,C);all_losses.extend(loss(rates[b],pred))
            scores.append(float(np.mean(all_losses)))
        return Cs[int(np.argmin(scores))],scores
    methods=['constant','repository','length','text','layer24','final32']
    outer=list(KFold(5,shuffle=True,random_state=SEED).split(ids))
    predictions={};selections={};train_losses={}
    for size in [20,40]:
        for method in methods:
            name=f'{method}_n{size}';p=np.full(n,np.nan);details=[];tl=[]
            for fold,(tr,te) in enumerate(outer):
                train=np.random.default_rng(SEED+fold).permutation(tr)[:size]
                C,inner=choose(method,train,SEED+100+fold)
                q,tp,obj=fit(method,train,te,C);p[te]=q;tl.extend(loss(rates[train],tp))
                assert not set(train)&set(te)
                details.append({'fold':fold,'train_tasks':len(train),'test_tasks':len(te),'C':C,'inner_scores':inner})
                if obj is not None:joblib.dump(obj,ROOT/f'heads/{variant}{name}_fold{fold}.joblib')
            assert np.isfinite(p).all()
            predictions[name]=p;selections[name]=details;train_losses[name]=float(np.mean(tl))
            print(json.dumps({'fitted':name,'nll':float(loss(rates,p).mean())}),flush=True)
    # A stronger new-repository check, using the same inner selection principle.
    for method in methods:
        name=f'{method}_new_repository';p=np.full(n,np.nan);details=[];tl=[]
        for fold,(train,te) in enumerate(LeaveOneGroupOut().split(ids,groups=repos)):
            C,inner=choose(method,train,SEED+200+fold,by_repo=True)
            q,tp,_=fit(method,train,te,C);p[te]=q;tl.extend(loss(rates[train],tp))
            details.append({'repository':str(repos[te][0]),'train_tasks':len(train),'test_tasks':len(te),'C':C,'inner_scores':inner})
        predictions[name]=p;selections[name]=details;train_losses[name]=float(np.mean(tl))
    metrics={}
    for name,p in predictions.items():
        y=np.repeat([1,0],n);pp=np.r_[p,p];ww=np.r_[successes,trials-successes]
        auc=float(roc_auc_score(y,pp,sample_weight=ww))
        corr=float(spearmanr(rates,p).statistic) if np.std(p)>0 else 0.
        order=np.argsort(p)
        metrics[name]={'predicted_mean':float(p.mean()),'actual_mean':float(rates.mean()),
            'nll':float(loss(rates,p).mean()),'training_nll':train_losses[name],
            'task_frequency_mae':float(np.abs(rates-p).mean()),'task_frequency_rmse':float(np.sqrt(np.mean((rates-p)**2))),
            'attempt_auroc':auc,'task_frequency_spearman':corr,
            'lowest_ten_actual_rate':float(rates[order[:10]].mean()),'highest_ten_actual_rate':float(rates[order[-10:]].mean())}
    rng=np.random.default_rng(SEED);bs=rng.integers(0,n,(4000,n));comparisons={}
    for name,p in predictions.items():
        suffix='new_repository' if name.endswith('new_repository') else name.rsplit('_',1)[1]
        base=predictions['constant_'+suffix]
        diff=loss(rates,p)-loss(rates,base);sampled=diff[bs].mean(1)
        comparisons[name]={'nll_difference_vs_constant':float(diff.mean()),'task_bootstrap_95_interval':np.quantile(sampled,[.025,.975]).tolist()}
    np.savez(ROOT/f'{variant}predictions.npz',**predictions,rates=rates,successes=successes,trials=trials)
    write(ROOT/f'{variant}folds.json',[{'train':[records[i]['task'] for i in a],'test':[records[i]['task'] for i in b]} for a,b in outer])
    result={'tasks':n,'metrics':metrics,'comparisons':comparisons,'selection':selections,
        'fit_seconds':time.monotonic()-started,
        'by_repository':{repo:{'tasks':int((repos==repo).sum()),'actual_rate':float(rates[repos==repo].mean()),
            'methods':{name:{'predicted_mean':float(p[repos==repo].mean()),'nll':float(loss(rates[repos==repo],p[repos==repo]).mean()),'mae':float(np.abs(rates[repos==repo]-p[repos==repo]).mean())} for name,p in predictions.items() if name.endswith(('n40','new_repository'))}} for repo in sorted(set(repos))},
        'probability_bin_summary':{name:[{'tasks':10,'predicted':float(p[ix].mean()),'observed':float(rates[ix].mean())} for ix in np.array_split(np.argsort(p),5)] for name,p in predictions.items() if name.endswith('n40')},
        'method':'nested task-disjoint cross-validation; equal task weight; unscored outcomes excluded',
        'feature_sha256':hashlib.sha256((ROOT/f'{variant}features.npz').read_bytes()).hexdigest()}
    write(ROOT/f'{variant}fit_evaluate.json',result);commit();return result

def fit_issue(commit):
    return fit_evaluate(commit,variant='issue_')

def cleanup_scratch(commit):
    import shutil
    p=ROOT/'api_initial'
    if p.exists():shutil.rmtree(p)
    commit();return {'removed':'duplicate API extraction scratch directory','preserved':'original public archive, selected initial requests, all experiment artifacts'}

def audit_cases(commit):
    import numpy as np
    records=json.loads((ROOT/'records.json').read_text());pp=np.load(ROOT/'predictions.npz')
    y=pp['rates'];p=pp['final32_n40'];order=np.argsort(np.abs(p-y))
    selected=list(order[-6:])+list(order[:2])
    return [{'task':records[i]['task'],'successes':records[i]['successes'],'scored':records[i]['scored'],
        'predicted_final32':float(p[i]),'predicted_layer24':float(pp['layer24_n40'][i]),
        'predicted_text':float(pp['text_n40'][i]),'initial_user_text':records[i]['initial_user_text'][:6500]} for i in selected]

def verify(commit):
    import numpy as np
    import joblib
    from sklearn.preprocessing import normalize
    records=json.loads((ROOT/'records.json').read_text());tasks=[r['task'] for r in records]
    summaries={}
    for variant in ['', 'issue_']:
        if not (ROOT/f'{variant}predictions.npz').exists():continue
        report=json.loads((ROOT/f'{variant}fit_evaluate.json').read_text())
        folds=json.loads((ROOT/f'{variant}folds.json').read_text())
        features=np.load(ROOT/f'{variant}features.npz');pred=np.load(ROOT/f'{variant}predictions.npz')
        assert report['feature_sha256']==hashlib.sha256((ROOT/f'{variant}features.npz').read_bytes()).hexdigest()
        tested=[]
        for fold in folds:
            assert len(fold['train'])==40 and len(fold['test'])==10
            assert not set(fold['train'])&set(fold['test'])
            tested.extend(fold['test'])
        assert sorted(tested)==sorted(tasks) and len(set(tested))==50
        maxdiff=0.;similarity={}
        for method in ['layer24','final32']:
            x=normalize(features[method].astype(float))
            pairwise=(x@x.T)[np.triu_indices(len(x),1)]
            similarity[method]={'median_pairwise_cosine':float(np.median(pairwise)),'min_pairwise_cosine':float(pairwise.min())}
            for k,fold in enumerate(folds):
                idx=[tasks.index(t) for t in fold['test']]
                prep,head=joblib.load(ROOT/f'heads/{variant}{method}_n40_fold{k}.joblib')
                pp=head.predict_proba(x[idx])[:,1]
                maxdiff=max(maxdiff,float(np.abs(pp-pred[f'{method}_n40'][idx]).max()))
                assert np.allclose(pp,pred[f'{method}_n40'][idx],atol=1e-12)
        for name in report['metrics']:
            pp=pred[name];assert np.isfinite(pp).all() and np.all((pp>0)&(pp<1))
            assert np.isclose(np.abs(pp-pred['rates']).mean(),report['metrics'][name]['task_frequency_mae'])
        summaries[variant or 'last_token']={'task_split_integrity':True,'feature_checksum':True,'reloaded_head_max_prediction_difference':maxdiff,'saved_metrics_recomputed':True,'representation_similarity':similarity}
    if 'issue_' in summaries:
        first=json.loads((ROOT/'folds.json').read_text());second=json.loads((ROOT/'issue_folds.json').read_text())
        assert first==second
        for name in ['constant_n40','repository_n40','text_n40','length_n40']:
            assert np.array_equal(np.load(ROOT/'predictions.npz')[name],np.load(ROOT/'issue_predictions.npz')[name])
    result={'checks':summaries,'same_folds_and_baselines_for_pooling_followup':True}
    write(ROOT/'verify.json',result);commit();return result

def finalize(commit):
    checked=json.loads((ROOT/'verify.json').read_text())
    import shutil
    report=Path('/root/experiment/RESULTS.md')
    if report.exists():shutil.copyfile(report,ROOT/'RESULTS.md')
    cleaned=cleanup_scratch(commit)
    return {'verification':checked,'scratch_cleanup':cleaned,'cloud_report':str(ROOT/'RESULTS.md')}
