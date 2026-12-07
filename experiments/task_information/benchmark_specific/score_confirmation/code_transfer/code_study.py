"""Code capability forecasting with frozen transfer and matched sharing controls."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
from core import read,rows,sha,write,score_metrics,primary_error,paired_interval

HERE=Path(__file__).resolve().parent;BASE=HERE.parent
P=read(HERE/'protocol.json');R=Path(P['run']);OLD=Path(P['parent']);CONTROL=Path(P['selection_control'])
SUITES=['cruxeval_output','mbpp_plus'];SEEDS=[467,468,469]


def code_hashes():
    paths=[HERE/n for n in ['code_study.py','run_code.py','protocol.json','audit_protocol.json','official_sources.json','preflight.py']]
    paths += list((HERE/'official_crux').rglob('*.py'))+[HERE/'official_crux/LICENSE']
    paths += [BASE/n for n in ['core.py','fitting.py','debug_overestimation.py','runner.py']]
    return {str(p):sha(p) for p in paths}


def check(parents=True):
    m=read(R/'prepare.json');assert m['code_sha256']==code_hashes(),'Code changed after registration'
    assert all(sha(R/n)==h for n,h in m['artifacts_sha256'].items()),'Frozen input changed'
    if parents:assert all(sha(Path(n))==h for n,h in m['parent_sha256'].items()),'Parent changed'
    return m


def mbpp_render(prompt,tok):
    from evalplus.provider.utility import make_raw_chat_prompt
    instruction='Please provide a self-contained Python script that solves the following problem in a markdown code block:'
    response='Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:'
    class ControlledTokenizer:
        chat_template=tok.chat_template
        def apply_chat_template(self,messages,**kwargs):return tok.apply_chat_template(messages,enable_thinking=False,**kwargs)
    class TextCapture:
        chat_template=True
        def apply_chat_template(self,messages,**kwargs):return '\n\n'.join(m['content'] for m in messages)
    return (make_raw_chat_prompt(prompt.strip()+'\n',instruction,response,ControlledTokenizer()),
            make_raw_chat_prompt(prompt.strip()+'\n',instruction,response,TextCapture()))


def crux_task(dataset):
    sys.path.insert(0,str(HERE/'official_crux'))
    from official_crux.inference.tasks.output_prediction import OutputPrediction
    task=OutputPrediction.__new__(OutputPrediction);task.cot=False;task.phind_output=False
    task.stop_words=['[/ANSWER]'];task.dataset={'test':dataset};return task


def prepare(commit):
    import evalplus,importlib.metadata
    from transformers import AutoTokenizer
    if (R/'prepare.json').exists():return check()
    audit=read(R/'preflight.json');assert audit['protocol_sha256']==sha(HERE/'audit_protocol.json')
    assert audit['audit_code_sha256']==sha(HERE/'preflight.py') and audit['outcomes_read'] is False
    assert sha(R/'membership.jsonl')==audit['membership_sha256']
    sources=read(HERE/'official_sources.json');pkg=Path(evalplus.__file__).parent.parent
    assert importlib.metadata.version('evalplus')=='0.3.1'
    from urllib.request import urlopen
    package_hashes={}
    for name,digest in sources['evalplus']['files'].items():
        expected=urlopen('https://raw.githubusercontent.com/evalplus/evalplus/'+sources['evalplus']['revision']+'/'+name,timeout=60).read()
        assert hashlib.sha256(expected).hexdigest()==digest
        got=(pkg/name).read_bytes();assert got.replace(b'\r\n',b'\n')==expected.replace(b'\r\n',b'\n'),name
        package_hashes[name]=sha(pkg/name)
    for name,digest in sources['crux']['files'].items():assert sha(HERE/'official_crux'/name)==digest
    dataset={s:rows(R/(s+'.jsonl')) for s in SUITES}
    for s in SUITES:assert sha(R/(s+'.jsonl'))==audit['dataset_sha256'][s]
    tok=AutoTokenizer.from_pretrained(P['solver']['model'],revision=P['solver']['revision'])
    task=crux_task(dataset['cruxeval_output']);membership=rows(R/'membership.jsonl');prompts=[];metadata=[]
    for i,m in enumerate(membership):
        s=m['suite'];d=dataset[s][m['original_index']]
        if s=='cruxeval_output':
            text=task.get_prompt(d);content=text;limit=2048-len(tok(text)['input_ids']);stop=['[/ANSWER]']
            assert d['code'] in content and f"assert f({d['input']}) == ??" in content and limit>0
        else:
            from evalplus.provider.utility import EOS
            text,content=mbpp_render(d['prompt'],tok);limit=768;stop=list(EOS)+['\n```\n']
            assert d['prompt'].strip() in content and d['prompt'].strip() in text
        reader=content+"\nAnswer: Let's think step by step."
        st=tok(text)['input_ids'];rt=tok(reader)['input_ids']
        assert len(st)+limit<=P['solver']['model_context'] and len(rt)<=8192 and rt[-1]==13
        assert all(k not in dict(text=text,reader=reader) for k in ['output','plus_input','canonical_solution'])
        prompts.append(dict(index=i,text=text,tokens=st,reader_text=reader,reader_tokens=rt,max_new_tokens=limit,stop=stop))
        metadata.append({k:m[k] for k in ['suite','original_index','native_id','task_id','family_id','role']})
    assert len(prompts)==1178
    for s in SUITES:
        for role,n in [('train',96),('dev',32)]:assert sum(m['suite']==s and m['role']==role for m in metadata)==n
    (R/'prompts.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in prompts));write(R/'metadata.json',metadata)
    # These reservations make the new tasks visible to future project-wide audits.
    reservation=Path('/runs/cs467-nonagentic-code-20261130-v1');reservation.mkdir(exist_ok=True)
    (reservation/'reserve.jsonl').write_text(''.join(json.dumps(dict(stem=m['stem'],task_id=m['task_id'],role=m['role']))+'\n' for m in membership))
    import runner;runner.data.commit()
    frozen=read(CONTROL/'prepare.json')['frozen_sha256']
    for n in ['select.json','predict.json','fresh396_predictions.npz']:frozen[str(CONTROL/n)]=sha(CONTROL/n)
    for n in ['source_arrays.npz','anchors.json']:
        if (OLD/n).exists():frozen[str(OLD/n)]=sha(OLD/n)
    assert all(sha(Path(n))==h for n,h in frozen.items())
    code=code_hashes()
    for filename in code:
        out=R/'code'/Path(filename).relative_to(BASE);out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(Path(filename).read_bytes())
    artifacts={n:sha(R/n) for n in ['membership.jsonl','metadata.json','prompts.jsonl','preflight.json','cruxeval_output.jsonl','mbpp_plus.jsonl']}
    m=dict(registered_unix=time.time(),code_sha256=code,parent_sha256=frozen,artifacts_sha256=artifacts,
        official_package_sha256=package_hashes,counts=audit['roles'],full_counts=audit['full_counts'],
        input_checks=dict(full_prompt_content=True,gold_separate=True,no_truncation=True,reader_endpoint13=True,source_code_role_disjoint=True),
        prompt_tokens={s:dict(min=min(len(p['tokens']) for p,m in zip(prompts,metadata) if m['suite']==s),
            max=max(len(p['tokens']) for p,m in zip(prompts,metadata) if m['suite']==s)) for s in SUITES},
        no_generated_answers=not (R/'answers.jsonl').exists())
    write(R/'prepare.json',m);commit();return m


def extract(commit):
    import torch
    from transformers import AutoModel
    check()
    if (R/'extract.json').exists():return read(R/'extract.json')
    started=time.monotonic();ps=rows(R/'prompts.jsonl');meta=read(R/'metadata.json')
    model=AutoModel.from_pretrained(P['solver']['model'],revision=P['solver']['revision'],torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').cuda().eval();model.requires_grad_(False)
    def forward(tokens):
        width=max(map(len,tokens));ids=torch.full((len(tokens),width),151643,device='cuda',dtype=torch.long);mask=torch.zeros_like(ids)
        for j,t in enumerate(tokens):ids[j,-len(t):]=torch.tensor(t,device='cuda');mask[j,-len(t):]=1
        with torch.inference_mode():out=model(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False)
        return out.last_hidden_state[:,-1].float().cpu().numpy()
    anchors=read(OLD/'anchors.json');got=forward([a['tokens'] for a in anchors])
    ref=np.load(OLD/'source_arrays.npz')['features'][[a['position'] for a in anchors]]
    cos=(got*ref).sum(1)/np.sqrt((got**2).sum(1)*(ref**2).sum(1));assert cos.min()>.995 and cos.mean()>.999
    features=np.empty((len(ps),2048),np.float32);times={}
    for s in SUITES:
        indices=sorted([i for i,m in enumerate(meta) if m['suite']==s],key=lambda i:len(ps[i]['reader_tokens']))
        torch.cuda.synchronize();start=time.monotonic()
        for offset in range(0,len(indices),8):
            ii=indices[offset:offset+8];features[ii]=forward([ps[i]['reader_tokens'] for i in ii])
        torch.cuda.synchronize();times[s]=time.monotonic()-start
    np.save(R/'features.npy',features)
    cov=np.array([[0,np.log2(p['max_new_tokens'])/13,0] for p in ps],np.float32);np.save(R/'policy.npy',cov)
    result=dict(completed_unix=time.time(),seconds=time.monotonic()-started,by_suite_seconds=times,anchor_cosines=cos.tolist(),
                features_sha256=sha(R/'features.npy'),policy_sha256=sha(R/'policy.npy'),backbone_frozen=True,new_answers=0)
    write(R/'extract.json',result);commit();return result


def frozen_predict(raw,cov,groups):
    import torch,joblib
    from debug_overestimation import heads
    torch.set_num_threads(4);fit=read(OLD/'fit.json');choices=read(CONTROL/'select.json')['choices'];out={}
    for b in ['128','2183']:
        scaler,models=heads(OLD,b);x=np.column_stack([scaler.transform(raw),cov]).astype(np.float32)
        with torch.inference_mode():
            for name,mm in models.items():
                for seed,model in zip(SEEDS,mm):
                    out[f'{b}__{name}__s{seed}']=model.predict_proba(x)[:,1] if name.startswith('logistic') else model(torch.from_numpy(x)).squeeze(-1).sigmoid().numpy().astype(float)
        folder=OLD/'predictor_protocol/heads'/f'{b}__aligned_existing'
        for seed in SEEDS:
            z=np.column_stack([joblib.load(folder/f'scaler_s{seed}.joblib').transform(raw),cov]).astype(np.float32)
            for name,method,rule,mode in [('domain_moe','domain_moe','score','gate'),('uniform_experts','uniform_experts','score','uniform'),
                ('domain_moe_nll','domain_moe','nll','gate'),('uniform_experts_nll','uniform_experts','nll','uniform'),
                ('domain_moe_score_uniform_same_experts','domain_moe','score','uniform'),('domain_moe_nll_uniform_same_experts','domain_moe','nll','uniform')]:
                c=choices[b][method][rule];mm=joblib.load(folder/f"experts_c{c['c']}_s{seed}.joblib")
                ep=np.column_stack([m.predict_proba(z)[:,1] for m in mm])
                if mode=='gate':
                    gate=joblib.load(folder/f"gate_c{c['gate_c']}_s{seed}.joblib");assert list(gate.classes_)==['chemistry','engineering','math'];gp=gate.predict_proba(z)
                else:gp=np.full(ep.shape,1/3)
                out[f'{b}__{name}__s{seed}']=(ep*gp).sum(1)
        rates=fit['source_rates'][b];out[f'{b}__source_rate']=np.full(len(raw),rates['overall'])
        out[f'{b}__source_subject_rate']=np.array([rates['subjects'].get(g,rates['overall']) for g in groups])
    assert len(out)==64;return out


def predict_source(commit):
    check()
    if (R/'predict_source.json').exists():return read(R/'predict_source.json')
    start=time.monotonic();refroot=Path('/runs/cs467-moe-confirmation-20261129-v1');rr=np.load(refroot/'query_features.npy')
    rm=read(refroot/'query_metadata.json');reference=dict(np.load(CONTROL/'fresh396_predictions.npz'))
    replay=frozen_predict(rr,np.tile([0,11/13,0],(len(rr),1)),[m['group'] for m in rm])
    maximum=max(float(np.max(abs(replay[k]-reference[k]))) for k in reference);assert maximum<2e-6
    meta=read(R/'metadata.json');raw=np.load(R/'features.npy');cov=np.load(R/'policy.npy')
    pp=frozen_predict(raw,cov,[m['suite'] for m in meta]);assert not (R/'answers.jsonl').exists()
    np.savez(R/'source_predictions.npz',**pp)
    result=dict(locked_unix=time.time(),seconds=time.monotonic()-start,vectors=len(pp),parent_replayed_vectors=64,
        maximum_absolute_replay_delta=maximum,predictions_sha256=sha(R/'source_predictions.npz'),
        features_sha256=sha(R/'features.npy'),policy_sha256=sha(R/'policy.npy'),new_answers_exist=False)
    write(R/'predict_source.json',result);commit();return result


def generate(commit):
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    check()
    if (R/'generate.json').exists():return read(R/'generate.json')
    lock=read(R/'predict_source.json');assert sha(R/'source_predictions.npz')==lock['predictions_sha256']
    started=time.time();ps=rows(R/'prompts.jsonl');meta=read(R/'metadata.json')
    tok=AutoTokenizer.from_pretrained(P['solver']['model'],revision=P['solver']['revision'])
    llm=LLM(model=P['solver']['model'],revision=P['solver']['revision'],dtype='bfloat16',max_model_len=8192,
            gpu_memory_utilization=.8,max_num_seqs=64,max_num_batched_tokens=8192,enable_prefix_caching=False,seed=4671130)
    answers=[None]*len(ps);times={}
    for s in SUITES:
        ii=[i for i,m in enumerate(meta) if m['suite']==s]
        params=[SamplingParams(temperature=0,top_p=1,max_tokens=ps[i]['max_new_tokens'],stop=ps[i]['stop'],seed=4671130) for i in ii]
        start=time.monotonic();outs=llm.generate([ps[i]['text'] for i in ii],params);times[s]=time.monotonic()-start
        for i,o in zip(ii,outs):
            assert list(o.prompt_token_ids)==ps[i]['tokens']
            g=o.outputs[0];answers[i]=dict(index=i,text=g.text,generated_tokens=len(g.token_ids),finish_reason=g.finish_reason)
    assert all(a is not None for a in answers)
    (R/'answers.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in answers))
    result=dict(started_unix=started,completed_unix=time.time(),seconds=sum(times.values()),by_suite_seconds=times,
        n=len(answers),generated_tokens=sum(a['generated_tokens'] for a in answers),answers_sha256=sha(R/'answers.jsonl'),
        token_matches=len(answers),gpu=torch.cuda.get_device_name())
    write(R/'generate.json',result);commit();return result


def grade(commit):
    """Only the isolated work volume is mounted in this CPU container."""
    import subprocess,os
    check(parents=False)
    if (R/'grade.json').exists():return read(R/'grade.json')
    start=time.monotonic();meta=read(R/'metadata.json');answers=rows(R/'answers.jsonl');ps=rows(R/'prompts.jsonl')
    assert sha(R/'answers.jsonl')==read(R/'generate.json')['answers_sha256']
    assert read(R/'predict_source.json')['locked_unix']<read(R/'generate.json')['started_unix']
    crux=rows(R/'cruxeval_output.jsonl');task=crux_task(crux)
    generations={}
    for i,m in enumerate(meta):
        if m['suite']=='cruxeval_output':
            d=crux[m['original_index']];assert task.get_prompt(d)==ps[i]['text']
            generations[d['id']]=[task.postprocess_generation(ps[i]['text']+answers[i]['text'],m['original_index'])]
    write(R/'crux_generations.json',generations)
    script=HERE/'official_crux/evaluation/evaluate_generations.py'
    # Run the complete original grader against the original full800 dataset.
    evalroot=R/'crux_grader';(evalroot/'data').mkdir(parents=True,exist_ok=True);(evalroot/'evaluation').mkdir(exist_ok=True)
    (evalroot/'data/cruxeval.jsonl').write_bytes((R/'cruxeval_output.jsonl').read_bytes())
    env=dict(os.environ,PYTHONPATH=str(script.parent))
    with (R/'crux_grade.log').open('w') as log:
        subprocess.run([sys.executable,str(script),'--generations_path',str(R/'crux_generations.json'),
            '--scored_results_path',str(R/'crux_official_results.json'),'--mode','output'],cwd=evalroot/'evaluation',env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    cr=read(R/'crux_official_results.json');crlabels={k:int(v[0]) for k,v in cr['raw_scored_generations'].items()}
    from evalplus.sanitize import sanitize
    from evalplus.data import get_mbpp_plus
    problems=get_mbpp_plus(version='v0.2.0');samples=[]
    for i,m in enumerate(meta):
        if m['suite']=='mbpp_plus':
            solution=sanitize(answers[i]['text'].replace('\t','    '),entrypoint=problems[m['native_id']]['entry_point'])
            samples.append(dict(task_id=m['native_id'],solution=solution))
    (R/'mbpp_samples.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in samples))
    with (R/'mbpp_grade.log').open('w') as log:
        subprocess.run([sys.executable,'-m','evalplus.evaluate','--dataset','mbpp','--samples',str(R/'mbpp_samples.jsonl'),
            '--parallel','4','--version','v0.2.0'],stdout=log,stderr=subprocess.STDOUT,check=True)
    (R/'mbpp_official_results.json').write_bytes((R/'mbpp_samples_eval_results.json').read_bytes())
    mr=read(R/'mbpp_official_results.json');mlabels={k:int(v[0]['base_status']==v[0]['plus_status']=='pass') for k,v in mr['eval'].items()}
    y=np.array([crlabels[m['native_id']] if m['suite']=='cruxeval_output' else mlabels[m['native_id']] for m in meta])
    assert len(crlabels)==800 and len(mlabels)==378 and np.isin(y,[0,1]).all()
    assert abs(cr['pass_at_1']/100-y[:800].mean())<1e-12
    assert abs(mr['pass_at_k']['plus']['pass@1']-y[800:].mean())<1e-12
    np.save(R/'all_labels.npy',y)
    support={str(i):int(y[i]) for i,m in enumerate(meta) if m['role'] in ['train','dev']};write(R/'support_labels.json',support)
    result=dict(completed_unix=time.time(),seconds=time.monotonic()-start,graded_count=len(y),support_count=len(support),
        labels_sha256=sha(R/'all_labels.npy'),support_sha256=sha(R/'support_labels.json'),
        official_result_sha256={n:sha(R/n) for n in ['crux_official_results.json','mbpp_official_results.json']},
        original_graders_full_populations=True,isolated_work_volume_only=True)
    write(R/'grade.json',result);commit();return result


def fit_code(commit):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    check()
    if (R/'fit_code.json').exists():return read(R/'fit_code.json')
    start=time.monotonic();meta=read(R/'metadata.json');support=read(R/'support_labels.json')
    assert sha(R/'support_labels.json')==read(R/'grade.json')['support_sha256']
    roles=np.array([m['role'] for m in meta]);groups=np.array([m['suite'] for m in meta]);train=np.flatnonzero(roles=='train');dev=np.flatnonzero(roles=='dev')
    assert set(map(int,support))==set(np.r_[train,dev]) and not set(train)&set(dev)
    y=np.full(len(meta),np.nan)
    for i,value in support.items():y[int(i)]=value
    assert np.isnan(y[roles=='query']).all() and len(train)==192 and len(dev)==64
    raw=np.load(R/'features.npy');scaler=StandardScaler().fit(raw[train]);x=np.column_stack([scaler.transform(raw),np.load(R/'policy.npy')]).astype(np.float32)
    folder=R/'code_heads';folder.mkdir(exist_ok=True);joblib.dump(scaler,folder/'scaler.joblib')
    models={};trials={'pooled':[],'separate':{s:[] for s in SUITES},'moe':[]};ep={};gp={}
    def fit(indices,c,target):
        model=LogisticRegression(C=c*2015/len(indices),max_iter=3000,tol=1e-5).fit(x[indices],target)
        assert model.n_iter_.max()<3000;return model
    for c in P['code_labels']['grid']:
        model=fit(train,c,y[train]);models['pooled',c]=model
        metric=score_metrics(y[dev],model.predict_proba(x[dev])[:,1],groups[dev]);trials['pooled'].append(dict(c=c,dev_nll=metric['macro_nll'],dev_score_mae=metric['subject_mae_pp']))
        mm=[]
        for s in SUITES:
            ii=train[groups[train]==s];model=fit(ii,c,y[ii]);mm.append(model);models[s,c]=model
            dd=dev[groups[dev]==s];metric=score_metrics(y[dd],model.predict_proba(x[dd])[:,1],groups[dd])
            trials['separate'][s].append(dict(c=c,dev_nll=metric['macro_nll'],dev_score_mae=metric['subject_mae_pp']))
        ep[c]=np.column_stack([m.predict_proba(x)[:,1] for m in mm])
    for gc in P['code_labels']['gate_grid']:
        model=fit(train,gc,groups[train]);assert list(model.classes_)==SUITES;models['gate',gc]=model;gp[gc]=model.predict_proba(x)
    for c in P['code_labels']['grid']:
        for gc in P['code_labels']['gate_grid']:
            pp=(ep[c]*gp[gc]).sum(1);m=score_metrics(y[dev],pp[dev],groups[dev]);trials['moe'].append(dict(c=c,gate_c=gc,dev_nll=m['macro_nll'],dev_score_mae=m['subject_mae_pp']))
    choose=lambda rows:min(rows,key=lambda r:(r['dev_nll'],r['c'],r.get('gate_c',0)))
    choices=dict(pooled=choose(trials['pooled']),separate={s:choose(trials['separate'][s]) for s in SUITES},moe=choose(trials['moe']))
    pooled=models['pooled',choices['pooled']['c']].predict_proba(x)[:,1];separate=np.zeros(len(meta))
    for s in SUITES:
        separate[groups==s]=models[s,choices['separate'][s]['c']].predict_proba(x[groups==s])[:,1]
    c=choices['moe'];moe=(ep[c['c']]*gp[c['gate_c']]).sum(1)
    support_rate=np.array([y[np.r_[train[groups[train]==s],dev[groups[dev]==s]]].mean() for s in groups])
    pred=dict(separate_logistic=separate,pooled_logistic=pooled,domain_moe=moe,uniform_same_experts=ep[c['c']].mean(1),
        support_rate=support_rate,pooled_support_rate=np.full(len(meta),y[np.r_[train,dev]].mean()))
    np.savez(R/'code_predictions.npz',**pred)
    for name,model in models.items():joblib.dump(model,folder/('_'.join(map(str,name))+'.joblib'))
    dg={s:dict(mean_gate=gp[c['gate_c']][groups==s].mean(0).tolist(),
              route_accuracy=float((np.array(SUITES)[gp[c['gate_c']].argmax(1)][groups==s]==s).mean()),
              mean_expert_forecasts=ep[c['c']][groups==s].mean(0).tolist()) for s in SUITES}
    result=dict(locked_unix=time.time(),seconds=time.monotonic()-start,choices=choices,trials=trials,diagnostics=dg,
        train_n=len(train),dev_n=len(dev),predictions_sha256=sha(R/'code_predictions.npz'),query_labels_read=False,
        weights_sha256={str(f.relative_to(R)):sha(f) for f in sorted(folder.glob('*.joblib'))},
        source_metrics={m:{role:score_metrics(y[use],v[use],groups[use]) for role,use in [('train',train),('dev',dev)]} for m,v in pred.items()})
    write(R/'fit_code.json',result);commit();return result


def evaluate(commit):
    from sklearn.metrics import roc_auc_score
    check()
    if (R/'evaluate.json').exists():return read(R/'evaluate.json')
    start=time.monotonic();meta=read(R/'metadata.json');y=np.load(R/'all_labels.npy');groups=np.array([m['suite'] for m in meta]);roles=np.array([m['role'] for m in meta])
    transfer=read(R/'predict_source.json');adapt=read(R/'fit_code.json');grade=read(R/'grade.json');generated=read(R/'generate.json')
    checks=dict(source_lock_before_generation=transfer['locked_unix']<generated['started_unix'],previous64_replayed=transfer['parent_replayed_vectors']==64 and transfer['maximum_absolute_replay_delta']<2e-6,
        source_predictions_unchanged=sha(R/'source_predictions.npz')==transfer['predictions_sha256'],code_predictions_unchanged=sha(R/'code_predictions.npz')==adapt['predictions_sha256'],
        support_only_fitting=not adapt['query_labels_read'],full_official_populations_graded=grade['original_graders_full_populations'],
        labels_unchanged=sha(R/'all_labels.npy')==grade['labels_sha256'],all_labels_binary=bool(np.isin(y,[0,1]).all()),
        no_overlap=read(R/'preflight.json')['overlap']==dict(exact=0,lexical_ge080=0),counts=len(y)==1178 and int((roles=='query').sum())==922,
        new_weights_unchanged=all(sha(R/n)==h for n,h in adapt['weights_sha256'].items()),source_feature_hash_unchanged=sha(R/'features.npy')==transfer['features_sha256'])
    assert all(checks.values()),checks
    source=dict(np.load(R/'source_predictions.npz'));code=dict(np.load(R/'code_predictions.npz'));metrics={};summaries={}
    def metric(yy,pp,gg):
        m=score_metrics(yy,pp,gg);m['auroc']=float(roc_auc_score(yy,pp)) if len(set(yy))==2 else None;return m
    for name,pp in {**source,**{'code__'+k:v for k,v in code.items()}}.items():
        metrics[name]={}
        for s in SUITES:
            use=(groups==s)&(roles=='query');metrics[name][s]=metric(y[use],pp[use],groups[use])
    for budget in ['128','2183']:
        summaries[budget]={}
        for method in ['logistic_score','logistic_nll','mlp_score','mlp_nll','domain_moe','domain_moe_nll','uniform_experts','uniform_experts_nll','domain_moe_score_uniform_same_experts','domain_moe_nll_uniform_same_experts','source_rate','source_subject_rate']:
            keys=[f'{budget}__{method}'] if method.startswith('source_') else [f'{budget}__{method}__s{s}' for s in SEEDS]
            summaries[budget][method]=dict(primary_mae_pp=float(np.mean([metrics[k][s]['score_error_pp'] for k in keys for s in SUITES])),
                by_seed=[float(np.mean([metrics[k][s]['score_error_pp'] for s in SUITES])) for k in keys],
                suites={s:{v:float(np.mean([metrics[k][s][v] for k in keys])) for v in ['actual','predicted','score_error_pp','bias_pp','nll','brier','auroc'] if all(metrics[k][s][v] is not None for k in keys)} for s in SUITES})
    cm={m:dict(primary_mae_pp=float(np.mean([metrics['code__'+m][s]['score_error_pp'] for s in SUITES])),suites=metrics['code__'+m]) for m in code}
    q=roles=='query';comparisons={};pairs={
        'moe_minus_separate':([code['domain_moe']],[code['separate_logistic']]),
        'pooled_minus_separate':([code['pooled_logistic']],[code['separate_logistic']]),
        'moe_minus_uniform_same':([code['domain_moe']],[code['uniform_same_experts']]),
        'separate_minus_support_rate':([code['separate_logistic']],[code['support_rate']]),
        'separate_minus_source_lr':([code['separate_logistic']],[source[f'2183__logistic_nll__s{s}'] for s in SEEDS])}
    for name,(aa,bb) in pairs.items():
        a=[x[q] for x in aa];b=[x[q] for x in bb]
        comparisons[name]=dict(primary=paired_interval(y[q],a,b,groups[q],groups[q],SUITES),
            suites={s:paired_interval(y[q],a,b,groups[q],groups[q],[s]) for s in SUITES})
    official={s:dict(n=int((groups==s).sum()),correct=int(y[groups==s].sum()),score=float(y[groups==s].mean())) for s in SUITES}
    query={s:dict(n=int(((groups==s)&q).sum()),correct=int(y[(groups==s)&q].sum()),score=float(y[(groups==s)&q].mean())) for s in SUITES}
    sampling={};rng=np.random.default_rng(4671130)
    for s in SUITES:
        yy=y[q&(groups==s)];sampling[s]={}
        for b in [16,32,64,128]:
            if b>len(yy):continue
            errors=np.array([100*(rng.choice(yy,b,replace=False).mean()-yy.mean()) for _ in range(5000)])
            sampling[s][str(b)]=dict(mae_pp=float(abs(errors).mean()),rmse_pp=float(np.sqrt(np.mean(errors**2))))
    result=dict(completed_unix=time.time(),seconds=time.monotonic()-start,official_scores=official,query_scores=query,source_only=summaries,
        code_labels=cm,comparisons=comparisons,all_metrics=metrics,checks=checks,choices=adapt['choices'],routing=adapt['diagnostics'],
        full_source_metrics={k:{s:metric(y[groups==s],v[groups==s],groups[groups==s]) for s in SUITES} for k,v in source.items()},
        direct_target_sampling=sampling,cost=dict(extract=read(R/'extract.json'),source_prediction_seconds=transfer['seconds'],generate=generated,
            grade_seconds=grade['seconds'],fit_code_seconds=adapt['seconds'],code_labels=256),
        conclusion=dict(moe_minus_separate=comparisons['moe_minus_separate']['primary'],pooled_minus_separate=comparisons['pooled_minus_separate']['primary'],
            adaptation_minus_transfer=comparisons['separate_minus_source_lr']['primary']),hashes=dict(registration=sha(R/'prepare.json'),support_labels=sha(R/'support_labels.json')))
    write(R/'evaluate.json',result);commit();return result
