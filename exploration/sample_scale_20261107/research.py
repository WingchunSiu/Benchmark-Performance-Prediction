"""Collect new training labels and fit a fixed, nested sample-size learning curve."""
import copy
import hashlib
import json
from pathlib import Path
import random
import time
from collections import Counter
import numpy as np
import pandas as pd
import joblib
from scipy.special import expit
import official_io as io
import parent_impl as ref
from sizing import degrees,sanity as capacity_sanity

CODE=Path('/root/sample_scale')
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def config():return read(CODE/'protocol.json')
def roots():
    c=config();return Path(c['run']),Path(c['source_run']),Path(c['domain_run'])
def initialize():
    ref.CODE=CODE;io.CODE=CODE;io.ROOT=roots()[0]/'fresh'
def rows(path):return [json.loads(line) for line in Path(path).open()]
def code_hashes():
    names=['research.py','remote.py','protocol.json','DESIGN.md','parent_impl.py','sizing.py','official_io.py','official_sources.json',
           'official/evaluate_from_local.py','official/cot_prompt_lib/initial_prompt.txt','official/LICENSE']
    return {n:sha(CODE/n) for n in names}
def source_hashes():
    _,base,domain=roots();names={base:['records.jsonl','manifest.json','validation.json','verification.json','code/research.py'],
                               domain:['records.jsonl','manifest.json','verification.json','code/research.py','evaluation.json']}
    for s in config()['solvers']:
        names[base]+=[s+'/'+n for n in ['features.npy','features.json','prompts.jsonl','fit.json','logits.npz']]
        names[base]+=[f'{s}/labels/{cat}.json' for cat in config()['categories']+list(config()['cached_shift_test'])]
        names[domain]+=[s+'/'+n for n in ['features.npy','prompts.jsonl','heads.joblib','fit.json','prediction_lock.json','logits.npz']]
        names[domain]+=[f'{s}/labels/{cat}.json' for cat in config()['categories']]
    return {str(root/n):sha(root/n) for root,files in names.items() for n in files}

def prepare(commit):
    from transformers import AutoTokenizer
    initialize();c=config();root,base,domain=roots();root.mkdir(exist_ok=True)
    if (root/'manifest.json').exists():
        v=read(root/'manifest.json');assert v['code_sha256']==code_hashes() and v['source_sha256']==source_hashes();return v
    assert read(base/'verification.json')['all_passed'] and read(domain/'verification.json')['all_passed']
    assert sha(CODE/'official_io.py')==sha(base/'code/research.py')
    assert sha(CODE/'parent_impl.py')==sha(domain/'code/research.py')
    checks={'capacity':capacity_sanity(),'mixture':ref.sanity()}
    old=rows(base/'records.jsonl');test=rows(domain/'records.jsonl')
    raw=list((base/'source_cache').rglob('test-00000-of-00001.parquet'));assert len(raw)==1
    assert sha(raw[0])==read(base/'manifest.json')['source_sha256']['test']
    candidates=pd.read_parquet(raw[0]).to_dict('records');reserved=set();reservations={}
    for pattern in ['cs467-*/reserve.jsonl','cs467-*/records.jsonl']:
        for p in sorted(Path('/runs').glob(pattern)):
            if p.parent==root or root in p.parents:continue
            reservations[str(p)]=sha(p)
            for r in rows(p):
                stem=r.get('official',{}).get('question',r.get('stem',r.get('problem','')))
                if stem:reserved.add(io.canon(stem))
    fresh=[];available={};seen=set(reserved);module=io.official()
    for cat,n in c['fresh_train_counts'].items():
        pool=sorted([r for r in candidates if r['category']==cat],key=lambda r:int(r['question_id']))
        random.Random(str(c['seed'])+'/'+cat).shuffle(pool);chosen=[]
        for r in pool:
            stem=io.canon(r['question'])
            if stem in seen:continue
            seen.add(stem);chosen.append(copy.deepcopy(r))
            if len(chosen)==n:break
        assert len(chosen)==n,(cat,len(chosen),n);available[cat]={'selected':n}
        for r in chosen:
            r['options']=list(r['options']);r['answer_index']=int(r['answer_index']);r['question_id']=int(r['question_id'])
        for r in module.preprocess(chosen):fresh.append({'index':len(fresh),'role':'train','official':r})
    assert len(fresh)==1100
    freshroot=root/'fresh';freshroot.mkdir(exist_ok=True)
    (freshroot/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in fresh))
    (freshroot/'validation.json').write_bytes((base/'validation.json').read_bytes())
    (root/'reserve.jsonl').write_text(''.join(json.dumps({'stem':r['official']['question'],'role':'train'})+'\n' for r in fresh))
    master=[]
    def add(r,role,source,index,position=None):
        v={'index':len(master),'role':role,'source':source,'source_index':index,'official':copy.deepcopy(r['official'])}
        if position is not None:v['domain_position']=position
        master.append(v)
    for cat in c['categories']:
        cached=[(i,r) for i,r in enumerate(old) if r['role']=='train' and r['official']['category']==cat]
        more=[(i,r) for i,r in enumerate(fresh) if r['official']['category']==cat]
        for j,(source,i,r) in enumerate([('official',i,r) for i,r in cached]+[('fresh',i,r) for i,r in more]):add(r,'train',source,i,j)
        assert len(cached)+len(more)==700
    for i,r in enumerate(old):
        if r['role']=='dev':add(r,'dev','official',i)
    for i,r in enumerate(test):add(r,'test','domain_test',i)
    for i,r in enumerate(old):
        if r['role']=='test':add(r,'shift','official',i)
    assert len(master)==3392 and len({r['official']['question_id'] for r in master})==3392
    assert len({io.canon(r['official']['question']) for r in master})==3392
    anchor=[r['source_index'] for r in master if r['role']=='train' and r['domain_position']<200]
    assert sorted(anchor)==[i for i,r in enumerate(old) if 'mixed' in r['recipes']]
    (root/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in master))
    prompt_stats={};examples=read(freshroot/'validation.json')
    for solver,spec in c['solvers'].items():
        tok=AutoTokenizer.from_pretrained(spec['model'],revision=spec['revision'])
        pp=[io.fit_prompt(module,tok,examples,r['official']) for r in fresh];dest=freshroot/solver;dest.mkdir(exist_ok=True)
        (dest/'prompts.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in pp))
        prompt_stats[solver]={'sha256':sha(dest/'prompts.jsonl'),'questions':len(pp),
                              'demonstrations':dict(Counter(p['demonstrations'] for p in pp))}
    for n in code_hashes():
        p=root/'code'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((CODE/n).read_bytes())
    value={'registered_unix':time.time(),'scope':c['scope'],'code_sha256':code_hashes(),'source_sha256':source_hashes(),
           'master_records_sha256':sha(root/'records.jsonl'),'fresh_records_sha256':sha(freshroot/'records.jsonl'),
           'reservation_sources':reservations,'counts':dict(Counter(r['role']+'/'+r['official']['category'] for r in master)),
           'new_training_questions':1100,'new_training_outcomes':2200,'new_test_outcomes':0,
           'prompt_stats':prompt_stats,'sanity':checks,'training_sizes':c['sizes']}
    write(root/'manifest.json',value);commit();return value

def collect(solver,commit):
    from huggingface_hub import snapshot_download
    import torch
    initialize();c=config();root,_,_=roots();dest=root/'fresh'/solver;manifest=read(root/'manifest.json')
    assert manifest['code_sha256']==code_hashes() and manifest['source_sha256']==source_hashes()
    if (dest/'complete.json').exists():return read(dest/'complete.json')
    features=io.extract(solver,commit);module=io.official();spec=c['solvers'][solver]
    module.args.model=snapshot_download(spec['model'],revision=spec['revision'],allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken','merges.txt'])
    author=module.LLM
    def limited(**kwargs):return author(**kwargs,max_num_seqs=64,max_num_batched_tokens=8192)
    module.LLM=limited;random.seed(str(c['seed'])+'/'+solver);model,tok=module.load_model()
    assert model[1].temperature==0 and model[1].max_tokens==2048 and model[1].stop==['Question:']
    generations={cat:io.run_category(solver,cat,module,model,tok,commit) for cat in c['categories']}
    value={'solver':solver,'features':features,'generation':generations,'gpu':torch.cuda.get_device_name(0),'completed_unix':time.time()}
    write(dest/'complete.json',value);commit();return value

def master_data(solver):
    root,base,domain=roots();rr=rows(root/'records.jsonl');dest=root/solver;dest.mkdir(exist_ok=True)
    locations={'official':base/solver,'domain_test':domain/solver,'fresh':root/'fresh'/solver}
    arrays={k:np.load(path/'features.npy') for k,path in locations.items()}
    pp={k:rows(path/'prompts.jsonl') for k,path in locations.items()}
    features=np.stack([arrays[r['source']][r['source_index']] for r in rr]);prompts=[pp[r['source']][r['source_index']] for r in rr]
    if (dest/'features.npy').exists():assert np.array_equal(np.load(dest/'features.npy'),features)
    else:np.save(dest/'features.npy',features)
    return rr,features,prompts

def labels_for_fit(solver,rr):
    c=config();root,base,_=roots();tables={}
    for source,path,n in [('official',base/solver,1692),('fresh',root/'fresh'/solver,1100)]:
        y=np.full(n,np.nan)
        for cat in c['categories']:
            v=read(path/'labels'/f'{cat}.json');y[v['indices']]=v['labels']
        tables[source]=y
    y=np.array([tables[r['source']][r['source_index']] if r['role'] in ['train','dev'] else np.nan for r in rr])
    roles=np.array([r['role'] for r in rr]);assert np.isfinite(y[np.isin(roles,['train','dev'])]).all()
    assert np.isnan(y[np.isin(roles,['test','shift'])]).all();return y

def fit(solver,commit):
    initialize();c=config();root,base,domain=roots();dest=root/solver;manifest=read(root/'manifest.json')
    assert manifest['code_sha256']==code_hashes() and manifest['source_sha256']==source_hashes()
    if (dest/'prediction_lock.json').exists():return read(dest/'fit.json')
    started=time.monotonic();rr,features,pp=master_data(solver);y=labels_for_fit(solver,rr)
    roles=np.array([r['role'] for r in rr]);cats=np.array([r['official']['category'] for r in rr]);dev=roles=='dev';test=roles=='test';shift=roles=='shift'
    reference=joblib.load(domain/solver/'heads.joblib');x=reference['transform'].transform(features.astype(np.float32))
    body,length=ref.length_features(rr,pp);length_x=reference['baselines']['length']['transform'].transform(length)
    text_x=reference['baselines']['tfidf']['transform'].transform(body);summary={'solver':solver,'sizes':{},'test_labels_read':False,'gate_frozen':True}
    known=~shift;ci=ref.category_indices(cats[known]);hot=reference['domain_transform'].transform(np.eye(3)[ci])
    mx=np.column_stack([x[known],hot]);yk=y[known];ck=cats[known];dk=dev[known]
    for n in c['sizes']:
        use=np.array([r['role']=='train' and r['domain_position']<n//3 for r in rr]);assert use.sum()==n
        bundle=copy.deepcopy(reference);trials={};selected={}
        if n>600:
            for name,xx,grid,reference_n in [('pooled_linear',x,c['C_grids']['final_logistic'],600),
                                            ('length',length_x,c['C_grids']['length'],600),('tfidf',text_x,c['C_grids']['tfidf'],600)]:
                models=[];trace=[]
                for Cref in grid:
                    actual=Cref*reference_n/n;model=ref.linear(actual,xx[use],y[use]);z=model.decision_function(xx[dev])
                    trace.append({'C_reference':Cref,'C_actual':actual,'dev_macro_nll':ref.macro_ll(y[dev],z,cats[dev])});models.append(model)
                j=min(range(len(trace)),key=lambda j:trace[j]['dev_macro_nll']);trials[name]=trace;selected[name]=trace[j]
                if name=='pooled_linear':bundle['pooled']['head']=models[j]
                else:bundle['baselines'][name]['head']=models[j]
            groups=[];trace=[]
            for Cref in c['expert_C_grid']:
                actual=Cref*200/(n//3);heads=[];group_scores={}
                for cat in c['categories']:
                    tr=use&(cats==cat);dv=dev&(cats==cat);model=ref.linear(actual,x[tr],y[tr]);heads.append(model)
                    group_scores[cat]=float(ref.ll(y[dv],model.decision_function(x[dv])).mean())
                trace.append({'C_reference':Cref,'C_actual':actual,'dev_macro_nll':float(np.mean(list(group_scores.values()))),'category_nll':group_scores});groups.append(heads)
            j=min(range(len(trace)),key=lambda j:trace[j]['dev_macro_nll']);bundle['experts']=groups[j];trials['experts']=trace;selected['experts']=trace[j]
            uk=use[known];trace=[];models=[]
            for Cref in c['expert_C_grid']:
                actual=Cref*600/n;model=ref.linear(actual,mx[uk],yk[uk]);score=ref.macro_ll(yk[dk],model.decision_function(mx[dk]),ck[dk])
                trace.append({'C_reference':Cref,'C_actual':actual,'dev_macro_nll':score});models.append(model)
            j=min(range(len(trace)),key=lambda j:trace[j]['dev_macro_nll']);bundle['metadata_head']=models[j];trials['pooled_domain_intercepts']=trace;selected['pooled_domain_intercepts']=trace[j]
        else:
            selected={name:{'C_reference':float(model.C),'C_actual':float(model.C)} for name,model in [('pooled_linear',bundle['pooled']['head']),('experts',bundle['experts'][0]),('pooled_domain_intercepts',bundle['metadata_head']),('length',bundle['baselines']['length']['head']),('tfidf',bundle['baselines']['tfidf']['head'])]}
        rates=np.array([y[use&(cats==cat)].mean() for cat in c['categories']]);rate=float(y[use].mean())
        bundle['domain_constant']=np.log(rates/(1-rates));bundle['global_constant']=float(np.log(rate/(1-rate)))
        path=dest/f'n{n}';path.mkdir(exist_ok=True);joblib.dump(bundle,path/'heads.joblib')
        def prediction(mask,metadata=True):return ref.predict(bundle,features[mask],[r for r,flag in zip(rr,mask) if flag],[p for p,flag in zip(pp,mask) if flag],include_metadata=metadata)
        pred=prediction(test);dp=prediction(dev);tp=prediction(use);sp=prediction(shift,False)
        np.savez(path/'logits.npz',**pred);np.savez(path/'shift_logits.npz',**sp)
        train_nll={k:ref.macro_ll(y[use],z,cats[use]) for k,z in tp.items()};dev_nll={k:ref.macro_ll(y[dev],z,cats[dev]) for k,z in dp.items()}
        capacity={}
        for name,head,tr in [('pooled_linear',bundle['pooled']['head'],use)]+[(cat,head,use&(cats==cat)) for cat,head in zip(c['categories'],bundle['experts'])]:
            q=expit(head.decision_function(x[tr]));v=degrees(x[tr].astype(np.float64),q,head.C)
            v.update({'questions':int(tr.sum()),'successes':int(y[tr].sum()),'failures':int(tr.sum()-y[tr].sum()),'nominal_parameters':int(head.coef_.size+head.intercept_.size)})
            capacity[name]=v
        details={'labels':n,'per_domain':n//3,'train_nll':train_nll,'dev_nll':dev_nll,'trials':trials,'selected':selected,
                 'capacity':capacity,'domain_training_rates':dict(zip(c['categories'],rates.tolist())),
                 'gate_unchanged':bool(np.array_equal(bundle['gate'].coef_,reference['gate'].coef_) and np.array_equal(bundle['gate'].intercept_,reference['gate'].intercept_)),
                 'heads_sha256':sha(path/'heads.joblib'),'logits_sha256':sha(path/'logits.npz'),'shift_logits_sha256':sha(path/'shift_logits.npz')}
        write(path/'fit.json',details);summary['sizes'][str(n)]=details;commit()
        print(json.dumps({'solver':solver,'labels':n,'dev_nll':dev_nll,'capacity':{k:v['local_effective_df'] for k,v in capacity.items()}}),flush=True)
    summary['seconds']=time.monotonic()-started;write(dest/'fit.json',summary)
    lock={'locked_unix':time.time(),'code_sha256':code_hashes(),'source_sha256':manifest['source_sha256'],'fit_sha256':sha(dest/'fit.json'),'features_sha256':sha(dest/'features.npy'),
          'fresh_labels_sha256':{cat:sha(root/'fresh'/solver/'labels'/f'{cat}.json') for cat in c['categories']},'test_labels_read':False}
    write(dest/'prediction_lock.json',lock);commit();return summary

def comparisons():
    c=config();pairs={}
    for method in c['methods']:
        for large,small in [(1200,600),(2100,600),(2100,1200)]:
            pairs[f'{method}__{large}_vs_{small}']=((str(large),method),(str(small),method))
    for n in c['sizes']:pairs[f'moe_vs_pooled__{n}']=((str(n),'domain_soft'),(str(n),'pooled_linear'))
    return pairs

def evaluate(commit):
    initialize();c=config();root,base,domain=roots();manifest=read(root/'manifest.json')
    assert manifest['code_sha256']==code_hashes() and manifest['source_sha256']==source_hashes()
    if (root/'evaluation.json').exists():return read(root/'evaluation.json')
    started=time.time();rr=rows(root/'records.jsonl');test=[r for r in rr if r['role']=='test'];shift=[r for r in rr if r['role']=='shift']
    cats=np.array([r['official']['category'] for r in test]);scats=np.array([r['official']['category'] for r in shift])
    rng=np.random.default_rng(c['bootstrap_seed']);draws=np.concatenate([rng.choice(np.where(cats==cat)[0],size=(c['bootstrap_draws'],int((cats==cat).sum())),replace=True) for cat in c['categories']],axis=1)
    result={'scope':c['scope'],'evaluation_started_unix':started,'solvers':{},'macro':{},'anchor_checks':{},'label_sha256':{},
            'bootstrap':{'draws':c['bootstrap_draws'],'seed':c['bootstrap_seed'],'unit':'Whole questions stratified by domain, common across methods/sizes/solvers; conditional on fitted heads and fixed nested training identities.'}}
    points={key:[] for key in comparisons()};boots={key:[] for key in comparisons()};old_ev=read(domain/'evaluation.json')
    for solver in c['solvers']:
        dest=root/solver;lock=read(dest/'prediction_lock.json');fit=read(dest/'fit.json');assert lock['locked_unix']<started
        labels={}
        for source,path,n,categories in [('domain_test',domain/solver,600,c['categories']),('official',base/solver,1692,list(c['cached_shift_test']))]:
            y=np.full(n,np.nan)
            for cat in categories:
                p=path/'labels'/f'{cat}.json';v=read(p);y[v['indices']]=v['labels'];result['label_sha256'][str(p)]=sha(p)
            labels[source]=y
        y=np.array([labels[r['source']][r['source_index']] for r in test]);sy=np.array([labels[r['source']][r['source_index']] for r in shift])
        assert np.isfinite(y).all() and np.isfinite(sy).all();mm={};bb={};shift_metrics={}
        for n in c['sizes']:
            key=str(n);path=dest/f'n{n}';info=fit['sizes'][key]
            assert sha(path/'logits.npz')==info['logits_sha256'];zz=dict(np.load(path/'logits.npz'))
            mm[key]={method:ref.metric(y,z,cats,c['categories']) for method,z in zz.items()}
            bb[key]={method:ref.bootstrap(y,z,cats,draws,c['categories']) for method,z in zz.items()}
            sp=dict(np.load(path/'shift_logits.npz'));shift_metrics[key]={method:ref.metric(sy,z,scats,list(c['cached_shift_test'])) for method,z in sp.items()}
        cmp={}
        for key,((ln,lm),(rn,rm)) in comparisons().items():
            dn=mm[ln][lm]['nll']-mm[rn][rm]['nll'];dm=mm[ln][lm]['score_mae_pp']-mm[rn][rm]['score_mae_pp']
            bn=bb[ln][lm][0]-bb[rn][rm][0];bm=bb[ln][lm][1]-bb[rn][rm][1]
            cmp[key]={'nll_change':dn,'nll_change_ci95':ref.ci(bn),'score_mae_change_pp':dm,'score_mae_change_ci95_pp':ref.ci(bm)}
            points[key].append((dn,dm));boots[key].append((bn,bm))
        old_z=np.load(domain/solver/'logits.npz');anchor=np.load(dest/'n600/logits.npz')
        for method in c['methods']:
            result['anchor_checks'][solver+'/'+method+'/prediction_vector']=bool(np.max(np.abs(old_z[method]-anchor[method]))<1e-10)
            for field in ['nll','brier','auroc','predicted','observed','score_mae_pp']:
                result['anchor_checks'][solver+'/'+method+'/'+field]=abs(mm['600'][method][field]-old_ev['solvers'][solver]['methods'][method][field])<1e-10
        result['solvers'][solver]={'sizes':mm,'comparisons':cmp,'cached_shift':shift_metrics}
    for key in comparisons():
        v=np.mean(points[key],axis=0)
        result['macro'][key]={'nll_change':float(v[0]),'nll_change_ci95':ref.ci(np.mean([b[0] for b in boots[key]],axis=0)),
                             'score_mae_change_pp':float(v[1]),'score_mae_change_ci95_pp':ref.ci(np.mean([b[1] for b in boots[key]],axis=0))}
    assert all(result['anchor_checks'].values())
    write(root/'evaluation.json',result);commit();return result

def verify(commit):
    initialize();c=config();root,base,domain=roots();manifest=read(root/'manifest.json');ev=read(root/'evaluation.json');rr=rows(root/'records.jsonl');checks={}
    checks['registered_code_unchanged']=manifest['code_sha256']==code_hashes()
    checks['source_artifacts_unchanged']=manifest['source_sha256']==source_hashes()
    checks['master_records_unchanged']=sha(root/'records.jsonl')==manifest['master_records_sha256']
    checks['fresh_records_unchanged']=sha(root/'fresh/records.jsonl')==manifest['fresh_records_sha256']
    checks['all_anchor_predictions_and_metrics_reproduced']=all(ev['anchor_checks'].values())
    checks['all_master_stems_disjoint']=len({io.canon(r['official']['question']) for r in rr})==3392
    checks['all_role_counts']=dict(Counter(r['role'] for r in rr))=={'train':2100,'dev':180,'test':600,'shift':512}
    checks['exact_source_implementations']=sha(CODE/'official_io.py')==sha(base/'code/research.py') and sha(CODE/'parent_impl.py')==sha(domain/'code/research.py')
    reserved=set()
    for path,digest in manifest['reservation_sources'].items():
        assert sha(path)==digest
        for r in rows(path):
            stem=r.get('official',{}).get('question',r.get('stem',r.get('problem','')))
            if stem:reserved.add(io.canon(stem))
    fresh=rows(root/'fresh/records.jsonl')
    checks['no_fresh_train_overlap_with_prior_reservations']=not any(io.canon(r['official']['question']) in reserved for r in fresh)
    for n in c['sizes']:
        use=[r for r in rr if r['role']=='train' and r['domain_position']<n//3]
        checks[f'n{n}/balanced_training_counts']=dict(Counter(r['official']['category'] for r in use))=={cat:n//3 for cat in c['categories']}
    for solver in c['solvers']:
        dest=root/solver;fit=read(dest/'fit.json');lock=read(dest/'prediction_lock.json');reference=joblib.load(domain/solver/'heads.joblib')
        checks[solver+'/fits_frozen']=sha(dest/'fit.json')==lock['fit_sha256']
        checks[solver+'/features_frozen']=sha(dest/'features.npy')==lock['features_sha256']
        checks[solver+'/test_labels_deferred']=not fit['test_labels_read'] and not lock['test_labels_read'] and lock['locked_unix']<ev['evaluation_started_unix']
        master,features,pp=master_data(solver);test=np.array([r['role']=='test' for r in master])
        for n in c['sizes']:
            path=dest/f'n{n}';info=fit['sizes'][str(n)];bundle=joblib.load(path/'heads.joblib')
            checks[f'{solver}/n{n}/heads_frozen']=sha(path/'heads.joblib')==info['heads_sha256']
            checks[f'{solver}/n{n}/predictions_frozen']=sha(path/'logits.npz')==info['logits_sha256'] and sha(path/'shift_logits.npz')==info['shift_logits_sha256']
            checks[f'{solver}/n{n}/gate_exactly_frozen']=np.array_equal(bundle['gate'].coef_,reference['gate'].coef_) and np.array_equal(bundle['gate'].intercept_,reference['gate'].intercept_)
            checks[f'{solver}/n{n}/feature_transform_frozen']=np.array_equal(bundle['transform'].mean_,reference['transform'].mean_) and np.array_equal(bundle['transform'].scale_,reference['transform'].scale_)
            pred=ref.predict(bundle,features[test],[r for r,flag in zip(master,test) if flag],[p for p,flag in zip(pp,test) if flag]);saved=dict(np.load(path/'logits.npz'))
            for method in c['methods']:checks[f'{solver}/n{n}/{method}/checkpoint_reproduced']=bool(np.max(np.abs(pred[method]-saved[method]))<1e-10)
            for key,v in info['selected'].items():
                actual_n=n//3 if key=='experts' else n;reference_n=200 if key=='experts' else 600
                checks[f'{solver}/n{n}/{key}/normalized_penalty']=bool(abs(v['C_actual']-v['C_reference']*reference_n/actual_n)<1e-14)
        for cat in c['categories']:
            path=root/'fresh'/solver;generation=read(path/'categories'/f'{cat}.json');answer=read(path/'answers'/f'{cat}.json');state=read(path/'rng'/f'{cat}.json');label=read(path/'labels'/f'{cat}.json')
            yy,after=io.replay_author_labels(answer,state['before'])
            checks[f'{solver}/{cat}/official_training_labels_replayed']=yy==label['labels'] and sum(yy)==generation['correct'] and after==state['after']
            checks[f'{solver}/{cat}/training_labels_frozen']=sha(path/'labels'/f'{cat}.json')==lock['fresh_labels_sha256'][cat]
            checks[f'{solver}/{cat}/training_questions_retained']=len(yy)==c['fresh_train_counts'][cat] and generation['questions']==len(yy)
    checks['existing_test_labels_unchanged']=all(sha(p)==digest for p,digest in ev['label_sha256'].items())
    checks={k:bool(v) for k,v in checks.items()};result={'checks':checks,'passed':sum(checks.values()),'total':len(checks),'all_passed':all(checks.values())}
    assert result['all_passed'],{k:v for k,v in checks.items() if not v}
    write(root/'verification.json',result);commit();return result
