"""Frozen-head transfer. Raw tasks and arrays remain on the mounted volume."""
import copy
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
import urllib.request

import joblib
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

CODE=Path('/root/instruction_transfer')
def read(p): return json.loads(Path(p).read_text())
def rows(p): return [json.loads(line) for line in Path(p).open()]
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def jsonl(p,rr):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rr))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cfg(): return read(CODE/'protocol.json')
def root(): return Path(cfg()['run'])
def hashes(): return {n:sha(CODE/n) for n in ['remote.py','research.py','protocol.json']}
def check():
    c=cfg();R=root();m=read(R/'manifest.json')
    assert m['code_sha256']==hashes(),'Registered source changed'
    assert sha(c['source_head'])==c['source_head_sha256']
    for p,h in m['artifact_sha256'].items(): assert sha(R/p)==h,p
    return m
def official(bench):
    P=root()/'official'/bench
    if str(P) not in sys.path:sys.path.insert(0,str(P))
    if bench=='ifeval':return importlib.import_module('instruction_following_eval.evaluation_lib')
    name='ifbench_author_evaluation'
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,P/'evaluation_lib.py')
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return sys.modules[name]

def prepare(commit):
    import nltk
    from transformers import AutoTokenizer
    c=cfg();R=root();R.mkdir(exist_ok=True)
    if (R/'manifest.json').exists():return check()
    assert sha(c['source_head'])==c['source_head_sha256']
    for n in ['punkt','punkt_tab','stopwords','averaged_perceptron_tagger_eng']:
        assert nltk.download(n,quiet=True,download_dir='/cache/nltk_data')
    nltk.data.path.insert(0,'/cache/nltk_data')
    artifacts={};allrows=[];pp=[];stats={}
    tok=AutoTokenizer.from_pretrained(c['model']['model'],revision=c['model']['revision'],padding_side='left')
    for bench,s in c['official'].items():
        if bench=='ifeval':
            names=[s['prefix']+n for n in ['evaluation_lib.py','instructions.py','instructions_util.py','instructions_registry.py','README.md','requirements.txt']]+[s['data']]
        else:
            names=['evaluation_lib.py','run_eval.py','README.md','config.py','generate_responses.py','pyproject.toml','LICENSE',
                   'ifbench/__init__.py','ifbench/instructions.py','ifbench/classic_instructions.py',
                   'ifbench/instructions_registry.py','ifbench/instructions_util.py',s['data']]
        for n in names:
            # Data and original source are fetched only into the remote volume.
            url=f"https://raw.githubusercontent.com/{s['repo']}/{s['revision']}/{n}"
            p=R/'official'/bench/n;p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(urllib.request.urlopen(url,timeout=120).read())
            artifacts[str(p.relative_to(R))]=sha(p)
        inp=official(bench).read_prompt_list(str(R/'official'/bench/s['data']))
        assert len(inp)==s['questions'] and len({r.prompt for r in inp})==len(inp)
        for r in inp:
            record={'index':len(allrows),'benchmark':bench,'key':r.key,'prompt':r.prompt,
                    'instruction_id_list':r.instruction_id_list,'kwargs':r.kwargs}
            # The complete original user text is the sole message, as in the author generator.
            text=tok.apply_chat_template([{'role':'user','content':r.prompt}],tokenize=False,
                                         add_generation_prompt=True,enable_thinking=False)
            ids=tok(text,add_special_tokens=False)['input_ids']
            assert len(ids)+c['generation']['max_tokens']<=c['generation']['max_model_len']
            allrows.append(record);pp.append({'index':record['index'],'text':text,'tokens':ids})
        lengths=[len(p['tokens']) for p,r in zip(pp,allrows) if r['benchmark']==bench]
        stats[bench]={'questions':len(inp),'instruction_checks':sum(len(r.instruction_id_list) for r in inp),
                      'prompt_tokens_min_median_max':np.quantile(lengths,[0,.5,1]).tolist()}
    assert len(allrows)==841
    jsonl(R/'records.jsonl',allrows);jsonl(R/'prompts.jsonl',pp)
    for n in ['records.jsonl','prompts.jsonl']:artifacts[n]=sha(R/n)
    for n in hashes():
        p=R/'code'/n;p.parent.mkdir(exist_ok=True);p.write_bytes((CODE/n).read_bytes())
    # Only aggregate setup information is returned locally.
    v={'registered_unix':time.time(),'code_sha256':hashes(),'artifact_sha256':artifacts,
       'source_head_sha256':c['source_head_sha256'],'summary':stats}
    write(R/'manifest.json',v);commit();return v

def predict(commit):
    import torch
    from transformers import AutoModel,AutoTokenizer
    c=cfg();R=root();check()
    if (R/'prediction_lock.json').exists():return read(R/'prediction_lock.json')
    rr=rows(R/'records.jsonl');pp=rows(R/'prompts.jsonl');spec=c['model']
    tok=AutoTokenizer.from_pretrained(spec['model'],revision=spec['revision'],padding_side='left')
    model=AutoModel.from_pretrained(spec['model'],revision=spec['revision'],torch_dtype=torch.bfloat16,
                                    attn_implementation='sdpa').cuda().eval()
    bundle=joblib.load(c['source_head'])
    def extract(items):
        features=np.empty((len(items),spec['hidden_size']),dtype=np.float16)
        order=sorted(range(len(items)),key=lambda i:len(items[i]['tokens']))
        with torch.inference_mode():
            for k in range(0,len(order),c['hardware']['feature_batch_size']):
                ii=order[k:k+c['hardware']['feature_batch_size']]
                width=max(len(items[i]['tokens']) for i in ii)
                ids=torch.full((len(ii),width),tok.pad_token_id,dtype=torch.long,device='cuda');mask=torch.zeros_like(ids)
                for j,i in enumerate(ii):
                    seq=items[i]['tokens'];ids[j,-len(seq):]=torch.tensor(seq,device='cuda');mask[j,-len(seq):]=1
                out=model(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False)
                features[ii]=out.last_hidden_state[:,-1].float().cpu().numpy()
                if k%160==0:print(json.dumps({'feature_rows':min(k+len(ii),len(items)),'total':len(items)}),flush=True)
        return features
    def logits(x): return bundle['pooled']['head'].decision_function(bundle['transform'].transform(x.astype(np.float32)))
    # Independently reproduce eight source vectors/logits before using the frozen head.
    C=Path(c['control_run']);controls=rows(C/'prompts.jsonl')[:8]
    xc=extract(controls).astype(np.float64);ref=np.load(C/'solver.npy',mmap_mode='r')[:8].astype(np.float64)
    cosine=np.sum(xc*ref,axis=1)/np.sqrt((xc*xc).sum(1)*(ref*ref).sum(1))
    delta=np.abs(logits(xc)-logits(ref))
    assert cosine.min()>.999 and delta.max()<.05,(cosine.min(),delta.max())
    start=time.monotonic();x=extract(pp);np.save(R/'features.npy',x)
    pred={'frozen_pooled_linear_2100':logits(x),
          'source_training_constant':np.full(len(x),bundle['global_constant']),
          'constant_0.5':np.zeros(len(x))}
    assert all(np.isfinite(v).all() for v in pred.values())
    np.savez(R/'logits.npz',**pred)
    summary={b:{m:float(expit(z[[r['benchmark']==b for r in rr]]).mean()) for m,z in pred.items()} for b in c['official']}
    v={'locked_unix':time.time(),'head_sha256':sha(c['source_head']),'features_sha256':sha(R/'features.npy'),
       'logits_sha256':sha(R/'logits.npz'),'test_labels_read':False,'answer_tokens_generated':0,
       'control':{'questions':8,'min_cosine':float(cosine.min()),'max_abs_logit_difference':float(delta.max())},
       'feature_seconds':time.monotonic()-start,'gpu':torch.cuda.get_device_name(0),'summary':summary}
    write(R/'prediction_lock.json',v);commit();return v

def generate(commit):
    from vllm import LLM,SamplingParams
    from huggingface_hub import snapshot_download
    c=cfg();R=root();check();lock=read(R/'prediction_lock.json')
    assert sha(R/'logits.npz')==lock['logits_sha256']
    if (R/'generate.json').exists():return read(R/'generate.json')
    weights=snapshot_download(c['model']['model'],revision=c['model']['revision'],
                              allow_patterns=['*.json','*.safetensors','*.txt','*.model','merges.txt'])
    g=c['generation'];h=c['hardware']
    llm=LLM(model=weights,dtype='bfloat16',max_model_len=g['max_model_len'],gpu_memory_utilization=.8,
            max_num_seqs=h['max_num_seqs'],max_num_batched_tokens=h['max_num_batched_tokens'],
            seed=g['seed'],enable_prefix_caching=True,disable_log_stats=True)
    params=SamplingParams(temperature=g['temperature'],top_p=g['top_p'],max_tokens=g['max_tokens'],seed=g['seed'])
    rr=rows(R/'records.jsonl');pp=rows(R/'prompts.jsonl');stats={};start=time.time()
    for bench in c['official']:
        dest=R/bench/'responses.jsonl';dest.parent.mkdir(exist_ok=True)
        ii=[i for i,r in enumerate(rr) if r['benchmark']==bench]
        done=rows(dest) if dest.exists() else []
        assert [v['index'] for v in done]==ii[:len(done)]
        for k in range(len(done),len(ii),64):
            batch=ii[k:k+64]
            out=llm.generate([{'prompt_token_ids':pp[i]['tokens']} for i in batch],params,use_tqdm=False)
            for i,o in zip(batch,out):
                assert list(o.prompt_token_ids)==pp[i]['tokens']
                a=o.outputs[0]
                done.append({'index':i,'key':rr[i]['key'],'prompt':rr[i]['prompt'],'response':a.text,
                             'generated_tokens':len(a.token_ids),'finish_reason':a.finish_reason,'stop_reason':a.stop_reason})
            jsonl(dest,done);commit()
            print(json.dumps({'generation':bench,'completed':len(done),'total':len(ii)}),flush=True)
        stats[bench]={'questions':len(done),'response_sha256':sha(dest),
                      'truncated':sum(v['finish_reason']=='length' for v in done),
                      'generated_tokens':sum(v['generated_tokens'] for v in done)}
    v={'started_unix':start,'completed_unix':time.time(),'prediction_locked_unix':lock['locked_unix'],
       'seconds':time.time()-start,'summary':stats}
    assert start>lock['locked_unix'];write(R/'generate.json',v);commit();return v

def metric(y,z):
    p=expit(z);y=np.asarray(y,dtype=float)
    return {'n':len(y),'successes':int(y.sum()),'actual_score':float(y.mean()),'predicted_score':float(p.mean()),
            'bias_pp':float(100*(p.mean()-y.mean())),'score_error_pp':float(100*abs(p.mean()-y.mean())),
            'nll':float((np.logaddexp(0,z)-y*z).mean()),'brier':float(((p-y)**2).mean()),
            'auroc':float(roc_auc_score(y,p)) if len(set(y))==2 else None}

def evaluate(commit):
    import nltk
    from langdetect import DetectorFactory
    c=cfg();R=root();check();lock=read(R/'prediction_lock.json');gen=read(R/'generate.json')
    assert sha(R/'logits.npz')==lock['logits_sha256']
    if (R/'evaluation.json').exists():return read(R/'evaluation.json')
    nltk.data.path.insert(0,'/cache/nltk_data');DetectorFactory.seed=0
    rr=rows(R/'records.jsonl');pred=dict(np.load(R/'logits.npz'));result={}
    for bench,s in c['official'].items():
        module=official(bench);P=R/'official'/bench/s['data'];D=R/bench
        assert sha(D/'responses.jsonl')==gen['summary'][bench]['response_sha256']
        response=module.read_prompt_to_response_dict(str(D/'responses.jsonl'));inputs=module.read_prompt_list(str(P))
        assert len(response)>=s['questions']
        ii=np.array([i for i,r in enumerate(rr) if r['benchmark']==bench]);benchresult={}
        for mode in ['strict','loose']:
            random.seed(c['seed']);np.random.seed(c['seed'])
            f=getattr(module,'test_instruction_following_'+mode)
            outputs=[f(inp,response) for inp in inputs]
            module.write_outputs(str(D/f'official_{mode}.jsonl'),outputs)
            y=np.array([o.follow_all_instructions for o in outputs],dtype=float)
            ins=np.array([a for o in outputs for a in o.follow_instruction_list],dtype=float)
            zz={name:z[ii] for name,z in pred.items()};metrics={m:metric(y,z) for m,z in zz.items()}
            z=zz['frozen_pooled_linear_2100'];b=zz['source_training_constant']
            delta=(np.logaddexp(0,z)-y*z)-(np.logaddexp(0,b)-y*b)
            rng=np.random.default_rng(c['bootstrap']['seed']);draws=[]
            for _ in range(c['bootstrap']['draws']):
                idx=rng.integers(0,len(y),len(y))
                draws.append([float(delta[idx].mean()),float(100*(expit(z[idx])-y[idx]).mean()),float(y[idx].mean())])
            intervals=np.quantile(draws,[.025,.975],axis=0)
            reliability=[]
            for low,high in zip(np.arange(0,1,.1),np.arange(.1,1.01,.1)):
                use=(expit(z)>=low)&(expit(z)<high if high<.999 else expit(z)<=1)
                if use.any():reliability.append({'low':float(low),'high':float(high),'n':int(use.sum()),
                                                'predicted':float(expit(z[use]).mean()),'actual':float(y[use].mean())})
            groups={}
            for family in sorted({v.split(':')[0] for r in inputs for v in r.instruction_id_list}):
                ids=np.array([j for j,r in enumerate(inputs) if family in {v.split(':')[0] for v in r.instruction_id_list}])
                groups[family]=metric(y[ids],z[ids])
            benchresult[mode]={'methods':metrics,'instruction_accuracy':float(ins.mean()),'instructions':len(ins),
                               'nll_delta_vs_source_constant':float(delta.mean()),'nll_delta_95ci':intervals[:,0].tolist(),
                               'bias_pp_95ci':intervals[:,1].tolist(),'accuracy_95ci':intervals[:,2].tolist(),
                               'reliability':reliability,'families_overlapping':groups,'labels_sha256':sha(D/f'official_{mode}.jsonl')}
        result[bench]=benchresult
    v={'benchmarks':result,'prediction_lock_sha256':sha(R/'prediction_lock.json'),
       'summary':{b:{mode:result[b][mode]['methods'] for mode in ['strict','loose']} for b in result}}
    write(R/'evaluation.json',v);commit();return v

def verify(commit):
    c=cfg();R=root();m=check();e=read(R/'evaluation.json');lock=read(R/'prediction_lock.json');gen=read(R/'generate.json')
    rr=rows(R/'records.jsonl');pp=rows(R/'prompts.jsonl');pred=dict(np.load(R/'logits.npz'))
    checks={'source_head_unchanged':sha(c['source_head'])==lock['head_sha256'],
            'predictions_unchanged':sha(R/'logits.npz')==lock['logits_sha256'],
            'features_unchanged':sha(R/'features.npy')==lock['features_sha256'],
            'registered_before_prediction':m['registered_unix']<lock['locked_unix'],
            'locked_before_generation':lock['locked_unix']<gen['started_unix'],
            'no_outcome_fitting':lock['test_labels_read'] is False,
            'no_answer_tokens_at_prediction':lock['answer_tokens_generated']==0,
            'source_feature_control':lock['control']['min_cosine']>.999 and lock['control']['max_abs_logit_difference']<.05}
    for bench,s in c['official'].items():
        ii=np.array([i for i,r in enumerate(rr) if r['benchmark']==bench]);response=rows(R/bench/'responses.jsonl')
        checks[bench+'/full_population']=len(ii)==len(response)==s['questions']
        checks[bench+'/prompt_identity']=all(v['prompt']==rr[i]['prompt'] for i,v in zip(ii,response))
        checks[bench+'/no_prompt_truncation']=all(len(pp[i]['tokens'])+c['generation']['max_tokens']<=c['generation']['max_model_len'] for i in ii)
        for mode in ['strict','loose']:
            labels=rows(R/bench/f'official_{mode}.jsonl');y=np.array([o['follow_all_instructions'] for o in labels],dtype=float)
            checks[bench+'/'+mode+'/labels_frozen']=sha(R/bench/f'official_{mode}.jsonl')==e['benchmarks'][bench][mode]['labels_sha256']
            checks[bench+'/'+mode+'/all_checks_binary']=all(o['follow_all_instructions']==all(o['follow_instruction_list']) for o in labels)
            for name,z in pred.items():
                a=metric(y,z[ii]);b=e['benchmarks'][bench][mode]['methods'][name]
                checks[bench+'/'+mode+'/'+name]=all(v==b[k] or (isinstance(v,float) and abs(v-b[k])<1e-12) for k,v in a.items())
    assert all(checks.values()),checks
    v={'all_passed':True,'checks':checks,'summary':{'passed':len(checks),'all_passed':True}}
    write(R/'verification.json',v);commit();return v


def repair_registered_runner(commit):
    """Record the single orchestration correction; retain original registered code."""
    R=root();m=read(R/'manifest.json');old=(R/'code/research.py').read_text()
    expected=old.replace('outputs=[f(copy.deepcopy(inp),response) for inp in inputs]',
                         'outputs=[f(inp,response) for inp in inputs]')
    current=(CODE/'research.py').read_text().split('\n\ndef repair_registered_runner(')[0].rstrip()
    assert current==expected.rstrip(),'Only the declared author-call-order correction is allowed'
    assert sha(CODE/'remote.py')==m['code_sha256']['remote.py']
    assert sha(CODE/'protocol.json')==m['code_sha256']['protocol.json']
    assert not (R/'evaluation.json').exists(),'No completed results before runner correction'
    correction={'recorded_unix':time.time(),'old_code_sha256':m['code_sha256'],
                'new_code_sha256':hashes(),
                'reason':'Match the unchanged author run_eval strict-then-loose input mutation order. '
                         'Strict removes null kwargs in place; loose consumes those same input objects. '
                         'The initial wrapper deep-copied them and would pass null fields into loose.',
                'preserved':['official sources','prompts','head','prediction lock','logits','generated responses']}
    m['runner_correction']=correction;m['code_sha256']=hashes();write(R/'manifest.json',m);commit()
    return {'summary':correction}
