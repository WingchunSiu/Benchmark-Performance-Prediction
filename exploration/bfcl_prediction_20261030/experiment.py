"""BFCL pre-action predictions. Raw data and weights stay on Modal."""
import json, hashlib, time, re
from pathlib import Path
from collections import Counter, defaultdict

ROOT=Path('/runs/cs467-bfcl-prediction-20261030-v1')
OLD=Path('/runs/cs467-data-quality-20261028-v1')
MODEL='Qwen/Qwen3-8B'
REV='b968826d9c46dd6066d109eabc6255188de91218'
ARCHIVE='cadd76a8dc62984e7bf15ecaf358f070bae745cc'
CATEGORIES=['base','long_context','miss_func','miss_param']
SEED=20261030
CODE_REV='9d8416a96d1d69975493f1b6d60ff07d12a1726a'

def write(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def readlines(path):return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
def get(path,url):
 import requests
 path=Path(path)
 if not path.exists():
  r=requests.get(url,timeout=120);r.raise_for_status();path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(r.content)
 return path
def schema(v,depth=0):
 if depth>5:return type(v).__name__
 if isinstance(v,dict):return {k:schema(x,depth+1) for k,x in v.items()}
 if isinstance(v,list):return {'length':len(v),'first':schema(v[0],depth+1) if v else None}
 return type(v).__name__

def scout(commit):
 ROOT.mkdir(exist_ok=True);summary={};hashes={}
 for cat in CATEGORIES:
  files={}
  for kind in ['result','score']:
   file=f'BFCL_v4_multi_turn_{cat}_{kind}.json'
   url=f'https://raw.githubusercontent.com/HuanzhiMao/BFCL-Result/{ARCHIVE}/2025-12-16/{kind}/Qwen_Qwen3-8B/multi_turn/{file}'
   p=get(ROOT/'raw'/file,url);files[kind]=readlines(p);hashes[file]=sha(p)
  rr=files['result'];ss=files['score'];header=ss[0];scored=ss[1:]
  resultids=[r['id'] for r in rr];scoreids=[r['id'] for r in scored]
  assert len(set(resultids))==len(resultids)==header['total_count']
  assert len(set(scoreids))==len(scoreids)
  assert set(scoreids)<=set(resultids)
  failed={r['id'] for r in scored if not r['valid']}
  assert len(rr)-len(failed)==header['correct_count']
  r=rr[0];first=next(x for x in r['inference_log'] if isinstance(x,dict) and 'begin_of_turn_query' in x)
  summary[cat]={'header':header,'result_rows':len(rr),'score_rows':len(scored),'valid_histogram':dict(Counter(str(r['valid']) for r in scored)),
   'first_turn_schema':schema(first),'first_query_schema':schema(first['begin_of_turn_query']),
   'first_step_schema':schema(first.get('step_0')),
   'errors':dict(Counter(r.get('error',{}).get('error_type','') for r in scored))}
  print(json.dumps({'downloaded':cat,'rows':len(rr)}),flush=True)
  commit()
 write(ROOT/'source_hashes.json',hashes)
 result={'categories':summary,'hashes':hashes,'cloud_root':str(ROOT)}
 write(ROOT/'scout.json',result);commit();return result

def audit_structure(commit):
 out={}
 for cat in CATEGORIES:
  rr=readlines(ROOT/'raw'/f'BFCL_v4_multi_turn_{cat}_result.json')
  ss=readlines(ROOT/'raw'/f'BFCL_v4_multi_turn_{cat}_score.json')[1:]
  first=next(x for x in rr[0]['inference_log'] if isinstance(x,dict) and 'begin_of_turn_query' in x)
  out[cat]={'query_roles':[x['role'] for x in first['begin_of_turn_query']],
   'query_lengths':[len(x['content']) for x in first['begin_of_turn_query']],
   'system_prefix':first['begin_of_turn_query'][0]['content'][:400],
   'system_suffix':first['begin_of_turn_query'][0]['content'][-250:],
   'step0_roles':[x.get('role') for x in first['step_0']],
   'step0_content_types':[type(x.get('content')).__name__ for x in first['step_0']],
   'first_reasoning_length':len(first['step_0'][0].get('reasoning_content','') or ''),
   'errors':[r['error'] for r in ss if r['error']['error_type']=='multi_turn:inference_error'][:3]}
 return out

def audit_missing(commit):
 out={}
 for cat in CATEGORIES:
  rr=readlines(ROOT/'raw'/f'BFCL_v4_multi_turn_{cat}_result.json')
  ss=readlines(ROOT/'raw'/f'BFCL_v4_multi_turn_{cat}_score.json')[1:]
  ids={r['id'] for r in ss if r['error']['error_type']=='multi_turn:inference_error'}
  missing=[r for r in rr if not any(isinstance(x,dict) and 'begin_of_turn_query' in x for x in r.get('inference_log',[]))]
  out[cat]={'missing_prompt_ids':[r['id'] for r in missing],
   'error_results':[{'id':r['id'],'keys':list(r),'result':str(r['result'])[:700], 'log_schema':schema(r.get('inference_log'))} for r in rr if r['id'] in ids][:3]}
 return out

def audit_alignment(commit):
 rr={c:{r['id']:r for r in readlines(ROOT/'raw'/f'BFCL_v4_multi_turn_{c}_result.json')} for c in CATEGORIES}
 dd={c:{r['id']:r for r in readlines(ROOT/'source/data'/f'{c}.json')} for c in CATEGORIES}
 def query(r):return next((x['begin_of_turn_query'] for x in r.get('inference_log',[]) if isinstance(x,dict) and 'begin_of_turn_query' in x),None)
 same=[];different=[];archival_mismatch=[];domain_diffs=[]
 for i in range(200):
  b=dd['base'][f'multi_turn_base_{i}'];l=dd['long_context'][f'multi_turn_long_context_{i}']
  if b['question'][0]==l['question'][0]:same.append(i)
  else:different.append(i)
  if b['involved_classes']!=l['involved_classes'] or b.get('excluded_function')!=l.get('excluded_function'):domain_diffs.append(i)
 for c in CATEGORIES:
  for rid,r in rr[c].items():
   q=query(r)
   if q and q[-1]['content']!=dd[c][rid]['question'][0][0]['content']:archival_mismatch.append(rid)
 qdiff=[]
 for i in range(200):
  b=query(rr['base'][f'multi_turn_base_{i}']);l=query(rr['long_context'][f'multi_turn_long_context_{i}'])
  if l and b!=l:qdiff.append({'scenario':i,'system_same':b[0]==l[0],'user_same':b[-1]==l[-1]})
 result={'canonical_same_first_user':len(same),'canonical_different_first_user':different,'domain_diffs':domain_diffs,'canonical_vs_archived_mismatch':archival_mismatch,'paired_archived_prompt_differences':qdiff,'reference_schema':schema(readlines(ROOT/'source/answers/base.json')[0])}
 return result

def prepare(commit):
 import numpy as np
 from transformers import AutoTokenizer
 if (ROOT/'manifest.json').exists():return json.loads((ROOT/'manifest.json').read_text())
 tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
 canonical={};answers={};raw={};failures={};hashes={}
 code_root=f'https://raw.githubusercontent.com/ShishirPatil/gorilla/{CODE_REV}/berkeley-function-call-leaderboard/bfcl_eval/'
 for cat in CATEGORIES:
  for kind in ['data','answers']:
   suffix=('possible_answer/' if kind=='answers' else '')+f'BFCL_v4_multi_turn_{cat}.json'
   p=get(ROOT/'source'/kind/f'{cat}.json',code_root+'data/'+suffix)
   table={r['id']:r for r in readlines(p)}
   (canonical if kind=='data' else answers)[cat]=table;hashes[kind+'/'+cat]=sha(p)
  raw[cat]={r['id']:r for r in readlines(ROOT/'raw'/f'BFCL_v4_multi_turn_{cat}_result.json')}
  failures[cat]={r['id']:r for r in readlines(ROOT/'raw'/f'BFCL_v4_multi_turn_{cat}_score.json')[1:]}
 for f in ['model_handler/local_inference/qwen.py','constants/model_config.py']:
  p=get(ROOT/'source'/f,code_root+f);hashes[f]=sha(p)
 def query(r):
  return next((x['begin_of_turn_query'] for x in r.get('inference_log',[]) if isinstance(x,dict) and 'begin_of_turn_query' in x),None)
 def firstnum(v):
  if isinstance(v,(float,int)):return v
  if isinstance(v,list):
   for x in v:
    n=firstnum(x)
    if n is not None:return n
  return None
 def countleaves(v):
  if isinstance(v,str):return 1
  if isinstance(v,list):return sum(countleaves(x) for x in v)
  return 0
 # Verify that paired base/long-context records expose the same initial request.
 paired_visible=[]
 for i in range(200):
  b=f'multi_turn_base_{i}';l=f'multi_turn_long_context_{i}'
  assert canonical['base'][b]['involved_classes']==canonical['long_context'][l]['involved_classes']
  assert canonical['base'][b].get('excluded_function')==canonical['long_context'][l].get('excluded_function')
  if query(raw['long_context'][l]) is not None:
   assert query(raw['base'][b])[0]==query(raw['long_context'][l])[0]
   paired_visible.append(query(raw['base'][b])==query(raw['long_context'][l]))
 records=[];token_deltas=[];recovered=0
 for cat in CATEGORIES:
  for i in range(200):
   rid=f'multi_turn_{cat}_{i}';r=raw[cat][rid];source=canonical[cat][rid];failure=failures[cat].get(rid)
   messages=query(r);method='archived_first_query'
   if messages is None:
    assert cat=='long_context' and 'maximum context length' in str(r['result'])
    assert canonical['base'][f'multi_turn_base_{i}']['question'][0]==source['question'][0]
    messages=query(raw['base'][f'multi_turn_base_{i}']);method='paired_base_identical_initial_request';recovered+=1
   assert [m['role'] for m in messages]==['system','user']
   assert len(source['question'][0])==1 and messages[-1]['content']==source['question'][0][0]['content']
   prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=True)
   expected=''.join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)+'<|im_start|>assistant\n'
   assert prompt==expected
   nt=len(tok.encode(prompt,add_special_tokens=False));archived_nt=firstnum(r.get('input_token_count'))
   if archived_nt is not None:token_deltas.append(nt-archived_nt)
   turns=[v for v in r.get('inference_log',[]) if isinstance(v,dict) and 'begin_of_turn_query' in v]
   nsteps=sum(sum(k.startswith('step_') for k in turn) for turn in turns)
   ntools=sum(sum(x.get('role')=='tool' for x in v if isinstance(x,dict)) for turn in turns for k,v in turn.items() if k.startswith('step_') and isinstance(v,list))
   reference=answers[cat][rid].get('ground_truth',answers[cat][rid].get('answer',[]))
   error=failure.get('error',{}) if failure else {}
   records.append(dict(index=len(records),id=rid,scenario=i,category=cat,primary=cat in CATEGORIES[:2],messages=messages,prompt=prompt,
    prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),prompt_tokens=nt,archived_prompt_tokens=archived_nt,user_text=messages[-1]['content'],
    label=int(failure is None),error_type=error.get('error_type','success'),context_limit_failure='maximum context length' in str(r['result']),
    initial_input_provenance=method,domains=source['involved_classes'],planned_user_turns=len(source['question']),
    reference_call_count=countleaves(reference),observed_steps=nsteps,observed_tool_returns=ntools,
    observed_user_turns=len(turns),first_reasoning_chars=len(turns[0].get('step_0',[{}])[0].get('reasoning_content','') or '') if turns else None))
 # Union base scenarios for any identical visible initial prompt across scenarios.
 parent=list(range(200))
 def find(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 def union(a,b):
  a,b=find(a),find(b)
  if a!=b:parent[max(a,b)]=min(a,b)
 seen={}
 for r in records:
  if r['prompt_hash'] in seen:union(r['scenario'],seen[r['prompt_hash']])
  else:seen[r['prompt_hash']]=r['scenario']
 groups=sorted({find(i) for i in range(200)});np.random.default_rng(SEED).shuffle(groups)
 n=len(groups);a=int(.6*n);b=a+int(.2*n)
 assignment={g:('train' if k<a else 'dev' if k<b else 'test') for k,g in enumerate(groups)}
 for r in records:r.update(group=find(r['scenario']),split=assignment[find(r['scenario'])])
 assert all(len({r['split'] for r in records if r['prompt_hash']==h})==1 for h in seen)
 (ROOT/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
 prompt_groups=defaultdict(list)
 for r in records:
  if r['primary']:prompt_groups[r['prompt_hash']].append(r)
 conflicting=[v for v in prompt_groups.values() if len({r['label'] for r in v})>1]
 result=dict(records=len(records),primary_records=sum(r['primary'] for r in records),scenario_groups=n,split_counts=dict(Counter(r['split']+'|'+r['category'] for r in records)),
  recovered_initial_prompts=recovered,verified_identical_base_long_prompts=sum(paired_visible),verified_identical_base_long_system_prompts=len(paired_visible),
  token_count_deltas=dict(Counter(str(v) for v in token_deltas)),prompt_token_quantiles=np.quantile([r['prompt_tokens'] for r in records],[0,.5,.9,1]).tolist(),
  identical_input_groups=len(prompt_groups),conflicting_outcome_input_groups=len(conflicting),
  references_schema=schema(answers['base']['multi_turn_base_0']),
  thinking_mode=True,model=MODEL,revision=REV,source_model_weight_revision='Not specified in public archive; feature model uses pinned released Qwen3-8B',
  seed=SEED,code_revision=CODE_REV,source_hashes=hashes,records_sha256=sha(ROOT/'records.jsonl'),cloud_root=str(ROOT),
  archive_label_policy='Archived total-conversation success, including context-limit failures; also report a context-completed sensitivity analysis',
  split_policy='Scenario-grouped 60/20/20; merge identical initial prompts before splitting; same assignment for all category variants')
 write(ROOT/'manifest.json',result);commit();return result

def extract(commit):
 import numpy as np,torch
 from transformers import AutoModel,AutoTokenizer
 if (ROOT/'extract.json').exists():return json.loads((ROOT/'extract.json').read_text())
 rr=readlines(ROOT/'records.jsonl');tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
 unique={}
 for r in rr:unique.setdefault(r['prompt_hash'],r['index'])
 indices=list(unique.values());tokens={i:tok.encode(rr[i]['prompt'],add_special_tokens=False) for i in indices}
 model=AutoModel.from_pretrained(MODEL,revision=REV,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
 assert len(model.layers)==36
 features=np.empty((len(rr),2,model.config.hidden_size),dtype=np.float16);captured={}
 def hook(k):
  def fn(mod,args,out):captured[k]=(out[0] if isinstance(out,tuple) else out)[:,-1].float().cpu().numpy()
  return fn
 hooks=[model.layers[23].register_forward_hook(hook(0)),model.norm.register_forward_hook(hook(1))]
 order=sorted(indices,key=lambda i:len(tokens[i]));batches=[];batch=[]
 for i in order:
  if batch and ((len(batch)+1)*len(tokens[i])>20000 or len(batch)>=8):batches.append(batch);batch=[]
  batch.append(i)
 if batch:batches.append(batch)
 start=time.monotonic();done=0
 with torch.inference_mode():
  for batch in batches:
   width=max(len(tokens[i]) for i in batch)
   ids=torch.full((len(batch),width),tok.pad_token_id,device='cuda',dtype=torch.long);mask=torch.zeros_like(ids)
   for j,i in enumerate(batch):
    ids[j,-len(tokens[i]):]=torch.tensor(tokens[i],device='cuda');mask[j,-len(tokens[i]):]=1
   model(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False)
   for k in [0,1]:features[batch,k]=captured[k]
   done+=len(batch)
   if done%20<len(batch):print(json.dumps({'unique_prompts_done':done,'total':len(indices),'seconds':round(time.monotonic()-start)}),flush=True)
 for r in rr:features[r['index']]=features[unique[r['prompt_hash']]]
 for h in hooks:h.remove()
 assert np.isfinite(features).all()
 np.save(ROOT/'features.npy',features)
 result=dict(shape=list(features.shape),unique_prompts=len(indices),prefill_tokens=sum(len(t) for t in tokens.values()),seconds=time.monotonic()-start,
  sha256=sha(ROOT/'features.npy'),thinking=True,position='last initial-prompt token, before first generated token',layers=['raw24','normalized_final36'])
 write(ROOT/'extract.json',result);commit();return result

def losses(y,p):
 import numpy as np
 p=np.clip(p,.005,.995)
 return -(y*np.log(p)+(1-y)*np.log1p(-p))

def fit(commit):
 import numpy as np,joblib
 from sklearn.preprocessing import StandardScaler
 from sklearn.feature_extraction.text import TfidfVectorizer
 from sklearn.linear_model import LogisticRegression
 from threadpoolctl import threadpool_limits
 threadpool_limits(6)
 if (ROOT/'prediction_lock.json').exists():return json.loads((ROOT/'prediction_lock.json').read_text())
 rr=readlines(ROOT/'records.jsonl');h=np.load(ROOT/'features.npy');y=np.array([r['label'] for r in rr]);cats=np.array([r['category'] for r in rr])
 train=np.array([r['split']=='train' and r['primary'] for r in rr]);dev=np.array([r['split']=='dev' and r['primary'] for r in rr])
 assert not set(r['group'] for r in rr if r['split']=='train')&set(r['group'] for r in rr if r['split']!='train')
 predictions={};info={};start=time.monotonic();oldhash={}
 for name,oldname in [('math_mixed24','mixed'),('math_full24','all_data'),('math_final36','all_data_final')]:
  p=OLD/'fits'/oldname/'model.joblib';m=joblib.load(p);layer=1 if m['feature']=='final' else 0
  predictions[name]=m['head'].predict_proba(m['transform'].transform(h[:,layer].astype(np.float32)))[:,1];oldhash[name]=sha(p)
 oldfit=json.loads((OLD/'fit.json').read_text());predictions['math_constant']=np.full(len(rr),oldfit['constant_all_data']['train_success'])
 predictions['bfcl_constant']=np.full(len(rr),y[train].mean())
 def score(p):return float(np.mean([losses(y[dev&(cats==c)],p[dev&(cats==c)]).mean() for c in CATEGORIES[:2]]))
 def train_head(name,x,transform,grid):
  best=None;trials=[]
  for c in grid:
   lm=LogisticRegression(C=c,max_iter=3000,tol=1e-5,random_state=SEED).fit(x[train],y[train])
   p=lm.predict_proba(x)[:,1];value=score(p);trials.append({'C':c,'dev_nll':value})
   if best is None or value<best[0]:best=(value,c,lm,p)
  value,c,lm,p=best;predictions[name]=p
  dest=ROOT/'fits'/name;dest.mkdir(parents=True,exist_ok=True);joblib.dump({'transform':transform,'head':lm},dest/'model.joblib')
  info[name]={'C':c,'dev_nll':value,'trials':trials,'n_iter':lm.n_iter_.tolist(),'weights_sha256':sha(dest/'model.joblib')}
 for name,layer in [('bfcl_layer24',0),('bfcl_final36',1)]:
  x=h[:,layer].astype(np.float32);scaler=StandardScaler().fit(x[train]);train_head(name,scaler.transform(x),scaler,[1e-5,1e-4,.001,.01,.1])
 # TF-IDF sees precisely the initial request and supplied tool definitions.
 text=['\n'.join(m['content'] for m in r['messages']) for r in rr]
 vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=20000,sublinear_tf=True)
 vec.fit([text[i] for i in np.flatnonzero(train)])
 train_head('bfcl_tfidf',vec.transform(text),vec,[.01,.1,1.,10.,100.])
 lengths=np.array([[np.log1p(r['prompt_tokens']),np.log1p(len(r['user_text'])),np.log1p(sum(c.isdigit() for c in r['user_text'])),np.log1p(r['user_text'].count('\n'))] for r in rr])
 scaler=StandardScaler().fit(lengths[train]);train_head('bfcl_length',scaler.transform(lengths),scaler,[.001,.01,.1,1.,10.])
 for name in predictions:predictions[name]=np.clip(predictions[name],.005,.995)
 np.savez(ROOT/'predictions.npz',**predictions)
 result={'train_records':int(train.sum()),'dev_records':int(dev.sum()),'train_success_rate':float(y[train].mean()),'dev_constant_nll':score(predictions['bfcl_constant']),
  'fits':info,'selected_representation':min(['bfcl_layer24','bfcl_final36'],key=lambda n:info[n]['dev_nll']),
  'selected_learned_method':min(info,key=lambda n:info[n]['dev_nll']),
  'seconds':time.monotonic()-start,'old_weights_hashes':oldhash,'records_sha256':sha(ROOT/'records.jsonl'),'features_sha256':sha(ROOT/'features.npy'),
  'predictions_sha256':sha(ROOT/'predictions.npz'),'selection':'Mean base and long-context development NLL; no test selection','seed':SEED}
 write(ROOT/'prediction_lock.json',result);commit();return result

def metric(y,p):
 import numpy as np
 from sklearn.metrics import roc_auc_score
 p=np.clip(p,.005,.995)
 return dict(n=len(y),successes=int(y.sum()),actual=float(y.mean()),predicted=float(p.mean()),signed_error_pp=float(100*(p.mean()-y.mean())),
  nll=float(losses(y,p).mean()),brier=float(np.mean((y-p)**2)),auroc=float(roc_auc_score(y,p)) if len(set(y))>1 else None)

def evaluate(commit):
 import numpy as np
 rr=readlines(ROOT/'records.jsonl');lock=json.loads((ROOT/'prediction_lock.json').read_text())
 assert sha(ROOT/'predictions.npz')==lock['predictions_sha256']
 assert sha(ROOT/'records.jsonl')==lock['records_sha256']
 pp=dict(np.load(ROOT/'predictions.npz'));y=np.array([r['label'] for r in rr]);cat=np.array([r['category'] for r in rr])
 test=np.array([r['split']=='test' for r in rr]);primary=np.array([r['primary'] for r in rr]);context=np.array([r['context_limit_failure'] for r in rr])
 masks={'test_primary':test&primary,'test_primary_without_context_errors':test&primary&~context}
 for c in CATEGORIES:masks['test_'+c]=test&(cat==c)
 results={name:{label:metric(y[m],p[m]) for label,m in masks.items() if m.any()} for name,p in pp.items()}
 bins={}
 for name in ['bfcl_constant','bfcl_tfidf','bfcl_layer24','bfcl_final36','math_final36']:
  ids=np.flatnonzero(masks['test_primary']);ids=ids[np.argsort(pp[name][ids],kind='stable')]
  bins[name]=[dict(bin=k+1,**metric(y[ii],pp[name][ii]),min_p=float(pp[name][ii].min()),max_p=float(pp[name][ii].max())) for k,ii in enumerate(np.array_split(ids,5))]
 # Identical initial inputs and paired outcome variability.
 pairs=[]
 for i in range(200):
  a=rr[i];b=rr[200+i]
  assert a['scenario']==b['scenario']==i
  if a['prompt_hash']==b['prompt_hash']:
   assert all(np.isclose(p[i],p[200+i],atol=1e-6,rtol=0) for p in pp.values())
   pairs.append((i,200+i))
 def pair_summary(pairs):
  return dict(pairs=len(pairs),both_success=int(sum(y[a]==y[b]==1 for a,b in pairs)),both_failure=int(sum(y[a]==y[b]==0 for a,b in pairs)),
   base_only_success=int(sum(y[a]==1 and y[b]==0 for a,b in pairs)),long_only_success=int(sum(y[a]==0 and y[b]==1 for a,b in pairs)),
   base_success=float(np.mean([y[a] for a,b in pairs])),long_success=float(np.mean([y[b] for a,b in pairs])))
 paired={'all':pair_summary(pairs),'heldout':pair_summary([(a,b) for a,b in pairs if test[a]]),
  'without_context_errors':pair_summary([(a,b) for a,b in pairs if not context[b]]),
  'maximum_prediction_difference':{name:float(max(abs(p[a]-p[b]) for a,b in pairs)) for name,p in pp.items()}}
 # Paired bootstrap retains all variants of each underlying scenario.
 ids=np.flatnonzero(test&primary);groups=sorted({rr[i]['group'] for i in ids});bygroup=[np.array([i for i in ids if rr[i]['group']==g]) for g in groups]
 rng=np.random.default_rng(SEED+7);resamples=[np.concatenate([bygroup[k] for k in rng.integers(0,len(groups),len(groups))]) for _ in range(2000)]
 comparisons={}
 for a,b in [(lock['selected_representation'],'bfcl_constant'),(lock['selected_representation'],'bfcl_tfidf'),('bfcl_layer24','bfcl_constant'),('bfcl_final36','bfcl_constant'),('bfcl_tfidf','bfcl_constant'),('bfcl_length','bfcl_constant'),('math_final36','bfcl_constant')]:
  delta=losses(y,pp[a])-losses(y,pp[b]);draws=np.array([delta[ii].mean() for ii in resamples])
  comparisons[a+'_minus_'+b]=dict(nll_difference=float(delta[ids].mean()),ci95=np.quantile(draws,[.025,.975]).tolist())
 intervals={}
 for name in ['bfcl_constant','bfcl_tfidf','bfcl_layer24','bfcl_final36','math_final36']:
  nll_draws=np.array([losses(y[ii],pp[name][ii]).mean() for ii in resamples]);err=np.array([100*(pp[name][ii].mean()-y[ii].mean()) for ii in resamples])
  intervals[name]={'nll_ci95':np.quantile(nll_draws,[.025,.975]).tolist(),'signed_error_pp_ci95':np.quantile(err,[.025,.975]).tolist()}
 profiles={}
 chosen=pp[lock['selected_representation']]
 domainsets=sorted({'+'.join(r['domains']) for r in rr if r['primary']})
 for domain in domainsets:
  m=np.array([r['primary'] and '+'.join(r['domains'])==domain for r in rr])
  profiles[domain]={'archive':metric(y[m],chosen[m]),'heldout':metric(y[m&test],chosen[m&test]) if (m&test).any() else None}
 behavior={}
 for c in CATEGORIES:
  mm=cat==c;selected=[r for r in rr if r['category']==c]
  behavior[c]={'records':int(mm.sum()),'successes':int(y[mm].sum()),'context_limit_failures':int((mm&context).sum()),
   'errors':dict(Counter(r['error_type'] for r in selected)),
   'planned_user_turn_quantiles':np.quantile([r['planned_user_turns'] for r in selected],[0,.5,.9,1]).tolist(),
   'reference_call_quantiles':np.quantile([r['reference_call_count'] for r in selected],[0,.5,.9,1]).tolist(),
   'observed_step_quantiles_completed':np.quantile([r['observed_steps'] for r in selected if not r['context_limit_failure']],[0,.5,.9,1]).tolist()}
 ref=np.array([r['reference_call_count'] for r in rr]);steps=np.array([r['observed_steps'] for r in rr]);turns=np.array([r['planned_user_turns'] for r in rr])
 def strata(values,bounds,base):
  out={}
  for lo,hi in bounds:
   mm=base&(values>=lo)&(values<hi)
   if mm.any():out[f'{lo}-{hi-1}']=metric(y[mm],chosen[mm])
  return out
 stratified={'reference_calls_test':strata(ref,[(0,6),(6,11),(11,10000)],test&primary),
  'planned_turns_test':strata(turns,[(0,4),(4,6),(6,10000)],test&primary),
  'observed_steps_test_descriptive':strata(steps,[(0,6),(6,11),(11,10000)],test&primary&~context)}
 # Transfer view on all records is descriptive; newly trained heads use held-out rows only in headline results.
 frozen_full={name:{c:metric(y[cat==c],p[cat==c]) for c in CATEGORIES} for name,p in pp.items() if name.startswith('math_')}
 out=dict(metrics=results,probability_bins=bins,comparisons=comparisons,intervals=intervals,paired_identical_inputs=paired,behavior=behavior,
  domain_profiles=profiles,stratified=stratified,frozen_transfer_all_records=frozen_full,
  selected_representation=lock['selected_representation'],selected_learned_method=lock['selected_learned_method'],
  fitting=lock,manifest=json.loads((ROOT/'manifest.json').read_text()),extraction=json.loads((ROOT/'extract.json').read_text()))
 write(ROOT/'evaluate.json',out);commit();return out

def audit_development(commit):
 import numpy as np
 rr=readlines(ROOT/'records.jsonl');pp=dict(np.load(ROOT/'predictions.npz'));lock=json.loads((ROOT/'prediction_lock.json').read_text());p=pp[lock['selected_representation']]
 rng=np.random.default_rng(SEED+33)
 ids=[r['index'] for r in rr if r['primary'] and r['split']=='dev'];chosen=[]
 for label in [0,1]:
  pool=[i for i in ids if rr[i]['label']==label]
  chosen.extend(rng.choice(pool,min(5,len(pool)),replace=False).tolist())
 scores={cat:{r['id']:r for r in readlines(ROOT/'raw'/f'BFCL_v4_multi_turn_{cat}_score.json')[1:]} for cat in CATEGORIES[:2]}
 audit=[]
 for i in chosen:
  r=rr[i];s=scores[r['category']].get(r['id']);error=s.get('error',{}) if s else {}
  audit.append(dict(id=r['id'],user_request=r['user_text'],label=r['label'],predicted=float(p[i]),domains=r['domains'],
   planned_turns=r['planned_user_turns'],reference_calls=r['reference_call_count'],steps=r['observed_steps'],error_type=r['error_type'],
   error_message=error.get('error_message'),details=str(error.get('details',{}))[:1800]))
 write(ROOT/'development_audit.json',audit);commit();return audit

def behavior_details(commit):
 import numpy as np
 rr=readlines(ROOT/'records.jsonl');out={}
 for c in CATEGORIES:
  ss=readlines(ROOT/'raw'/f'BFCL_v4_multi_turn_{c}_score.json')[1:]
  counts=Counter();types=defaultdict(Counter)
  for r in ss:
   error=r['error'];message=str(error.get('error_message',''))
   match=re.search(r'\bturn\s+(\d+)\b',message,re.I)
   timing=('first_user_turn' if int(match.group(1))==0 else 'later_user_turn') if match else 'not_in_error_message'
   counts[timing]+=1;types[error['error_type']][timing]+=1
  selected=[r for r in rr if r['category']==c]
  out[c]={'failure_timing':dict(counts),'by_error_type':{k:dict(v) for k,v in types.items()},
   'user_turn_histogram':dict(Counter(str(r['planned_user_turns']) for r in selected)),
   'initial_token_median':float(np.median([r['prompt_tokens'] for r in selected])),
   'first_user_chars_median':float(np.median([len(r['user_text']) for r in selected]))}
 audit=json.loads((ROOT/'development_audit.json').read_text())
 result={'categories':out,'development_audit':{'rows':len(audit),'unique_scenarios':len({r['id'].split('_')[-1] for r in audit}),
  'failures':sum(r['label']==0 for r in audit),'successes':sum(r['label']==1 for r in audit)},
  'manual_observations':[
   'A travel task booked successfully after correcting an airport choice, then failed a later invoice request: returning booking history did not satisfy the required invoice response.',
   'A file task initially identified the Python file, then failed the follow-up search for matching file contents.',
   'A long-context trading task failed at the fixed context limit; its initial request alone was short.',
   'Successful audited tasks included vehicle prerequisite checks and start action, identity verification followed by later requests, and watchlist updates.']}
 write(ROOT/'behavior_details.json',result);commit();return result

def verify(commit):
 import numpy as np,joblib
 rr=readlines(ROOT/'records.jsonl');lock=json.loads((ROOT/'prediction_lock.json').read_text());h=np.load(ROOT/'features.npy');p=dict(np.load(ROOT/'predictions.npz'))
 assert sha(ROOT/'records.jsonl')==lock['records_sha256'] and sha(ROOT/'features.npy')==lock['features_sha256']
 assert sha(ROOT/'predictions.npz')==lock['predictions_sha256']
 assert len(rr)==800 and h.shape==(800,2,4096)
 group_splits=defaultdict(set);prompt_splits=defaultdict(set)
 for r in rr:group_splits[r['group']].add(r['split']);prompt_splits[r['prompt_hash']].add(r['split'])
 assert all(len(v)==1 for v in group_splits.values()) and all(len(v)==1 for v in prompt_splits.values())
 assert all(np.isfinite(v).all() and len(v)==800 and (v>=.005).all() and (v<=.995).all() for v in p.values())
 for n,layer in [('bfcl_layer24',0),('bfcl_final36',1)]:
  m=joblib.load(ROOT/'fits'/n/'model.joblib')
  assert np.allclose(np.clip(m['head'].predict_proba(m['transform'].transform(h[:,layer].astype(np.float32)))[:,1],.005,.995),p[n])
 for n,old in [('math_mixed24','mixed'),('math_full24','all_data'),('math_final36','all_data_final')]:assert sha(OLD/'fits'/old/'model.joblib')==lock['old_weights_hashes'][n]
 copies={}
 for file in ['experiment.py','remote_run.py','PROTOCOL.md']:
  path=Path('/root/experiment')/file;(ROOT/'reports').mkdir(exist_ok=True);(ROOT/'reports'/file).write_bytes(path.read_bytes());copies[file]=sha(path)
 out={'passed':True,'records':800,'primary_test_records':sum(r['primary'] and r['split']=='test' for r in rr),'methods':list(p),
  'disjoint_scenario_and_prompt_splits':True,'reloaded_heads_match':True,'frozen_weights_unchanged':True,'prediction_checksum':lock['predictions_sha256'],'code_hashes':copies}
 write(ROOT/'verification.json',out);commit();return out
