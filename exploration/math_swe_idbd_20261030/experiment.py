"""Same-solver mathematics/SWE probability prediction and linear IDBD comparison."""
import json,hashlib,re,time
from pathlib import Path
from collections import Counter,defaultdict
import legacy

ROOT=Path('/runs/cs467-math-swe-idbd-20261030-v1')
OLD=Path('/runs/cs467-data-quality-20261028-v1')
GENERAL=Path('/runs/cs467-generalization-eval-20261028-v1')
SWE=Path('/runs/cs467-swe-prediction-20261030-v1')
MODEL='Qwen/Qwen3.5-9B';REV='c202236235762e1c871ad0ccb60c8ee5ba337b9a'
DEEP_REV='5cf055d1fe3d7a2eb19719ac020211469736ae44'
SEED=4671030
SHARDS=8
_LLM=None
SAMPLING={'temperature':1.,'top_p':.95,'top_k':20,'min_p':0.,'presence_penalty':1.5,'repetition_penalty':1.,'max_tokens':8192}
write=legacy.write;sha=legacy.sha
def canon(s):return re.sub(r'\s+','',s).casefold()
def rows():return [json.loads(x) for x in (ROOT/'records.jsonl').read_text().splitlines()]

def prepare(commit):
 import numpy as np,pandas as pd
 from huggingface_hub import hf_hub_download
 from transformers import AutoTokenizer
 from math_verify import parse,verify
 ROOT.mkdir(exist_ok=True)
 if (ROOT/'manifest.json').exists():return json.loads((ROOT/'manifest.json').read_text())
 old=[json.loads(s) for s in (OLD/'records.jsonl').read_text().splitlines()]
 quarantine=set(json.loads((OLD/'quality_decisions.json').read_text())['exclude_training_indices'])
 selected=[];seen=set();tok=AutoTokenizer.from_pretrained(MODEL,revision=REV);reject=Counter()
 def add(r,role,group):
  key=canon(r['problem'])
  if key in seen:return False
  r=dict(r);r['old_index']=r.get('index');r['index']=len(selected);r['role']=role;r['group']=group
  r['question_hash']=hashlib.sha256(key.encode()).hexdigest()
  r['n_samples']=2 if role=='train' else 4
  r['prompt']=tok.apply_chat_template([{'role':'user','content':r['problem']+'\n\nSolve the problem. Put your final answer in \\boxed{...}.'}],tokenize=False,add_generation_prompt=True,enable_thinking=True)
  r['prompt_tokens']=len(tok.encode(r['prompt'],add_special_tokens=False))
  if r['prompt_tokens']>2048:reject['long_prompt']+=1;return False
  selected.append(r);seen.add(key);return True
 for r in old:
  if r['index'] in quarantine:continue
  assert add(r,r['role'],r['group'])
 general=[json.loads(s) for s in (GENERAL/'records.jsonl').read_text().splitlines()]
 # Preserve an external competition-math panel as an evaluation-only source.
 for r in general:
  if r['panel']=='aime':assert add(r,'test_external','aime')
 # Reserve every historical evaluation/pilot question before selecting new training questions.
 excluded=set(seen)|{canon(r['problem']) for r in general}
 pilot=Path('/runs/cs467-balanced-math-20261027-v2/records.jsonl')
 if pilot.exists():excluded.update(canon(json.loads(s)['problem']) for s in pilot.read_text().splitlines())
 candidates=[];rng=np.random.default_rng(SEED)
 for shard in range(10):
  filename=f'data/train-{shard:05d}-of-00010.parquet'
  path=hf_hub_download('zwhe99/DeepMath-103K',filename,repo_type='dataset',revision=DEEP_REV,cache_dir=str(GENERAL/'source_cache'))
  df=pd.read_parquet(path,columns=['question','final_answer','difficulty','topic'])
  # Use a random candidate reservoir from every source shard, without consulting solver outcomes.
  for i in rng.permutation(len(df))[:600]:
   rr=df.iloc[int(i)];key=canon(rr['question'])
   if key in excluded:continue
   excluded.add(key);answer=str(rr['final_answer'])
   if answer.strip().casefold() in ['yes','no','true','false']:reject['binary_reference']+=1;continue
   if '[asy]' in rr['question'] or '\\begin{asy}' in rr['question']:reject['diagram']+=1;continue
   gold='\\boxed{'+answer+'}';gp=parse(gold)
   if not gp or not verify(gp,gp):reject['reference_parse']+=1;continue
   candidates.append(dict(source='deepmath',source_shard=shard,source_row=int(i),problem=rr['question'],gold=gold,level=float(rr['difficulty']),topic=str(rr['topic'])))
  print(json.dumps({'deepmath_shards_loaded':shard+1,'eligible_candidates':len(candidates)}),flush=True)
 rng.shuffle(candidates)
 # New source is represented in training and also has disjoint development/test questions.
 needed=[('train',1604),('dev_id',200),('test_id',200)]
 cursor=0
 for role,n in needed:
  count=0
  while count<n:
   assert cursor<len(candidates)
   r=candidates[cursor];cursor+=1
   if add(r,role,'deepmath'):count+=1
 assert sum(r['role']=='train' for r in selected)==4000
 assert len({r['question_hash'] for r in selected})==len(selected)
 (ROOT/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
 manifest={'model':MODEL,'revision':REV,'thinking':True,'sampling':SAMPLING,'questions':len(selected),
  'answers':sum(r['n_samples'] for r in selected),'roles':dict(Counter(r['role'] for r in selected)),
  'role_sources':dict(Counter(r['role']+'|'+r['source'] for r in selected)),
  'old_training_questions_retained':2396,'new_deepmath_training_questions':1604,
  'rejections':dict(reject),'deepmath_revision':DEEP_REV,'seed':SEED,'records_sha256':sha(ROOT/'records.jsonl'),
  'swe_clean_records':795,'swe_distinct_tasks':50,'cloud_root':str(ROOT)}
 write(ROOT/'manifest.json',manifest);commit();return manifest

def generate(shard,commit,pilot=False):
 global _LLM
 import os
 for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[name]='1'
 from vllm import LLM,SamplingParams
 import vllm
 rr=rows()
 assert json.loads((ROOT/'manifest.json').read_text())['sampling']==SAMPLING
 if pilot:
  # Training examples only; pilot execution checks do not expose held-out outcomes.
  bygroup=defaultdict(list)
  for r in rr:
   if r['role']=='train':bygroup['deepmath' if r['source']=='deepmath' else 'gsm8k' if r['source']=='gsm8k' else 'math'].append(r)
  selected=sum([v[:4] for v in bygroup.values()],[])
  dest=ROOT/'pilot'
 else:selected=[r for r in rr if r['index']%SHARDS==shard];dest=ROOT/f'shard_{shard}'
 dest.mkdir(exist_ok=True)
 if (dest/'complete.json').exists():return json.loads((dest/'complete.json').read_text())
 completed=set()
 files=dest.glob('batch_*.jsonl') if pilot else ROOT.glob('shard_*/batch_*.jsonl')
 for p in files:completed.update(json.loads(s)['index'] for s in p.read_text().splitlines())
 completed_for_selection=len(completed&{r['index'] for r in selected})
 remaining=[r for r in selected if r['index'] not in completed]
 if not remaining:
  result=dict(shard=shard,already_complete=True,questions=len(selected),answers_this_call=0,generated_tokens=0,seconds=0,sampling=SAMPLING)
  write(dest/'complete.json',result);commit();return result
 initialized=time.monotonic()
 if _LLM is None:
  _LLM=LLM(model=MODEL,revision=REV,tokenizer_revision=REV,dtype='bfloat16',max_model_len=10240,
   gpu_memory_utilization=.85,max_num_seqs=96,max_num_batched_tokens=8192,enable_chunked_prefill=True,
   enforce_eager=False,seed=SEED,generation_config='vllm',enable_prefix_caching=False,language_model_only=True)
 llm=_LLM
 tok=llm.get_tokenizer();start=time.monotonic();tokens=0;answers=0
 batch_size=64 if pilot else 128
 for offset in range(0,len(remaining),batch_size):
  batch=remaining[offset:offset+batch_size]
  outs=llm.generate([{'prompt_token_ids':tok.encode(r['prompt'],add_special_tokens=False)} for r in batch],
   [SamplingParams(n=r['n_samples'],seed=SEED+1009*r['index'],**SAMPLING) for r in batch],use_tqdm=False)
  result=[{'index':r['index'],'samples':[{'text':s.text,'tokens':len(s.token_ids),'finish_reason':s.finish_reason} for s in o.outputs]} for r,o in zip(batch,outs)]
  path=dest/f'batch_{batch[0]["index"]:05d}.jsonl';temp=path.with_suffix('.tmp')
  temp.write_text(''.join(json.dumps(r)+'\n' for r in result));temp.replace(path)
  answers+=sum(len(r['samples']) for r in result);tokens+=sum(s['tokens'] for r in result for s in r['samples'])
  commit();print(json.dumps({'shard':shard,'questions_done':completed_for_selection+min(offset+batch_size,len(remaining)),'questions_total':len(selected),'generated_tokens':tokens,'seconds':round(time.monotonic()-start)}),flush=True)
 result={'shard':shard,'pilot':pilot,'questions':len(selected),'answers_this_call':answers,'generated_tokens':tokens,'seconds':time.monotonic()-start,'total_seconds_including_engine_init':time.monotonic()-initialized,'vllm':str(vllm.__version__),'sampling':SAMPLING}
 write(dest/'complete.json',result);commit();return result

def grade(commit):
 return grade_records(commit)

def final_box(text):
 # Thinking is enabled: only the final response is submitted for evaluation.
 return legacy.boxed(text.split('</think>',1)[1]) if '</think>' in text else ''

def grade_records(commit,pilot=False,partial=False):
 from math_verify import parse,verify
 rr={r['index']:r for r in rows()};groups=defaultdict(list);details=[];excluded=[]
 paths=list((ROOT/'pilot').glob('batch_*.jsonl')) if pilot else sum([list((ROOT/f'shard_{s}').glob('batch_*.jsonl')) for s in range(SHARDS)],[])
 if not pilot and not partial:
  for shard in range(SHARDS):assert (ROOT/f'shard_{shard}/complete.json').exists()
 seen=set()
 for path in sorted(paths):
  for line in path.read_text().splitlines():
   output=json.loads(line);i=output['index'];r=rr[i]
   if partial and r['role']!='train':continue
   assert i not in seen;seen.add(i)
   gold=parse(r['gold']);assert gold,('invalid reference',i)
   samples=[]
   for k,s in enumerate(output['samples']):
    final=final_box(s['text'])
    try:
     pred=parse(final) if final else []
     correct=bool(verify(gold,pred)) if pred else False
     percent_fixed=False
     if not correct and '%' in final and '%' not in r['gold'] and legacy.asks_percentage(r['problem']):
      fixed=parse(final.replace('\\%','').replace('%',''))
      correct=bool(verify(gold,fixed)) if fixed else False;percent_fixed=correct
    except Exception as e:
     excluded.append(dict(index=i,sample=k,reason=type(e).__name__));continue
    item=dict(correct=correct,parsed=bool(pred),missing_box=not bool(final),truncated=s['finish_reason']=='length',tokens=s['tokens'],percent_fixed=percent_fixed)
    samples.append(item)
    for key in [r['role'],r['role']+'|'+r['group'],r['source']]:groups[key].append(item)
   details.append(dict(index=i,successes=sum(s['correct'] for s in samples),n=len(samples),samples=samples))
 if not pilot and not partial:assert seen==set(rr)
 result={'questions':len(seen),'excluded_unscored':len(excluded),'groups':{k:dict(answers=len(v),successes=sum(x['correct'] for x in v),success_rate=sum(x['correct'] for x in v)/len(v),truncated=sum(x['truncated'] for x in v),missing_final_box=sum(x['missing_box'] for x in v),unparsed=sum(not x['parsed'] for x in v),mean_tokens=sum(x['tokens'] for x in v)/len(v)) for k,v in groups.items()}}
 prefix='pilot_' if pilot else 'partial_' if partial else ''
 write(ROOT/(prefix+'grades.json'),sorted(details,key=lambda g:g['index']));write(ROOT/(prefix+'excluded.json'),excluded);write(ROOT/(prefix+'grading.json'),result);commit();return result

def grade_pilot(commit):
 return grade_records(commit,pilot=True)

def grade_partial_train(commit):
 return grade_records(commit,partial=True)

def extract(commit):
 import numpy as np,torch,transformers
 from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration
 if (ROOT/'extract.json').exists():return json.loads((ROOT/'extract.json').read_text())
 start=time.monotonic();rr=rows();tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
 model=Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,revision=REV,dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa').eval()
 language=model.model.language_model;assert len(language.layers)==32
 captured={};mid=[];final=[]
 def hook(module,inp,out):
  h=out[0] if isinstance(out,tuple) else out
  captured['mid']=h[0,-1].float().detach().cpu().numpy()
 handle=language.layers[23].register_forward_hook(hook);load=time.monotonic()-start
 with torch.inference_mode():
  for i,r in enumerate(rr):
   inputs=tok(r['prompt'],return_tensors='pt',add_special_tokens=False).to('cuda')
   assert inputs.input_ids.shape[1]==r['prompt_tokens']
   output=language(**inputs,use_cache=False)
   mid.append(captured.pop('mid'));final.append(output.last_hidden_state[0,-1].float().cpu().numpy());del output,inputs
   if (i+1)%500==0:print(json.dumps({'features':i+1,'total':len(rr)}),flush=True)
 handle.remove();torch.cuda.synchronize()
 x=np.stack(mid).astype(np.float16);z=np.stack(final).astype(np.float16)
 assert np.isfinite(x).all() and np.isfinite(z).all()
 np.savez(ROOT/'features.npz',layer24=x,final32=z)
 result=dict(model=MODEL,revision=REV,shape=list(x.shape),load_seconds=load,total_seconds=time.monotonic()-start,transformers=str(transformers.__version__),torch=str(torch.__version__),feature_sha256=sha(ROOT/'features.npz'),records_sha256=sha(ROOT/'records.jsonl'))
 write(ROOT/'extract.json',result);commit();return result

def fit(commit):
 import learning
 return learning.run(commit)

def extraction_summary(commit):
 return json.loads((ROOT/'extract.json').read_text())

def check_implementation(commit):
 import learning
 return learning.implementation_checks()

def existing_math(commit):
 import learning
 return learning.existing_math(commit)

def joint_tuned(commit):
 import learning
 return learning.joint_tuned(commit)

def verify_results(commit):
 import numpy as np,joblib,learning
 rr=rows();manifest=json.loads((ROOT/'manifest.json').read_text());result=json.loads((ROOT/'fit.json').read_text())
 assert manifest['records_sha256']==sha(ROOT/'records.jsonl')
 assert result['feature_sha256']==sha(ROOT/'features.npz') and result['grades_sha256']==sha(ROOT/'grades.json')
 assert len({r['question_hash'] for r in rr})==len(rr)
 quality_path=ROOT/'quality_decisions.json'
 if quality_path.exists():
  quality=json.loads(quality_path.read_text());ph=hashlib.sha256(json.dumps([(q['index'],q['prompt']) for q in rr]).encode()).hexdigest();assert ph==quality['prompt_order_sha256']
  assert json.loads((ROOT/'extract.json').read_text())['records_sha256']==quality['records_sha_before']
 grades={g['index']:g for g in json.loads((ROOT/'grades.json').read_text())};y=np.array([grades[i]['successes']/grades[i]['n'] for i in range(len(rr))]);test=np.array([r['index'] for r in rr if r['role'].startswith('test')])
 pred=np.load(ROOT/'math_predictions.npz');assert np.array_equal(pred['y'],y)
 raw=np.load(ROOT/'features.npz')['final32'].astype(float);checked=[]
 for name in result['math']:
  m=learning.metrics(y[test],pred[name][test]);expected=result['math'][name]['test']
  for key in ['nll','brier','frequency_mae','predicted','observed']:assert np.isclose(m[key],expected[key],atol=1e-12)
  if name!='text':
   obj=joblib.load(ROOT/'fits'/name/'head.joblib');q=learning.predict(obj,raw[test[:32]]);assert np.allclose(q,pred[name][test[:32]],atol=1e-12)
  checked.append(name)
 folds=json.loads((SWE/'folds.json').read_text());seen=[]
 for f in folds:assert not set(f['train'])&set(f['test']);seen+=f['test']
 assert len(seen)==len(set(seen))==50
 for s in range(SHARDS):
  meta=json.loads((ROOT/f'shard_{s}/complete.json').read_text());assert meta['sampling']==manifest['sampling']
 verified=dict(math_metrics_recomputed=checked,heads_reloaded=True,question_hashes_unique=len(rr),swe_task_folds_disjoint=True,collection_policy_consistent=True,scored_math_attempts=sum(g['n'] for g in grades.values()),unscored_math_attempts=len(json.loads((ROOT/'excluded.json').read_text())))
 if (ROOT/'joint_tuned.json').exists():
  sr=json.loads((SWE/'records.json').read_text());sy=np.array([r['successes']/r['scored'] for r in sr]);p=np.load(ROOT/'joint_tuned/predictions.npy');m=learning.metrics(sy,p);expected=json.loads((ROOT/'joint_tuned.json').read_text())['metrics'];assert np.isclose(m['nll'],expected['nll'],atol=1e-12);verified['joint_metrics_recomputed']=True
 write(ROOT/'verification.json',verified);commit();return verified

def audit_overlap(commit):
 import numpy as np
 from sklearn.feature_extraction.text import TfidfVectorizer
 rr=rows();train=[r for r in rr if r['role']=='train' and r['source']=='deepmath'];held=[r for r in rr if r['role']!='train']
 old=[json.loads(s) for s in (GENERAL/'records.jsonl').read_text().splitlines()]
 held+=old;texts=[r['problem'] for r in train+held]
 vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),max_features=100000,min_df=2);x=vec.fit_transform(texts);top=[]
 for offset in range(0,len(train),100):
  sim=(x[offset:min(offset+100,len(train))]@x[len(train):].T).toarray()
  for j in range(len(sim)):
   k=int(np.argmax(sim[j]));v=float(sim[j,k])
   if v>.9:top.append(dict(index=train[offset+j]['index'],similarity=v,train_question=train[offset+j]['problem'][:700],held_question=held[k]['problem'][:700],held_group=held[k].get('group',held[k].get('panel'))))
 result=dict(new_train_questions=len(train),comparison_questions=len(held),matches_over_90_percent=sorted(top,key=lambda x:-x['similarity']))
 write(ROOT/'overlap_audit.json',result);commit();return result

def status(commit):
 result={}
 for shard in range(SHARDS):
  files=list((ROOT/f'shard_{shard}').glob('batch_*.jsonl'));n=0;a=0;tokens=0
  for p in files:
   for s in p.read_text().splitlines():
    r=json.loads(s);n+=1;a+=len(r['samples']);tokens+=sum(x['tokens'] for x in r['samples'])
  result[str(shard)]=dict(questions=n,answers=a,generated_tokens=tokens,complete=(ROOT/f'shard_{shard}/complete.json').exists())
 result['features_complete']=(ROOT/'extract.json').exists();result['grading_complete']=(ROOT/'grading.json').exists();result['fitting_complete']=(ROOT/'fit.json').exists()
 return result

def audit_grading(commit):
 import numpy as np
 rr={r['index']:r for r in rows()};gg=json.loads((ROOT/('grades.json' if (ROOT/'grades.json').exists() else 'partial_grades.json')).read_text());rng=np.random.default_rng(SEED+97)
 buckets=defaultdict(list)
 for g in gg:
  if rr[g['index']]['role']!='train':continue
  for k,s in enumerate(g['samples']):
   if not s['correct']:
    reason='budget_without_final' if s['truncated'] and s['missing_box'] else 'missing_final' if s['missing_box'] else 'unparsed_final' if not s['parsed'] else 'graded_incorrect'
    buckets[(rr[g['index']]['source'],reason)].append((g['index'],k))
 chosen=set()
 for key,v in buckets.items():
  for j in rng.choice(len(v),min(3,len(v)),replace=False):chosen.add(v[j])
 outputs={}
 for shard in range(SHARDS):
  for path in (ROOT/f'shard_{shard}').glob('batch_*.jsonl'):
   for line in path.read_text().splitlines():
    r=json.loads(line)
    for k,s in enumerate(r['samples']):
     if (r['index'],k) in chosen:
      q=rr[r['index']];outputs[str((r['index'],k))]=dict(source=q['source'],problem=q['problem'][:500],gold=q['gold'],response_end=s['text'][-600:],finish_reason=s['finish_reason'])
 return dict(training_failure_counts={str(k):len(v) for k,v in buckets.items()},random_examples=outputs)

def audit_pilot(commit):
 rr={r['index']:r for r in rows()};out=[];seen=set()
 for path in (ROOT/'pilot').glob('batch_*.jsonl'):
  for line in path.read_text().splitlines():
   g=json.loads(line);q=rr[g['index']]
   if q['source'] in seen:continue
   seen.add(q['source']);s=g['samples'][0]
   out.append(dict(index=q['index'],source=q['source'],problem=q['problem'][:400],gold=q['gold'],tokens=s['tokens'],finish_reason=s['finish_reason'],response_start=s['text'][:300],response_end=s['text'][-600:]))
 return out

def audit_pilot_truncated(commit):
 rr={r['index']:r for r in rows()};out=[];seen=set()
 for path in (ROOT/'pilot').glob('batch_*.jsonl'):
  for line in path.read_text().splitlines():
   g=json.loads(line);q=rr[g['index']]
   for s in g['samples']:
    if s['finish_reason']!='length' or q['source'] in seen:continue
    seen.add(q['source']);out.append(dict(index=q['index'],source=q['source'],problem=q['problem'][:400],gold=q['gold'],response_end=s['text'][-1200:]))
 return out

def set_math_policy(commit):
 manifest=json.loads((ROOT/'manifest.json').read_text())
 if manifest['sampling']==SAMPLING:return manifest
 assert not any(ROOT.glob('shard_*/batch_*.jsonl'))
 old=dict(manifest['sampling'])
 if (ROOT/'pilot').exists():
  assert not (ROOT/'pilot_coding_settings').exists()
  (ROOT/'pilot').rename(ROOT/'pilot_coding_settings')
  write(ROOT/'pilot_coding_settings/policy.json',old)
  for name in ['pilot_grades.json','pilot_grading.json','pilot_excluded.json']:
   if (ROOT/name).exists():(ROOT/name).rename(ROOT/'pilot_coding_settings'/name)
 manifest['sampling']=SAMPLING;manifest['initial_pilot_sampling']=old
 manifest['policy_reason']='Use Qwen recommended general-thinking settings after training-only pilot exposed frequent budget exhaustion with coding settings.'
 write(ROOT/'manifest.json',manifest);commit();return manifest

def repair_reference(commit):
 rr=rows();r=rr[157];assert '9 cakes each' in r['problem'] and 'Harris has 400g' in r['problem']
 path=ROOT/'quality_decisions.json';quality=json.loads(path.read_text()) if path.exists() else {'reference_corrections':[]}
 if any(c['index']==157 for c in quality['reference_corrections']):return quality
 assert r['gold']=='$500$';before=sha(ROOT/'records.jsonl')
 def prompt_hash(items):return hashlib.sha256(json.dumps([(q['index'],q['prompt']) for q in items]).encode()).hexdigest()
 ph=prompt_hash(rr);original=r['gold'];r['gold_original']=original;r['gold']='\\boxed{1400}'
 assert prompt_hash(rr)==ph
 tmp=ROOT/'records.tmp';tmp.write_text(''.join(json.dumps(q)+'\n' for q in rr));tmp.replace(ROOT/'records.jsonl')
 correction=dict(index=157,old_index=r['old_index'],old_gold=original,new_gold=r['gold'],reason='Two people make 9 cakes each: 18 cakes times 100 grams minus 400 grams contributed by Harris equals 1400 grams. The original reference counts only 9 cakes.',evidence='Manual arithmetic from the question text',prompt_unchanged=True)
 quality['reference_corrections'].append(correction);quality['records_sha_before']=before;quality['records_sha_after']=sha(ROOT/'records.jsonl');quality['prompt_order_sha256']=ph
 manifest=json.loads((ROOT/'manifest.json').read_text());manifest['records_sha256']=quality['records_sha_after'];manifest['reference_corrections']=1;manifest['prompt_order_sha256']=ph
 write(path,quality);write(ROOT/'manifest.json',manifest);commit();return quality

def existing_generalization(commit):
 import learning
 return learning.existing_generalization(commit)
