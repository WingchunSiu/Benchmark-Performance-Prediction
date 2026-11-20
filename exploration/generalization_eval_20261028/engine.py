"""Controlled data comparison. All records, features and fitted weights live on Modal."""
import json, hashlib, re, time
from pathlib import Path
ROOT=Path('/runs/cs467-data-quality-20261028-v1')
MODEL='Qwen/Qwen3-8B'; REV='b968826d9c46dd6066d109eabc6255188de91218'
SEED=4671028
SOURCES={'gsm8k':('openai/gsm8k','740312add88f781978c0658806c59bc2815b9866'),'math':('EleutherAI/hendrycks_math','21a5633873b6a120296cce3e2df9d5550074f4a3')}
TOPICS=['algebra','intermediate_algebra','number_theory','prealgebra','precalculus']
SAMPLING={'temperature':.7,'top_p':.8,'top_k':20,'min_p':0.,'max_tokens':8192}
def write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(p)
def rows():return list(map(json.loads,(ROOT/'records.jsonl').open()))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def boxed(text):
 for match in reversed(list(re.finditer(r'\\boxed\{',text))):
  start=match.start();d=1;j=match.end()
  while j<len(text) and d:
   if text[j]=='{':d+=1
   elif text[j]=='}':d-=1
   j+=1
  if d==0:return text[start:j]
 return ''
def asks_percentage(problem):
 return bool(re.search(r'\b(?:what|which)\s+(?:percent|percentage)\b|\b(?:what|find|calculate|determine|compute)\s+(?:is\s+)?(?:the\s+)?(?:percent|percentage)\b|\bas\s+a\s+percent(?:age)?\b',problem,re.I))

def prepare(commit):
 import numpy as np,pandas as pd
 from collections import Counter,defaultdict
 from huggingface_hub import hf_hub_download
 from transformers import AutoTokenizer
 from math_verify import parse,verify
 ROOT.mkdir(exist_ok=True)
 if (ROOT/'manifest.json').exists():return json.loads((ROOT/'manifest.json').read_text())
 rng=np.random.default_rng(SEED);tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
 excluded=set(r['question_hash'] for r in map(json.loads,Path('/runs/cs467-balanced-math-20261027-v2/records.jsonl').open()))
 used=set(excluded);rejected=Counter();pool=[]
 for source,parts in [('gsm8k',['main']),('math',TOPICS+['geometry','counting_and_probability'])]:
  repo,rev=SOURCES[source]
  for topic in parts:
   for official in ['train','test']:
    file=f'{topic}/{official}-00000-of-00001.parquet'
    df=pd.read_parquet(hf_hub_download(repo,file,repo_type='dataset',revision=rev,cache_dir=str(ROOT/'source_cache')))
    for ix,r in df.iterrows():
     problem=r['question'] if source=='gsm8k' else r['problem']
     qhash=hashlib.sha256(re.sub(r'\s+',' ',problem).strip().encode()).hexdigest()
     if qhash in used:rejected['pilot_or_duplicate']+=1;continue
     used.add(qhash)
     gold='$'+r['answer'].split('####')[-1].strip()+'$' if source=='gsm8k' else boxed(r['solution'])
     if not gold:rejected['missing_reference_final']+=1;continue
     gp=parse(gold)
     if not gp or not verify(gp,gp):rejected['reference_parse']+=1;continue
     prompt=tok.apply_chat_template([{'role':'user','content':problem+'\n\nSolve the problem. Put your final answer in \\boxed{...}.'}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
     nt=len(tok.encode(prompt,add_special_tokens=False))
     if nt>2048:rejected['prompt_length']+=1;continue
     if source=='math' and r['level'] not in [f'Level {k}' for k in range(1,6)]:rejected['unrated_difficulty']+=1;continue
     level=0 if source=='gsm8k' else int(r['level'].split()[-1])
     pool.append(dict(source=source,topic=topic,official_split=official,source_row=int(ix),problem=problem,gold=gold,reference_solution=r['answer'] if source=='gsm8k' else r['solution'],question_hash=qhash,prompt=prompt,prompt_tokens=nt,level=level))
 selected=[];chosen=set()
 def take(source,official,n,role,topics=None,levels=None,stratify=True):
  candidates=[r for r in pool if r['source']==source and r['official_split']==official and r['question_hash'] not in chosen and (topics is None or r['topic'] in topics) and (levels is None or r['level'] in levels)]
  assert len(candidates)>=n,(source,official,role,n,len(candidates))
  if stratify:
   groups=defaultdict(list)
   for r in candidates:groups[(r['topic'],r['level'])].append(r)
   for g in groups.values():rng.shuffle(g)
   picked=[]
   while len(picked)<n:
    keys=list(groups);rng.shuffle(keys)
    for key in keys:
     if groups[key]:picked.append(groups[key].pop())
     if len(picked)==n:break
  else:picked=[candidates[i] for i in rng.choice(len(candidates),n,replace=False)]
  for r in picked:
   r=r.copy();r.update(role=role,index=len(selected),n_samples=2 if role=='train' else 6)
   r['group']='gsm8k' if source=='gsm8k' else 'math:'+r['topic']
   selected.append(r);chosen.add(r['question_hash'])
 # Membership uses source metadata only, before solver outcomes.
 take('gsm8k','train',800,'train',stratify=False)
 take('math','train',800,'train',TOPICS,[1,2])
 take('math','train',800,'train',TOPICS,[3,4,5])
 take('gsm8k','train',50,'dev_id',stratify=False)
 take('math','train',150,'dev_id',TOPICS)
 take('math','train',60,'dev_ood',['geometry'])
 take('gsm8k','test',100,'test_id',stratify=False)
 take('math','test',250,'test_id',TOPICS)
 take('math','test',150,'test_ood',['counting_and_probability'])
 assert len(chosen)==len(selected)
 (ROOT/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
 counts=Counter((r['role'],r['group'],r['level']) for r in selected)
 manifest=dict(questions=len(selected),answers=sum(r['n_samples'] for r in selected),model=MODEL,revision=REV,sources=SOURCES,sampling=SAMPLING,thinking=False,seed=SEED,counts={'|'.join(map(str,k)):v for k,v in counts.items()},roles=dict(Counter(r['role'] for r in selected)),excluded=dict(rejected),reference_policy='Last complete boxed reference answer (MATH); official numeric answer (GSM8K); parse and reflexive-equivalence checks before selection',records_sha256=sha(ROOT/'records.jsonl'),cloud_root=str(ROOT),train_topics=TOPICS,dev_ood_topic='geometry',test_ood_topic='counting_and_probability')
 write(ROOT/'manifest.json',manifest);commit();return manifest

def generate(shard,commit):
 from vllm import LLM,SamplingParams
 dest=ROOT/f'shard_{shard}';dest.mkdir(exist_ok=True)
 if (dest/'complete.json').exists():return json.loads((dest/'complete.json').read_text())
 all_rows=[r for r in rows() if r['index']%4==shard]
 completed=set()
 for path in dest.glob('batch_*.jsonl'):
  completed.update(r['index'] for r in map(json.loads,path.open()))
 rr=[r for r in all_rows if r['index'] not in completed]
 if not rr:
  result=dict(shard=shard,questions=len(all_rows),answers_this_invocation=0,seconds=0)
  write(dest/'complete.json',result);commit();return result
 llm=LLM(model=MODEL,revision=REV,tokenizer_revision=REV,dtype='bfloat16',max_model_len=10240,gpu_memory_utilization=.85,max_num_seqs=48,max_num_batched_tokens=8192,enable_chunked_prefill=True,enforce_eager=True,seed=SEED,generation_config='vllm',enable_prefix_caching=False)
 tok=llm.get_tokenizer();start=time.monotonic();answers=0
 confidence_path=ROOT/f'confidence_{shard}.jsonl'
 if not confidence_path.exists():
  policy=json.loads(Path('/root/experiment/verbal_protocol.json').read_text())
  prompts=[tok.apply_chat_template([{'role':'user','content':policy['prompt_prefix']+r['problem']+policy['prompt_suffix']}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for r in all_rows]
  replies=llm.generate([{'prompt_token_ids':tok.encode(p,add_special_tokens=False)} for p in prompts],SamplingParams(temperature=0,max_tokens=8),use_tqdm=False)
  cc=[]
  for row,out in zip(all_rows,replies):
   value=out.outputs[0].text;match=re.fullmatch(r'\s*(\d{1,3}(?:\.\d+)?)\s*%?\s*',value)
   probability=float(match.group(1))/100 if match and 0<=float(match.group(1))<=100 else None
   cc.append(dict(index=row['index'],text=value,probability=probability))
  confidence_path.write_text(''.join(json.dumps(v)+'\n' for v in cc));commit()
 for offset in range(0,len(rr),256):
  batch=rr[offset:offset+256]
  outpath=dest/f'batch_resume_{batch[0]["index"]:05d}.jsonl'
  assert not outpath.exists()
  outputs=llm.generate([{'prompt_token_ids':tok.encode(r['prompt'],add_special_tokens=False)} for r in batch],[SamplingParams(n=r['n_samples'],seed=SEED+1009*r['index'],**SAMPLING) for r in batch],use_tqdm=False)
  result=[{'index':r['index'],'samples':[{'text':s.text,'tokens':len(s.token_ids),'finish_reason':s.finish_reason} for s in o.outputs]} for r,o in zip(batch,outputs)]
  outpath.write_text(''.join(json.dumps(r)+'\n' for r in result));answers+=sum(len(r['samples']) for r in result)
  commit();print(json.dumps({'shard':shard,'questions_done':len(completed)+min(offset+256,len(rr)),'questions_total':len(all_rows),'seconds':round(time.monotonic()-start)}),flush=True)
 result=dict(shard=shard,questions=len(all_rows),answers_this_invocation=answers,seconds=time.monotonic()-start)
 write(dest/'complete.json',result);commit();return result

def extract(commit):
 import torch,numpy as np
 from transformers import AutoModel,AutoTokenizer
 if (ROOT/'extract.json').exists():return json.loads((ROOT/'extract.json').read_text())
 rr=rows();tok=AutoTokenizer.from_pretrained(MODEL,revision=REV);tokens=[tok.encode(r['prompt'],add_special_tokens=False) for r in rr]
 model=AutoModel.from_pretrained(MODEL,revision=REV,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
 assert len(model.layers)==36
 h=np.empty((len(rr),2,model.config.hidden_size),dtype=np.float16);cap={}
 def hook(k):
  def fn(mod,args,out):cap[k]=(out[0] if isinstance(out,tuple) else out)[:,-1].float().cpu().numpy()
  return fn
 hooks=[model.layers[23].register_forward_hook(hook(0)),model.norm.register_forward_hook(hook(1))]
 order=sorted(range(len(rr)),key=lambda i:len(tokens[i]));start=time.monotonic()
 with torch.inference_mode():
  for off in range(0,len(rr),16):
   ii=order[off:off+16];width=max(len(tokens[i]) for i in ii)
   ids=torch.full((len(ii),width),tok.pad_token_id,device='cuda',dtype=torch.long);mask=torch.zeros_like(ids)
   for j,i in enumerate(ii):
    ids[j,-len(tokens[i]):]=torch.tensor(tokens[i],device='cuda');mask[j,-len(tokens[i]):]=1
   model(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False)
   for k in [0,1]:h[ii,k]=cap[k]
   if off%512==0:print(json.dumps({'features':off+len(ii),'total':len(rr)}),flush=True)
 for hook in hooks:hook.remove()
 assert np.isfinite(h).all();np.save(ROOT/'features.npy',h)
 result=dict(shape=list(h.shape),seconds=time.monotonic()-start,sha256=sha(ROOT/'features.npy'))
 write(ROOT/'extract.json',result);commit();return result

def grade(commit,partial=False):
 from collections import defaultdict
 from math_verify import parse,verify
 rr=rows();allout={}
 for shard in range(4):
  if not partial:assert (ROOT/f'shard_{shard}/complete.json').exists()
  for p in sorted((ROOT/f'shard_{shard}').glob('batch_*.jsonl')):
   for r in map(json.loads,p.open()):assert r['index'] not in allout;allout[r['index']]=r
 if partial:rr=[r for r in rr if r['index'] in allout]
 else:assert len(allout)==len(rr)
 groups=defaultdict(list);details=[];flags=[]
 for r in rr:
  gold=parse(r['gold']);out=[];checked={}
  assert len(allout[r['index']]['samples'])==r['n_samples']
  for k,s in enumerate(allout[r['index']]['samples']):
   final=boxed(s['text'])
   if final not in checked:
    pred=parse(final) if final else []
    raw_correct=bool(verify(gold,pred)) if pred else False
    correct=raw_correct;percent_fixed=False;binary_fixed=False
    binary_gold=re.fullmatch(r'\\boxed\{(yes|no)\}',r['gold'],flags=re.I)
    if binary_gold:
     binary_pred=re.match(r'^\s*(?:\\(?:boxed|text|mathrm|operatorname)\s*\{\s*)*(yes|no)\b',final,flags=re.I)
     correct=bool(binary_pred and binary_pred.group(1).lower()==binary_gold.group(1).lower())
     binary_fixed=correct!=raw_correct
    if not correct and '%' in final and '%' not in r['gold'] and asks_percentage(r['problem']):
     unitless=parse(final.replace('\\%','').replace('%',''))
     correct=bool(verify(gold,unitless)) if unitless else False
     percent_fixed=correct and not raw_correct
    checked[final]=(bool(pred),correct,raw_correct,percent_fixed,binary_fixed)
   parsed,correct,raw_correct,percent_fixed,binary_fixed=checked[final]
   item=dict(correct=correct,raw_correct=raw_correct,percent_unit_fixed=percent_fixed,binary_fixed=binary_fixed,parsed=parsed,missing_box=not bool(final),truncated=s['finish_reason']=='length',tokens=s['tokens'])
   out.append(item)
   if not parsed or item['truncated']:flags.append(dict(index=r['index'],sample=k,**item))
   for group in [r['role'],r['role']+'|'+r['group'],r['role']+'|level'+str(r['level'])]:groups[group].append(item)
  details.append(dict(index=r['index'],successes=sum(x['correct'] for x in out),n=len(out),samples=out))
 def agg(g):return dict(answers=len(g),correct=sum(s['correct'] for s in g),success_rate=sum(s['correct'] for s in g)/len(g),unparsed=sum(not s['parsed'] for s in g),missing_box=sum(s['missing_box'] for s in g),truncated=sum(s['truncated'] for s in g),percent_unit_fixes=sum(s.get('percent_unit_fixed',False) for s in g),binary_fixes=sum(s.get('binary_fixed',False) for s in g))
 summary=dict(groups={k:agg(v) for k,v in groups.items()},questions=len(rr),mixed_questions=sum(0<d['successes']<d['n'] for d in details),flags=len(flags))
 prefix='partial_' if partial else ''
 write(ROOT/(prefix+'grades.json'),details);write(ROOT/(prefix+'grade_flags.json'),flags);write(ROOT/(prefix+'grading.json'),summary);commit();return summary

def nll(y,p):
 import numpy as np
 p=np.clip(p,1e-7,1-1e-7);return -y*np.log(p)-(1-y)*np.log1p(-p)
def metrics(y,p,groups):
 import numpy as np
 from sklearn.metrics import roc_auc_score
 y=np.asarray(y);p=np.asarray(p);groups=np.asarray(groups);loss=nll(y,p)
 auc=float(roc_auc_score(np.r_[np.ones(len(y)),np.zeros(len(y))],np.r_[p,p],sample_weight=np.r_[y,1-y])) if 0<y.mean()<1 else None
 bins=[]
 for lo in np.arange(0,1,.1):
  sel=(p>=lo)&(p<lo+.1 if lo<.89 else p<=1)
  if sel.any():bins.append(dict(low=round(float(lo),1),n=int(sel.sum()),predicted=float(p[sel].mean()),observed=float(y[sel].mean())))
 return dict(questions=len(y),nll=float(loss.mean()),macro_nll=float(np.mean([loss[groups==g].mean() for g in sorted(set(groups))])),brier=float(np.mean(p*p-2*p*y+y)),auc=auc,predicted=float(p.mean()),observed=float(y.mean()),bins=bins)

def fit(commit):
 import numpy as np,joblib,warnings
 from sklearn.preprocessing import StandardScaler
 from sklearn.linear_model import LogisticRegression
 from sklearn.feature_extraction.text import TfidfVectorizer
 from sklearn.exceptions import ConvergenceWarning
 from scipy.sparse import vstack,issparse
 from threadpoolctl import threadpool_limits
 threadpool_limits(6)
 if (ROOT/'fit.json').exists():return json.loads((ROOT/'fit.json').read_text())
 rr=rows();grade_path=ROOT/('grades.json' if (ROOT/'grades.json').exists() else 'partial_grades.json')
 gg=json.loads(grade_path.read_text());h=np.load(ROOT/'features.npy')
 known={g['index']:g for g in gg}
 assert all(r['index'] in known for r in rr if not r['role'].startswith('test'))
 y=np.full(len(rr),np.nan);first_y=np.full(len(rr),np.nan);raw_y=np.full(len(rr),np.nan)
 for i,g in known.items():
  y[i]=g['successes']/g['n'];first_y[i]=g['samples'][0]['correct'];raw_y[i]=np.mean([s['raw_correct'] for s in g['samples']])
 role=np.array([r['role'] for r in rr]);group=np.array([r['group'] for r in rr])
 quality=json.loads((Path('/root/experiment')/'quality_decisions.json').read_text())
 write(ROOT/'quality_decisions.json',quality)
 eligible=(role=='train')&~np.isin(np.arange(len(rr)),quality['exclude_training_indices'])
 train=np.flatnonzero(eligible);gsm=np.array([i for i in train if rr[i]['source']=='gsm8k']);easy=np.array([i for i in train if rr[i]['source']=='math' and rr[i]['level']<=2]);hard=np.array([i for i in train if rr[i]['source']=='math' and rr[i]['level']>=3])
 rng=np.random.default_rng(SEED+31);rng.shuffle(gsm);rng.shuffle(easy);rng.shuffle(hard)
 matched=min(len(gsm),len(easy),len(hard));half=matched//2;quarter=(matched-half)//2
 conditions={'word_problems':gsm[:matched],'easy_math':easy[:matched],'harder_math':hard[:matched],'broad_math':np.r_[easy[:half],hard[:matched-half]],'mixed':np.r_[gsm[:half],easy[:quarter],hard[:matched-half-quarter]],'all_math':np.r_[easy,hard],'all_data':train}
 specs=[(name,'layer24',ix,2) for name,ix in conditions.items()]+[('all_data_final','final',train,2),('all_data_length','length',train,2),('all_data_tfidf','tfidf',train,2),('all_data_uncorrected','layer24',train,2)]
 # Equal generated-answer budget: broader coverage versus repeated labels.
 half_budget=min(len(gsm)//2,len(easy)//2,len(hard)//2)
 repeat_ix=np.r_[gsm[:half_budget],easy[:half_budget],hard[:half_budget]]
 breadth_ix=np.r_[gsm[:2*half_budget],easy[:2*half_budget],hard[:2*half_budget]]
 specs.extend([('breadth_budget','layer24',breadth_ix,1),('repeats_budget','layer24',repeat_ix,2)])
 lengths=np.array([[np.log1p(r['prompt_tokens']),np.log1p(len(r['problem'])),np.log1p(sum(c.isdigit() for c in r['problem'])),np.log1p(r['problem'].count('\n'))] for r in rr])
 results={};predictions={};d_id=role=='dev_id';d_ood=role=='dev_ood'
 def score(p):return .5*(metrics(y[d_id],p[d_id],group[d_id])['macro_nll']+metrics(y[d_ood],p[d_ood],group[d_ood])['nll'])
 for name,feature,ix,label_count in specs:
  target=raw_y if name=='all_data_uncorrected' else (first_y if label_count==1 else y)
  dest=ROOT/'fits'/name;dest.mkdir(parents=True,exist_ok=True)
  if (dest/'result.json').exists():
   results[name]=json.loads((dest/'result.json').read_text());predictions[name]=np.load(dest/'prediction.npy');continue
  if feature=='tfidf':
   trans=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=20000,sublinear_tf=True)
   trans.fit([rr[i]['problem'] for i in ix]);x=trans.transform([r['problem'] for r in rr]);grid=[.01,.1,1.,10.,100.]
  else:
   x=lengths if feature=='length' else h[:,0 if feature=='layer24' else 1].astype(np.float32)
   trans=StandardScaler().fit(x[ix]);x=trans.transform(x);grid=[1e-5,1e-4,1e-3,1e-2,1e-1] if feature!='length' else [.001,.01,.1,1.,10.]
  xx=vstack([x[ix],x[ix]]) if issparse(x) else np.concatenate([x[ix],x[ix]])
  yy=np.r_[np.ones(len(ix)),np.zeros(len(ix))];weights=np.r_[target[ix],1-target[ix]]
  best=None;trials=[]
  for c in grid:
   with warnings.catch_warnings():
    warnings.simplefilter('error',ConvergenceWarning)
    lm=LogisticRegression(C=c,max_iter=3000,tol=1e-5).fit(xx,yy,sample_weight=weights)
   p=lm.predict_proba(x)[:,1];s=score(p)
   trials.append(dict(C=c,development_score=s))
   if best is None or s<best[0]:best=(s,c,lm,p)
  s,c,lm,p=best;predictions[name]=p
  np.save(dest/'prediction.npy',p);np.save(dest/'train_indices.npy',ix);joblib.dump(dict(transform=trans,head=lm,feature=feature),dest/'model.joblib')
  result=dict(train_questions=len(ix),train_answers=len(ix)*label_count,train_success=float(target[ix].mean()),answers_per_question=label_count,feature=feature,C=c,trials=trials,development_score=s,dev_id=metrics(y[d_id],p[d_id],group[d_id]),dev_ood=metrics(y[d_ood],p[d_ood],group[d_ood]),prediction_sha256=sha(dest/'prediction.npy'))
  write(dest/'result.json',result);results[name]=result;commit()
  print(json.dumps({'fit':name,'C':c,'development_score':round(s,5),'train_success':round(float(y[ix].mean()),3)}),flush=True)
 # Apply the existing MMLU-trained head to the new question features as a transfer reference.
 old=joblib.load('/runs/cs467-multilayer-success-20261025-v1/fits/layer24/model.joblib')
 p=old['head'].predict_proba(old['scaler'].transform(h[:,0].astype(np.float32)))[:,1]
 dest=ROOT/'fits'/'historical_mmlu';dest.mkdir(exist_ok=True);np.save(dest/'prediction.npy',p)
 results['historical_mmlu']=dict(train_questions=6741,development_score=score(p),prediction_sha256=sha(dest/'prediction.npy'),training_source='Historical MMLU outcomes; original answering policy differs from the new collection')
 # Constants provide the baseline for each training recipe.
 for name,ix in conditions.items():
  p=np.full(len(rr),y[ix].mean());dest=ROOT/'fits'/('constant_'+name);dest.mkdir(exist_ok=True);np.save(dest/'prediction.npy',p)
  results['constant_'+name]=dict(train_questions=len(ix),train_success=float(y[ix].mean()),prediction_sha256=sha(dest/'prediction.npy'),development_score=score(p))
 selected=min([name for name in results if not name.startswith('constant_') and name!='all_data_uncorrected'],key=lambda name:results[name]['development_score'])
 write(ROOT/'fit.json',results);write(ROOT/'lock.json',dict(selected=selected,hashes={k:v['prediction_sha256'] for k,v in results.items()},selection='Mean of familiar-family macro NLL and excluded geometry NLL on development questions'))
 commit();return dict(selected=selected,methods={k:{q:v[q] for q in ['train_questions','development_score'] if q in v} for k,v in results.items()})

def evaluate(commit):
 import numpy as np
 rr=rows();gg=json.loads((ROOT/'grades.json').read_text());lock=json.loads((ROOT/'lock.json').read_text());fitresults=json.loads((ROOT/'fit.json').read_text())
 y=np.array([g['successes']/g['n'] for g in gg]);role=np.array([r['role'] for r in rr]);group=np.array([r['group'] for r in rr]);source=np.array([r['source'] for r in rr]);level=np.array([r['level'] for r in rr]);test=np.char.startswith(role,'test')
 masks={'test_all':test,'test_id':role=='test_id','test_ood':role=='test_ood','test_gsm8k':test&(source=='gsm8k'),'test_math_id':(role=='test_id')&(source=='math'),'test_math_easy':test&(source=='math')&(level<=2),'test_math_harder':test&(source=='math')&(level>=3)}
 pred={};results={}
 for name,checksum in lock['hashes'].items():
  path=ROOT/'fits'/name/'prediction.npy';assert sha(path)==checksum;pred[name]=np.load(path)
  results[name]={label:metrics(y[mask],pred[name][mask],group[mask]) for label,mask in masks.items() if mask.any()}
 comparisons={};rng=np.random.default_rng(SEED+92)
 for a,b in [('broad_math','easy_math'),('broad_math','word_problems'),('mixed','broad_math'),('all_math','broad_math'),('all_data','all_math'),('all_data','all_data_length'),('all_data','all_data_tfidf'),('all_data','all_data_final'),('all_data','historical_mmlu'),('breadth_budget','repeats_budget'),('all_data','breadth_budget'),('all_data','all_data_uncorrected'),('mixed','word_problems'),('mixed','easy_math'),('mixed','harder_math'),('all_data','mixed'),('all_data','constant_all_data')]:
  pairs={}
  for label in ['test_math_id','test_ood','test_all']:
   mask=masks[label];delta=nll(y[mask],pred[a][mask])-nll(y[mask],pred[b][mask]);bs=np.array([rng.choice(delta,len(delta)).mean() for _ in range(2000)])
   pairs[label]=dict(nll_difference=float(delta.mean()),ci95=np.quantile(bs,[.025,.975]).tolist())
  comparisons[a+'_minus_'+b]=pairs
 previous={g['index']:g for g in json.loads((ROOT/'partial_grades.json').read_text())}
 assert all(previous[g['index']]==g for g in gg if not rr[g['index']]['role'].startswith('test'))
 result=dict(selected=lock['selected'],metrics=results,comparisons=comparisons,training=fitresults,grading=json.loads((ROOT/'grading.json').read_text()),quality=json.loads((ROOT/'quality_decisions.json').read_text()),policy=SAMPLING,cloud_root=str(ROOT),grades_sha256=sha(ROOT/'grades.json'),fit_labels_unchanged=True)
 for filename in ['experiment.py','remote_run.py','PROTOCOL.md','quality_decisions.json','AUDIT.md']:
  (ROOT/filename).write_bytes((Path('/root/experiment')/filename).read_bytes())
 write(ROOT/'evaluate.json',result);commit();return result

def audit_sample(commit):
 import numpy as np
 from math_verify import parse,verify
 rr=rows();prefix='' if (ROOT/'grades.json').exists() else 'partial_'
 gg=json.loads((ROOT/(prefix+'grades.json')).read_text());rng=np.random.default_rng(SEED+57)
 outputs={}
 for shard in range(4):
  for p in sorted((ROOT/f'shard_{shard}').glob('batch_*.jsonl')):
   for r in map(json.loads,p.open()):outputs[r['index']]=r
 samples=[]
 for outcome in [True,False]:
  candidates=[(g['index'],j) for g in gg if rr[g['index']]['role'] in ['train','dev_id','dev_ood'] for j,s in enumerate(g['samples']) if s['correct']==outcome]
  for k in rng.choice(len(candidates),12,replace=False):
   i,j=candidates[k];r=rr[i];s=outputs[i]['samples'][j];samples.append(dict(index=i,sample=j,role=r['role'],topic=r['topic'],problem=r['problem'],reference=r['gold'],answer=boxed(s['text']),correct=outcome,response_tail=s['text'][-1800:]))
 flags=json.loads((ROOT/(prefix+'grade_flags.json')).read_text())
 flagged=[]
 for flag in flags:
  i=flag['index'];j=flag['sample'];r=rr[i];s=outputs[i]['samples'][j]
  flagged.append(dict(**flag,role=r['role'],reference=r['gold'],answer=boxed(s['text']),response_tail=s['text'][-1500:]))
 write(ROOT/'manual_audit.json',dict(sample=samples,flagged=flagged));commit()
 return dict(sample=samples,flagged=flagged[:30],total_flags=len(flags))

def audit_early(commit):
 from math_verify import parse,verify
 import numpy as np
 rr=rows();candidates=[]
 for shard in range(4):
  for p in sorted((ROOT/f'shard_{shard}').glob('batch_*.jsonl')):
   for output in map(json.loads,p.open()):
    row=rr[output['index']]
    if row['role']!='train':continue
    for j,s in enumerate(output['samples']):candidates.append((row,j,s))
 rng=np.random.default_rng(SEED+14);picked=[]
 for source in ['gsm8k','math']:
  pool=[v for v in candidates if v[0]['source']==source]
  for k in rng.choice(len(pool),min(8,len(pool)),replace=False):
   r,j,s=pool[k];gold=parse(r['gold']);final=boxed(s['text']);pred=parse(final) if final else []
   picked.append(dict(index=r['index'],sample=j,source=source,topic=r['topic'],level=r['level'],problem=r['problem'],reference=r['gold'],answer=final,correct=bool(verify(gold,pred)) if pred else False,finish_reason=s['finish_reason']))
 write(ROOT/'early_audit.json',dict(available_training_answers=len(candidates),sample=picked));commit();return dict(available_training_answers=len(candidates),sample=picked)

def collection_status(commit):
 from collections import defaultdict
 import numpy as np
 rr=rows();groups=defaultdict(list);n=0
 for shard in range(4):
  for p in sorted((ROOT/f'shard_{shard}').glob('batch_*.jsonl')):
   for output in map(json.loads,p.open()):
    r=rr[output['index']];n+=1
    for s in output['samples']:groups[r['role']+'|'+r['source']+'|'+('easy' if r['level']<=2 else 'harder')].append(s)
 return dict(completed_questions=n,groups={key:dict(answers=len(ss),truncated=sum(s['finish_reason']=='length' for s in ss),mean_tokens=float(np.mean([s['tokens'] for s in ss])),median_tokens=float(np.median([s['tokens'] for s in ss]))) for key,ss in groups.items()})

def grade_partial(commit):return grade(commit,partial=True)

def audit_view(commit):
 a=json.loads((ROOT/'manual_audit.json').read_text())
 return dict(failures=[{k:v for k,v in r.items() if k!='response_tail'} for r in a['sample'] if not r['correct']],flags=[{k:v for k,v in r.items() if k!='response_tail'} for r in a['flagged']])

def data_summary(commit):
 from collections import Counter,defaultdict
 rr=rows();gg=json.loads((ROOT/'grades.json').read_text());quality=json.loads((ROOT/'quality_decisions.json').read_text());exclude=set(quality['exclude_training_indices'])
 groups=defaultdict(Counter)
 for r,g in zip(rr,gg):
  if r['role']!='train' or r['index'] in exclude:continue
  name='word_problems' if r['source']=='gsm8k' else ('easy_math' if r['level']<=2 else 'harder_math')
  for key in [name,'all']:
   c=groups[key];c['questions']+=1;c['answers']+=g['n'];c['successes']+=g['successes'];c['failures']+=g['n']-g['successes']
   c['mixed_questions']+=int(0<g['successes']<g['n']);c['both_correct']+=int(g['successes']==g['n']);c['both_wrong']+=int(g['successes']==0)
 result={k:dict(v) for k,v in groups.items()};write(ROOT/'data_summary.json',result);commit();return result
