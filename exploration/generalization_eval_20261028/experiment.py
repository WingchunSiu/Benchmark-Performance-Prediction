import json,re,hashlib,time,copy
from pathlib import Path
import engine
ROOT=Path('/runs/cs467-generalization-eval-20261028-v1')
OLD=Path('/runs/cs467-data-quality-20261028-v1')
SEED=4671029
engine.ROOT=ROOT;engine.SEED=SEED
write=engine.write;sha=engine.sha;MODEL=engine.MODEL;REV=engine.REV
SOURCES={
 'gsm8k':('openai/gsm8k','740312add88f781978c0658806c59bc2815b9866'),
 'math':('EleutherAI/hendrycks_math','21a5633873b6a120296cce3e2df9d5550074f4a3'),
 'svamp':('ChilleD/SVAMP','5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef'),
 'asdiv':('EleutherAI/asdiv','8f95807222d87b4c688c3c22a6ba2801e1fa03e2'),
 'aime2024':('HuggingFaceH4/aime_2024','2fe88a2f1091d5048c0f36abc874fb997b3dd99a'),
 'aime2025':('yentinglin/aime_2025','6f71d77b0b89b9dabe07ab466c51df33f514df7f'),
 'deepmath':('zwhe99/DeepMath-103K','5cf055d1fe3d7a2eb19719ac020211469736ae44'),
 'arc':('allenai/ai2_arc','210d026faf9955653af8916fad021475a3f00453')}
FROZEN=['word_problems','easy_math','harder_math','broad_math','mixed','all_math','all_data','all_data_final','all_data_length','all_data_tfidf','breadth_budget','repeats_budget']
def canon(s):return re.sub(r'\s+','',s).casefold()
def prepare(commit):
 import numpy as np,pandas as pd
 from collections import Counter,defaultdict
 from huggingface_hub import hf_hub_download
 from transformers import AutoTokenizer
 from math_verify import parse,verify
 ROOT.mkdir(exist_ok=True)
 if (ROOT/'manifest.json').exists():return json.loads((ROOT/'manifest.json').read_text())
 rng=np.random.default_rng(SEED);tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
 old=list(map(json.loads,(OLD/'records.jsonl').open()))+list(map(json.loads,Path('/runs/cs467-balanced-math-20261027-v2/records.jsonl').open()))
 seen={canon(r['problem']) for r in old};selected=[];excluded=Counter()
 def read(source,file,columns=None):
  repo,rev=SOURCES[source];path=hf_hub_download(repo,file,repo_type='dataset',revision=rev,cache_dir=str(ROOT/'source_cache'))
  return pd.read_parquet(path,columns=columns)
 def accept(r,panel):
  key=canon(r['problem'])
  if key in seen:excluded[panel+'|duplicate']+=1;return False
  gold=parse(r['gold'])
  if not gold or not verify(gold,gold):excluded[panel+'|reference_parse']+=1;return False
  suffix='\n\nSolve the problem. Put your final answer in \\boxed{...}.'
  if panel=='arc_challenge':suffix='\n\nAnswer the question. Put only the option letter in \\boxed{...}.'
  prompt=tok.apply_chat_template([{'role':'user','content':r['problem']+suffix}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
  nt=len(tok.encode(prompt,add_special_tokens=False))
  if nt>2048:excluded[panel+'|prompt_length']+=1;return False
  r.update(index=len(selected),question_hash=hashlib.sha256(key.encode()).hexdigest(),role='test',group=panel,panel=panel,n_samples=4,prompt=prompt,prompt_tokens=nt)
  selected.append(r);seen.add(key);return True
 def sample(candidates,n,panel,stratified=False):
  if stratified:
   groups=defaultdict(list)
   for r in candidates:groups[(r.get('topic',''),r.get('level',0))].append(r)
   for v in groups.values():rng.shuffle(v)
   order=[]
   while any(groups.values()):
    keys=list(groups);rng.shuffle(keys)
    for k in keys:
     if groups[k]:order.append(groups[k].pop())
  else:order=[candidates[i] for i in rng.permutation(len(candidates))]
  accepted=0
  for r in order:
   if accept(r,panel):accepted+=1
   if accepted==n:break
  assert accepted==n,(panel,n,accepted)
  print(json.dumps({'prepared':panel,'questions':n}),flush=True)
 gsm=read('gsm8k','main/test-00000-of-00001.parquet')
 sample([dict(source='gsm8k',source_row=int(i),source_split='test',problem=r['question'],gold='$'+r['answer'].split('####')[-1].strip()+'$',reference_original=r['answer'],topic='word_problem',level=0) for i,r in gsm.iterrows()],100,'gsm8k_fresh')
 mathrows=[]
 for topic in engine.TOPICS+['geometry','counting_and_probability']:
  df=read('math',topic+'/test-00000-of-00001.parquet')
  for i,r in df.iterrows():
   if r['level'] not in [f'Level {k}' for k in range(1,6)]:continue
   mathrows.append(dict(source='math',source_row=int(i),source_split='test',problem=r['problem'],gold=engine.boxed(r['solution']),reference_original=r['solution'],topic=topic,level=int(r['level'][-1])))
 for panel,topics in [('math_familiar',engine.TOPICS),('math_counting',['counting_and_probability']),('math_geometry',['geometry'])]:sample([r for r in mathrows if r['topic'] in topics],100,panel,True)
 df=read('svamp','data/test-00000-of-00001.parquet')
 sample([dict(source='svamp',source_row=int(i),source_split='test',problem=r['Body'].strip()+' '+r['Question'].strip(),gold='$'+str(r['Answer'])+'$',reference_original=str(r['Answer']),topic=str(r['Type']),level=0) for i,r in df.iterrows()],150,'svamp')
 df=read('asdiv','asdiv/validation-00000-of-00001.parquet');candidates=[]
 for i,r in df.iterrows():
  match=re.fullmatch(r'\s*([+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:\s*/\s*\d+)?)\s*(?:\([^)]*\))?\s*',r['answer'])
  if not match:excluded['asdiv|non_scalar_reference']+=1;continue
  candidates.append(dict(source='asdiv',source_row=int(i),source_split='validation',problem=r['body'].strip()+' '+r['question'].strip(),gold='$'+match.group(1).replace(',','')+'$',reference_original=r['answer'],topic=r['solution_type'],level=0))
 sample(candidates,150,'asdiv')
 for source,file in [('aime2024','data/train-00000-of-00001.parquet'),('aime2025','data/train-00000-of-00001-243207c6c994e1bd.parquet')]:
  df=read(source,file)
  sample([dict(source=source,source_row=int(i),source_split='train',problem=r['problem'],gold='$'+str(r['answer'])+'$',reference_original=str(r['answer']),topic=source,level=0) for i,r in df.iterrows()],30,'aime')
 for shard in range(10):
  df=read('deepmath',f'data/train-{shard:05d}-of-00010.parquet',columns=['question','final_answer','difficulty','topic'])
  candidates=[dict(source='deepmath',source_shard=shard,source_row=int(i),source_split='train',problem=r['question'],gold=r'\boxed{'+r['final_answer']+'}',reference_original=r['final_answer'],topic=r['topic'],level=float(r['difficulty'])) for i,r in df.iterrows()]
  sample(candidates,15,'deepmath')
 df=read('arc','ARC-Challenge/test-00000-of-00001.parquet');candidates=[]
 for i,r in df.iterrows():
  ch=r['choices'];labels=list(ch['label']);texts=list(ch['text']);answer=chr(65+labels.index(str(r['answerKey'])))
  problem=r['question']+'\n'+'\n'.join(f'{chr(65+j)}. {s}' for j,s in enumerate(texts))
  candidates.append(dict(source='arc',source_row=int(i),source_split='test',problem=problem,gold=r'\boxed{'+answer+'}',reference_original=str(r['answerKey']),topic='science',level=0))
 sample(candidates,150,'arc_challenge')
 assert len(selected)==1060
 (ROOT/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
 manifest=dict(questions=len(selected),answers=sum(r['n_samples'] for r in selected),panels=dict(Counter(r['panel'] for r in selected)),sources=SOURCES,excluded=dict(excluded),seed=SEED,model=MODEL,revision=REV,sampling=engine.SAMPLING,records_sha256=sha(ROOT/'records.jsonl'),old_run=str(OLD),cloud_root=str(ROOT))
 write(ROOT/'manifest.json',manifest)
 for name in ['PROTOCOL.md','experiment.py','remote_run.py','engine.py','verbal_protocol.json']:(ROOT/name).write_bytes((Path('/root/experiment')/name).read_bytes())
 commit();return manifest

def generate(shard,commit):return engine.generate(shard,commit)
def extract(commit):return engine.extract(commit)
def grade(commit):
 assert (ROOT/'prediction_lock.json').exists()
 return engine.grade(commit)

def audit_outcomes(commit):
 import numpy as np
 rr=engine.rows();gg=json.loads((ROOT/'grades.json').read_text());eligible=set(json.loads((ROOT/'eligibility.json').read_text())['eligible_indices']);rng=np.random.default_rng(SEED+91)
 outputs={}
 for shard in range(4):
  for path in (ROOT/f'shard_{shard}').glob('batch_*.jsonl'):
   for output in map(json.loads,path.open()):outputs[output['index']]=output
 selected=[]
 for panel in sorted({r['panel'] for r in rr}):
  for correct in [True,False]:
   candidates=[(g['index'],j) for g in gg if g['index'] in eligible and rr[g['index']]['panel']==panel for j,s in enumerate(g['samples']) if s['correct']==correct]
   if candidates:selected.append((*candidates[int(rng.integers(len(candidates)))],'random_success' if correct else 'random_failure'))
  flagged=[(g['index'],j) for g in gg if g['index'] in eligible and rr[g['index']]['panel']==panel for j,s in enumerate(g['samples']) if s['missing_box'] or not s['parsed']]
  if flagged:selected.append((*flagged[int(rng.integers(len(flagged)))],'format_flag'))
 audit=[]
 for i,j,selection in selected:
  row=rr[i];sample=outputs[i]['samples'][j]
  audit.append(dict(index=i,sample=j,panel=row['panel'],selection=selection,problem=row['problem'],reference=row['gold'],answer=engine.boxed(sample['text']),grade=gg[i]['samples'][j],response_tail=sample['text'][-1400:]))
 write(ROOT/'outcome_audit.json',audit);commit();return audit

def audit_compact(commit):
 from math_verify import parse
 rr=engine.rows();outputs={}
 for shard in range(4):
  for path in (ROOT/f'shard_{shard}').glob('batch_*.jsonl'):
   for output in map(json.loads,path.open()):outputs[output['index']]=output
 audit=json.loads((ROOT/'outcome_audit.json').read_text())
 compact=[{k:v for k,v in row.items() if k!='response_tail'} for row in audit]
 binary=[]
 for row in rr:
  if re.fullmatch(r'\\boxed\{(?:Yes|No|yes|no)\}',row['gold']):
   binary.append(dict(index=row['index'],panel=row['panel'],reference=row['gold'],answers=[engine.boxed(s['text']) for s in outputs[row['index']]['samples']]))
 return dict(sample=compact,binary_references=binary)

def finalize_audit(commit):
 # Preserve the first scoring pass before applying the systematic checker repair.
 archive=ROOT/'pre_audit';archive.mkdir(exist_ok=True)
 for name in ['grades.json','grading.json','grade_flags.json','evaluate.json','outcome_audit.json']:
  if not (archive/name).exists():(archive/name).write_bytes((ROOT/name).read_bytes())
 decisions={'quarantine':[
  {'index':500,'panel':'svamp','reason':'The question says 14 shirts today; the reference treats 14 as minutes. Quarantine inconsistent units rather than change the question or answer.'},
  {'index':1036,'panel':'arc_challenge','reason':'The reference selects scatterplot for detailed values in a single-variable speed range; stem-and-leaf is the appropriate listed option. Quarantine questionable reference.'}],
  'checker_repair':'For a pure Yes/No reference, extract a case-insensitive leading Yes/No from the boxed answer, including text wrappers and an explanation after the decision.',
  'audit_sample_size':len(json.loads((archive/'outcome_audit.json').read_text())),
  'timing':'Post-collection outcome audit. Predictions and original reference-only eligibility remain fixed. Report both audited and original-membership scores.'}
 write(ROOT/'quality_decisions.json',decisions);commit();return decisions

def verification(commit):
 import numpy as np
 rr=engine.rows();gg=json.loads((ROOT/'grades.json').read_text());lock=json.loads((ROOT/'prediction_lock.json').read_text());eligible=json.loads((ROOT/'eligibility.json').read_text())['eligible_indices']
 if (ROOT/'quality_decisions.json').exists():
  excluded={v['index'] for v in json.loads((ROOT/'quality_decisions.json').read_text())['quarantine']};eligible=[i for i in eligible if i not in excluded]
 assert len(rr)==len(gg)==lock['questions']==1060
 assert [g['index'] for g in gg]==list(range(len(rr)))
 assert all(g['n']==4 for g in gg)
 assert len({canon(r['problem']) for r in rr})==len(rr)
 assert sha(ROOT/'predictions.npz')==lock['sha256']
 assert sha(ROOT/'eligibility.json')==lock['eligibility_sha256']
 for name,digest in lock['frozen_models'].items():
  path=Path('/runs/cs467-multilayer-success-20261025-v1/fits/layer24/model.joblib') if name=='historical_mmlu' else OLD/'fits'/name/'model.joblib'
  assert sha(path)==digest
 with np.load(ROOT/'predictions.npz') as values:
  assert len(values.files)==17
  for p in values.values():assert p.shape==(1060,) and np.isfinite(p).all() and (p>=.005-1e-7).all() and (p<=.995+1e-7).all()
 code={}
 for name in ['experiment.py','engine.py','remote_run.py','PROTOCOL.md','verbal_protocol.json']:
  dest=ROOT/'final_source'/name;dest.parent.mkdir(exist_ok=True);dest.write_bytes((Path('/root/experiment')/name).read_bytes());code[name]=sha(dest)
 out=dict(status='passed',generated_questions=len(rr),scored_questions=len(eligible),generated_answers=sum(g['n'] for g in gg),scored_answers=sum(gg[i]['n'] for i in eligible),predictors=17,predictions_sha256=lock['sha256'],grades_sha256=sha(ROOT/'grades.json'),source_sha256=code,cloud_root=str(ROOT))
 write(ROOT/'verification.json',out);commit();return out

def fit_extra(commit):
 import numpy as np,torch,joblib
 from scipy.optimize import minimize
 from scipy.special import expit
 from threadpoolctl import threadpool_limits
 threadpool_limits(6);torch.set_num_threads(6)
 ROOT.mkdir(exist_ok=True)
 if (ROOT/'extra_fit.json').exists():return json.loads((ROOT/'extra_fit.json').read_text())
 rr=list(map(json.loads,(OLD/'records.jsonl').open()));gg=json.loads((OLD/'grades.json').read_text());h=np.load(OLD/'features.npy')[:,0].astype(np.float32)
 y=np.array([g['successes']/g['n'] for g in gg]);role=np.array([r['role'] for r in rr]);group=np.array([r['group'] for r in rr]);train=np.load(OLD/'fits/all_data/train_indices.npy');dev=np.flatnonzero(np.char.startswith(role,'dev'))
 weights=np.zeros(len(dev))
 for g in sorted(set(group[dev])):
  mask=group[dev]==g;mass=.5 if g=='math:geometry' else .5/6;weights[mask]=mass/mask.sum()
 assert abs(weights.sum()-1)<1e-6
 def score(p):return float(np.sum(weights*engine.nll(y[dev],p)))
 mu1=np.average(h[train],axis=0,weights=y[train]);mu0=np.average(h[train],axis=0,weights=1-y[train]);direction=mu1-mu0;direction/=np.linalg.norm(direction);mid=(mu1+mu0)/2
 raw=(h-mid)@direction;mean=float(raw[train].mean());std=float(raw[train].std());z=(raw-mean)/std
 def obj(ab):
  logits=ab[0]+ab[1]*z[dev];err=expit(logits)-y[dev]
  return float(np.sum(weights*(np.logaddexp(0,logits)-y[dev]*logits))),np.array([np.sum(weights*err),np.sum(weights*err*z[dev])])
 result=minimize(obj,[1.,1.],jac=True,bounds=[(-20,20),(0,20)],method='L-BFGS-B');assert result.success,result.message
 np.savez(ROOT/'centroid.npz',direction=direction,mid=mid,mean=mean,std=std,calibration=result.x)
 out={'centroid':dict(development_score=score(expit(result.x[0]+result.x[1]*z[dev])),calibration=result.x.tolist(),reference='https://arxiv.org/html/2509.10625',definition='Raw layer-24 weighted class-centroid difference; probability mapping fit on old development outcomes')}
 scaler=joblib.load(OLD/'fits/all_data/model.joblib')['transform'];x=scaler.transform(h).astype(np.float32)
 xt=torch.tensor(x[train]);yt=torch.tensor(y[train],dtype=torch.float32);xd=torch.tensor(x[dev]);best=None;trials=[]
 for wd in [1e-4,.01,.1]:
  torch.manual_seed(SEED)
  net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],256),torch.nn.ReLU(),torch.nn.Linear(256,1))
  opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=wd);best_run=None;stale=0
  for epoch in range(100):
   net.train();order=torch.randperm(len(train))
   for start in range(0,len(train),128):
    ix=order[start:start+128];opt.zero_grad();logits=net(xt[ix]).squeeze(-1);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,yt[ix]);loss.backward();opt.step()
   net.eval()
   with torch.no_grad():p=torch.sigmoid(net(xd).squeeze(-1)).numpy()
   value=score(p)
   if best_run is None or value<best_run[0]-1e-6:best_run=(value,epoch+1,copy.deepcopy(net.state_dict()));stale=0
   else:stale+=1
   if stale>=10:break
  value,epoch,state=best_run;trials.append(dict(weight_decay=wd,epoch=epoch,development_score=value))
  if best is None or value<best[0]:best=(value,wd,epoch,state)
  print(json.dumps({'mlp_trial':trials[-1]}),flush=True)
 value,wd,epoch,state=best;torch.save(state,ROOT/'mlp.pt');joblib.dump(scaler,ROOT/'mlp_scaler.joblib')
 out['mlp']=dict(development_score=value,weight_decay=wd,epoch=epoch,trials=trials,hidden_units=256,loss='Bernoulli cross entropy on per-question success fractions',reference='https://arxiv.org/html/2602.09924')
 write(ROOT/'extra_fit.json',out);commit();return out

def predict(commit):
 import numpy as np,joblib,torch
 from scipy.special import expit
 from collections import Counter
 if (ROOT/'prediction_lock.json').exists():return json.loads((ROOT/'prediction_lock.json').read_text())
 assert (ROOT/'extra_fit.json').exists()
 rr=engine.rows();h=np.load(ROOT/'features.npy');pred={};checks={}
 lengths=np.array([[np.log1p(r['prompt_tokens']),np.log1p(len(r['problem'])),np.log1p(sum(c.isdigit() for c in r['problem'])),np.log1p(r['problem'].count('\n'))] for r in rr])
 for name in FROZEN:
  path=OLD/'fits'/name/'model.joblib';model=joblib.load(path);feature=model['feature']
  if feature=='tfidf':x=model['transform'].transform([r['problem'] for r in rr])
  else:x=model['transform'].transform(lengths if feature=='length' else h[:,0 if feature=='layer24' else 1].astype(np.float32))
  pred[name]=model['head'].predict_proba(x)[:,1];checks[name]=sha(path)
 historical=Path('/runs/cs467-multilayer-success-20261025-v1/fits/layer24/model.joblib');model=joblib.load(historical)
 pred['historical_mmlu']=model['head'].predict_proba(model['scaler'].transform(h[:,0].astype(np.float32)))[:,1];checks['historical_mmlu']=sha(historical)
 oldfit=json.loads((OLD/'fit.json').read_text());rate=oldfit['constant_all_data']['train_success'];pred['constant']=np.full(len(rr),rate)
 with np.load(ROOT/'centroid.npz') as c:
  z=((h[:,0].astype(np.float32)-c['mid'])@c['direction']-c['mean'])/c['std'];pred['centroid']=expit(c['calibration'][0]+c['calibration'][1]*z)
 torch.set_num_threads(6);model=torch.nn.Sequential(torch.nn.Linear(h.shape[-1],256),torch.nn.ReLU(),torch.nn.Linear(256,1));model.load_state_dict(torch.load(ROOT/'mlp.pt',weights_only=True));model.eval()
 scaler=joblib.load(ROOT/'mlp_scaler.joblib')
 with torch.no_grad():pred['mlp']=torch.sigmoid(model(torch.tensor(scaler.transform(h[:,0].astype(np.float32)),dtype=torch.float32)).squeeze(-1)).numpy()
 confidence={}
 for shard in range(4):
  for r in map(json.loads,(ROOT/f'confidence_{shard}.jsonl').open()):confidence[r['index']]=r['probability']
 assert len(confidence)==len(rr)
 raw=np.array([rate if confidence[i] is None else confidence[i] for i in range(len(rr))]);pred['verbal']=np.clip(raw,.005,.995)
 pred={k:np.clip(v,.005,.995) for k,v in pred.items()}
 assert all(len(p)==len(rr) and np.isfinite(p).all() for p in pred.values())
 np.savez(ROOT/'predictions.npz',**pred)
 lock=dict(eligibility_sha256=sha(ROOT/'eligibility.json'),probability_bounds=[.005,.995],questions=len(rr),methods=list(pred),sha256=sha(ROOT/'predictions.npz'),frozen_models=checks,extra_fit=json.loads((ROOT/'extra_fit.json').read_text()),verbal=dict(missing=sum(v is None for v in confidence.values()),distribution=dict(Counter(str(v) for v in confidence.values()))),source_training_data_sha256=sha(OLD/'grades.json'))
 write(ROOT/'prediction_lock.json',lock);commit();return lock

def evaluate_official(commit):return evaluate(commit,audited=False)

def evaluate(commit,audited=True):
 import numpy as np
 rr=engine.rows();gg=json.loads((ROOT/'grades.json').read_text());lock=json.loads((ROOT/'prediction_lock.json').read_text());assert sha(ROOT/'predictions.npz')==lock['sha256']
 eligibility=json.loads((ROOT/'eligibility.json').read_text());assert sha(ROOT/'eligibility.json')==lock['eligibility_sha256']
 quality_decisions=json.loads((ROOT/'quality_decisions.json').read_text()) if (ROOT/'quality_decisions.json').exists() else {}
 if audited and quality_decisions:
  quarantine={v['index'] for v in quality_decisions['quarantine']};eligibility['eligible_indices']=[i for i in eligibility['eligible_indices'] if i not in quarantine];eligibility['post_collection_quarantine']=quality_decisions['quarantine']
  from collections import Counter
  eligibility['panels']=dict(Counter(rr[i]['panel'] for i in eligibility['eligible_indices']));eligibility['membership_stage']='Original reference eligibility plus post-collection quality audit'
 keep=np.array(eligibility['eligible_indices']);y=np.array([g['successes']/g['n'] for g in gg])[keep];groups=np.array([r['panel'] for r in rr])[keep];names=sorted(set(groups));pred={k:v[keep] for k,v in dict(np.load(ROOT/'predictions.npz')).items()};metrics={}
 external=['svamp','asdiv','aime','deepmath','arc_challenge'];familiar=['gsm8k_fresh','math_familiar','math_counting','math_geometry']
 from math import comb
 empirical={k:np.array([1-(comb(gg[i]['n']-gg[i]['successes'],k) if gg[i]['n']-gg[i]['successes']>=k else 0)/comb(gg[i]['n'],k) for i in keep]) for k in [1,2,4]}
 for name,p in pred.items():
  per={g:engine.metrics(y[groups==g],p[groups==g],groups[groups==g]) for g in names}
  for g in names:
   select=groups==g
   per[g]['benchmark_forecast']={str(k):{'predicted':float(np.mean(1-(1-p[select])**k)),'observed':float(empirical[k][select].mean()),'signed_error':float(np.mean(1-(1-p[select])**k)-empirical[k][select].mean())} for k in [1,2,4]}
  means={label:{metric:float(np.mean([per[g][metric] for g in panels])) for metric in ['nll','brier']} for label,panels in [('equal_panel',names),('external_sources',external),('same_sources',familiar)]}
  formats={}
  for kind,is_binary in [('binary',True),('expression',False)]:
   select=np.array([rr[i]['panel']=='deepmath' and bool(re.fullmatch(r'\\boxed\{(?:yes|no)\}',rr[i]['gold'],flags=re.I))==is_binary for i in keep])
   if select.any():formats[kind]=engine.metrics(y[select],p[select],groups[select])
  metrics[name]=dict(panels=per,averages=means,pooled=engine.metrics(y,p,groups),deepmath_answer_formats=formats)
 comparisons={};rng=np.random.default_rng(SEED+70)
 pairs=[('mixed','word_problems'),('mixed','easy_math'),('breadth_budget','repeats_budget'),('all_data','historical_mmlu'),('all_data','all_data_final'),('all_data','all_data_length'),('all_data','all_data_tfidf'),('all_data','centroid'),('all_data','mlp'),('breadth_budget','all_data'),('all_data','verbal')]
 for a,b in pairs:
  delta=engine.nll(y,pred[a])-engine.nll(y,pred[b]);per={};boot={}
  for g in names:
   d=delta[groups==g];v=np.array([rng.choice(d,len(d)).mean() for _ in range(2000)]);boot[g]=v
   per[g]=dict(difference=float(d.mean()),ci95=np.quantile(v,[.025,.975]).tolist())
  for label,panels in [('equal_panel',names),('external_sources',external),('same_sources',familiar)]:
   v=np.mean([boot[g] for g in panels],axis=0);per[label]=dict(difference=float(np.mean([per[g]['difference'] for g in panels])),ci95=np.quantile(v,[.025,.975]).tolist())
  comparisons[a+'_minus_'+b]=per
 counts={g:{str(k):sum(gg[i]['successes']==k for i in keep if rr[i]['panel']==g) for k in range(5)} for g in names}
 quality=json.loads((ROOT/'grading.json').read_text());out=dict(eligibility=eligibility,metrics=metrics,comparisons=comparisons,manifest=json.loads((ROOT/'manifest.json').read_text()),prediction_lock=lock,grading=quality,grades_sha256=sha(ROOT/'grades.json'),quality_decisions=quality_decisions,success_count_histograms=counts,audited_membership=audited)
 write(ROOT/('evaluate.json' if audited else 'evaluate_official.json'),out);commit();return out

def audit_manifest(commit):
 import numpy as np
 from math_verify import parse
 rr=engine.rows();rng=np.random.default_rng(SEED+23);sample=[]
 for panel in sorted(set(r['panel'] for r in rr)):
  pool=[r for r in rr if r['panel']==panel]
  for k in rng.choice(len(pool),2,replace=False):
   r=pool[k];sample.append(dict(index=r['index'],panel=panel,problem=r['problem'],reference_original=r['reference_original'],reference=r['gold'],parsed_reference=str(parse(r['gold']))))
 write(ROOT/'manifest_audit.json',sample);commit();return sample

def eligibility(commit):
 from math_verify import parse
 from collections import Counter
 rr=engine.rows();excluded=[];kept=[]
 for r in rr:
  reason=None
  if r['source']=='deepmath':
   parsed=parse(r['gold'])
   if not any(not isinstance(v,str) for v in parsed):reason='Reference has only a text fallback, with no machine-checkable mathematical expression'
   elif re.match(r'^\s*(?:prove\b|show\s+that\b|demonstrate\s+that\b)',r['problem'],re.I):reason='Proof request; evaluation targets final-answer mathematical equivalence'
  if reason:excluded.append(dict(index=r['index'],panel=r['panel'],reason=reason,reference=r['reference_original']))
  else:kept.append(r['index'])
 result=dict(eligible_indices=kept,excluded=excluded,panels=dict(Counter(rr[i]['panel'] for i in kept)),timing='Reference-only audit before reading any generated correctness outcomes')
 write(ROOT/'eligibility.json',result);commit();return dict(scored_questions=len(kept),panels=result['panels'],excluded=excluded)
