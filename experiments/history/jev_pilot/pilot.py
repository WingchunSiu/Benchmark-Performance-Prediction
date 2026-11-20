"""Bounded Jev exploration. Public/synthetic data only; never persist credentials.
python3 pilot.py prepare | smoke | run | analyze
run resumes completed requests; maximum 65 unique calls, no automatic retries.
"""
import json, os, random, math, time, sys, urllib.request, urllib.parse, urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
SEED=467
DATASET='CoffeeGitta/difficulty-gsm8k-generations'
CONFIG='Qwen--Qwen2.5-Math-1.5B-Instruct'
def save(name,x): (ROOT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2))
def read(name): return json.loads((ROOT/name).read_text())
def row(split,offset,length=1):
 q=urllib.parse.urlencode(dict(dataset=DATASET,config=CONFIG,split=split,offset=offset,length=length))
 return [v['row'] for v in json.load(urllib.request.urlopen('https://datasets-server.huggingface.co/rows?'+q,timeout=60))['rows']]
def prepare():
 rng=random.Random(SEED); jobs=[]
 def choice(id,group,state,options,gold,**extra):
  items=list(options.items());rng.shuffle(items)
  jobs.append(dict(id=id,group=group,gold=gold,**extra,body=dict(model='jev-latest',state=state,questions={'decision':dict(type='choice',instructions='Select the best option for the stated objective using the supplied evidence.',criteria=dict(items))})))
 cases=[
 ('Explain database indexes.', 'A short analogy with no code.', 'A precise explanation with runnable SQL.', 'For an explanation of caching, I selected a short everyday analogy over code.', 'For an explanation of caching, I selected runnable code over an everyday analogy.'),
 ('Suggest a backup workflow.', 'A local offline drive with manual backups.', 'An automated cloud backup service.', 'When choosing notes software, I preferred offline files to cloud sync.', 'When choosing notes software, I preferred automatic cloud sync to local files.'),
 ('Choose a weekend activity.', 'A quiet independent museum visit.', 'A group cooking workshop.', 'For my birthday I chose reading alone rather than a group party.', 'For my birthday I chose a group party rather than reading alone.'),
 ('Choose a laptop.', 'A heavy workstation with maximum performance.', 'A light laptop with moderate performance.', 'For a camera I chose better image quality despite extra weight.', 'For a camera I chose portability despite reduced image quality.'),
 ('Suggest dinner.', 'An unfamiliar experimental cuisine.', 'A familiar traditional meal.', 'On vacation I chose exploring unfamiliar places over returning to favorites.', 'On vacation I chose returning to favorites over unfamiliar places.'),
 ('Give feedback on my draft.', 'Direct criticism immediately, followed by fixes.', 'Start gently with strengths, then suggest fixes.', 'For code review I liked blunt criticism without a positive preamble.', 'For code review I liked a reassuring introduction before criticism.'),
 ('Choose a programming tutorial.', 'Build a working example first, explain theory afterward.', 'Explain the principles first, then build an example.', 'When learning statistics I selected exercises before formal definitions.', 'When learning statistics I selected formal definitions before exercises.'),
 ('Recommend a desk chair.', 'An inexpensive adequate chair.', 'An expensive durable chair.', 'For shoes I chose lowest initial cost over durability.', 'For shoes I chose durability over lowest initial cost.')]
 for i,(query,a,b,ha,hb) in enumerate(cases):
  for arm,h in [('none',[]),('a',[ha]),('b',[hb])]:
   choice(f'pref_{i}_{arm}','preference',dict(objective='Predict which option this user would prefer. Both options are valid. Infer preferences from previous choices if available.',query=query,history=h),{'a':a,'b':b},arm if arm!='none' else None,case=i,arm=arm)
 # Exact one-step information gain; all questions have equal cost and deterministic answers.
 for i in range(8):
  n=8; weights=([1]*8 if i<4 else [7,1,1,1,1,1,1,1]);rng.shuffle(weights)
  objects=[]
  for j in range(n): objects.append(dict(id=f'item{j}',prior_weight=weights[j],red=(j<4),metal=(j in [0,1]),portable=(j in [0,2,4]),expensive=(j==0)))
  rng.shuffle(objects); total=sum(weights)
  gain={k: -(p*math.log2(p)+(1-p)*math.log2(1-p)) for k in ['red','metal','portable','expensive'] for p in [sum(o['prior_weight'] for o in objects if o[k])/total]}
  gold=max(gain,key=gain.get)
  choice(f'active_{i}','active',dict(objective='Identify a hidden item. Ask ONE yes/no question maximizing expected information gain (entropy reduction). Each item has probability proportional to prior_weight. Answers are truthful. All questions cost the same.',items=objects),{k:f'Is the hidden item {k}?' for k in gain},gold,gains=gain)
 # Draw test indices without inspecting labels, training first 100 is only a pilot calibration pool.
 indices=rng.sample(range(1319),16)
 with ThreadPoolExecutor(max_workers=6) as ex: test=list(ex.map(lambda idx:row('test',idx)[0],indices))
 train=row('train',0,100)
 save('public_data.json',dict(dataset=DATASET,config=CONFIG,test_indices=indices,train=train,test=test))
 assert not ({r['problem_id'] for r in train}&{r['problem_id'] for r in test})
 prior=sum(r['success_rate'] for r in train)/len(train)
 demos=rng.sample(train,8)
 for i,r in enumerate(test):
  for arm in ['zero','examples']:
   state=dict(target_model=r['model_name'],temperature=r['temperature'],max_new_tokens=r['max_len'],target_formatted_prompt=r['formatted_prompt'],objective='Predict the probability that ONE fresh independent sampled response from the specified target model will have a correct final answer. This is about that model, not your own ability. Do not assume that solvable implies it will solve it.')
   if arm=='examples': state.update(training_base_success_rate=prior,observed_training_examples=[dict(problem=d['problem'],correct=sum(s['score'] for s in d['generated_solutions']),samples=d['k']) for d in demos])
   jobs.append(dict(id=f'forecast_{i}_{arm}',group='forecast',arm=arm,case=i,labels=[s['score'] for s in r['generated_solutions']],body=dict(model='jev-latest',state=state,questions={'success':dict(type='noul',instructions='Will the target model produce the correct final answer on one sampled attempt at target_formatted_prompt under the stated settings?',criteria={'true':'The sampled target-model answer is correct.','false':'The sampled target-model answer is incorrect.'})})))
 assert len(jobs)==64
 assert max(len(json.dumps(j['body']).encode()) for j in jobs)<24000
 save('manifest.json',dict(seed=SEED,prior=prior,jobs=jobs,limitations=['Synthetic preferences encode intended policy, not actual human labels.','Active query labels are exact on synthetic tables; ordinary code can solve these tables.','Forecast: 16 random test questions, five outcomes each; not enough for statistical conclusions.','Training calibration pool is first 100 rows, not a representative random sample.','No target test answer or outcome is included in Jev requests.','Jev zero/few-shot behavior does not validate student fine-tuning.']))
 print('Prepared 64 requests; test indices',indices,'training prior',prior)
def credentials():
 env={}
 for line in Path('/Users/michaelx/research/soco/.env').read_text().splitlines():
  if '=' in line and not line.lstrip().startswith('#'):
   k,v=line.split('=',1)
   if k.strip() in ['TYPESAFE_API_KEY','JEV_MODEL']: env[k.strip()]=v.strip().strip('\"\'')
 if not env.get('TYPESAFE_API_KEY'): raise RuntimeError('Required credential unavailable')
 return env
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs): return None
def call(job):
 env=credentials();body=job['body'].copy();body['model']=env.get('JEV_MODEL') or 'jev-latest'
 start=time.monotonic();record=dict(id=job['id'],request=body,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
 try:
  request=urllib.request.Request('https://api.typesafe.ai/v1/systemone',data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+env['TYPESAFE_API_KEY'],'Content-Type':'application/json'})
  with urllib.request.build_opener(NoRedirect).open(request,timeout=45) as response: record['response']=json.load(response)
 except urllib.error.HTTPError as e: record['error']=f'HTTP {e.code}'
 except Exception as e: record['error']=type(e).__name__
 record['seconds']=time.monotonic()-start
 with (ROOT/'responses.jsonl').open('a') as f: f.write(json.dumps(record,ensure_ascii=False)+'\n')
 if 'error' in record: raise RuntimeError(record['error'])
 print(job['id'],round(record['seconds'],2),record['response'].get('answers'),flush=True)
def run(smoke=False):
 done=[json.loads(l) for l in (ROOT/'responses.jsonl').read_text().splitlines()] if (ROOT/'responses.jsonl').exists() else []
 if any('error' in r for r in done): raise RuntimeError('Previous error recorded; investigate manually before continuing.')
 jobs=[dict(id='smoke',body=dict(model='jev-latest',state='Two plus two equals four.',questions={'success':dict(type='noul',instructions='Is the statement correct?',criteria={'true':'Correct','false':'Incorrect'})}))] if smoke else read('manifest.json')['jobs']
 for job in jobs:
  if job['id'] in {d['id'] for d in done}: continue
  if len(done)>=65: raise RuntimeError('Hard 65-request limit reached')
  call(job);done.append({'id':job['id']})
def analyze():
 manifest=read('manifest.json');rows={r['id']:r for r in map(json.loads,(ROOT/'responses.jsonl').read_text().splitlines())};out={}
 def answer(j,key): return rows[j['id']]['response']['answers'][key]
 for group in ['preference','active']:
  js=[j for j in manifest['jobs'] if j['group']==group and j['id'] in rows and j['gold'] is not None]
  results=[]
  for j in js:
   a=answer(j,'decision'); pred=a.get('choice') or max(a['probabilities'],key=a['probabilities'].get)
   correct=(pred==j['gold']) if group!='active' else abs(j['gains'][pred]-max(j['gains'].values()))<1e-9
   results.append(dict(id=j['id'],prediction=pred,gold=j['gold'],correct=correct))
  out[group]=dict(correct=sum(r['correct'] for r in results),n=len(results),results=results)
 for arm in ['zero','examples','prior']:
  js=[j for j in manifest['jobs'] if j['group']=='forecast' and j['arm']==('zero' if arm=='prior' else arm) and j['id'] in rows]
  results=[]
  for j in js:
   p=manifest['prior'] if arm=='prior' else answer(j,'success')['noul'];ys=j['labels'];q=sum(ys)/len(ys)
   results.append(dict(id=j['id'],p=p,observed=q,brier=sum((p-y)**2 for y in ys)/len(ys),rate_squared_error=(p-q)**2))
  if results: out['forecast_'+arm]=dict(n=len(results),brier=sum(r['brier'] for r in results)/len(results),rate_mse=sum(r['rate_squared_error'] for r in results)/len(results),mean_prediction=sum(r['p'] for r in results)/len(results),observed_success=sum(r['observed'] for r in results)/len(results),results=results)
 out['api']=dict(requests=len(rows),seconds=sum(r['seconds'] for r in rows.values()),models=list({r.get('response',{}).get('model','unknown') for r in rows.values()}),usage=[r.get('response',{}).get('usage') for r in rows.values()])
 save('analysis.json',out);print(json.dumps({k:{a:b for a,b in v.items() if a not in ['results','usage']} for k,v in out.items()},indent=2))
if __name__=='__main__':
 {'prepare':prepare,'smoke':lambda:run(True),'run':run,'analyze':analyze}[sys.argv[1]]()
