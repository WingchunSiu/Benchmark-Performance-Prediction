"""Bounded generation pilot. Raw questions/answers and weights stay on Modal."""
import json
from pathlib import Path
import modal
LOCAL=Path(__file__).resolve().parent
app=modal.App('cs467-balanced-math-pilot-long-20261027')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
cache=modal.Volume.from_name('cs467-self-success-cache')
base=(modal.Image.debian_slim(python_version='3.11')
 .pip_install('torch==2.6.0','transformers==4.51.3','numpy==2.2.6','safetensors==0.5.3','accelerate==1.6.0','huggingface-hub==0.30.2')
 .env({'HF_HOME':'/cache/hf','HF_HUB_DISABLE_XET':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'6','MKL_NUM_THREADS':'6'}))
cpu=base.pip_install('pandas==2.2.3','pyarrow==19.0.1','math-verify[antlr4_13_2]==0.8.0')
gpu=(base.pip_install('vllm==0.8.5','numpy==1.26.4','fastapi==0.115.12','starlette==0.46.2')
 .env({'VLLM_USE_V1':'0','VLLM_WORKER_MULTIPROC_METHOD':'spawn','DO_NOT_TRACK':'1'}))
ROOT='/runs/cs467-balanced-math-20261027-v2'
MODEL='Qwen/Qwen3-8B';REV='b968826d9c46dd6066d109eabc6255188de91218'
SEED=4671027
@app.function(image=cpu,cpu=2,memory=8192,timeout=900,volumes={'/runs':data,'/cache':cache})
def prepare():
 import hashlib,re
 import numpy as np,pandas as pd
 from huggingface_hub import hf_hub_download
 from transformers import AutoTokenizer
 from math_verify import parse
 data.reload();root=Path(ROOT);root.mkdir(exist_ok=True)
 if (root/'manifest.json').exists():return json.loads((root/'manifest.json').read_text())
 rng=np.random.default_rng(SEED);rows=[]
 sources={'gsm8k':('openai/gsm8k','740312add88f781978c0658806c59bc2815b9866'),'math':('EleutherAI/hendrycks_math','21a5633873b6a120296cce3e2df9d5550074f4a3')}
 def read(source,file):
  repo,rev=sources[source];return pd.read_parquet(hf_hub_download(repo,file,repo_type='dataset',revision=rev,cache_dir=str(root/'source_cache')))
 gsm=read('gsm8k','main/train-00000-of-00001.parquet')
 for i in rng.choice(len(gsm),24,replace=False):
  r=gsm.iloc[i];gold=r['answer'].split('####')[-1].strip()
  rows.append({'source':'gsm8k','source_row':int(i),'level':'unrated','problem':r['question'],'gold':'$'+gold+'$'})
 pool=[]
 for topic in ['algebra','counting_and_probability','geometry','intermediate_algebra','number_theory','prealgebra','precalculus']:
  df=read('math',topic+'/train-00000-of-00001.parquet')
  for i,r in df.iterrows():pool.append({'source':'math','topic':topic,'source_row':int(i),'level':r['level'],'problem':r['problem'],'gold':r['solution']})
 # Source difficulty labels are independent of our measured outcomes.
 for level in [1,2,4,5]:
  group=[r for r in pool if r['level']==f'Level {level}']
  rows.extend(group[int(i)] for i in rng.choice(len(group),6,replace=False))
 tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
 seen=set()
 for i,r in enumerate(rows):
  key=re.sub(r'\s+',' ',r['problem']).strip();h=hashlib.sha256(key.encode()).hexdigest();assert h not in seen;seen.add(h)
  r.update(index=i,question_hash=h,split='pilot_only')
  r['prompt']=tok.apply_chat_template([{'role':'user','content':r['problem']+'\n\nSolve the problem. Put your final answer in \\boxed{...}.'}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
  assert len(tok.encode(r['prompt'],add_special_tokens=False))<2048
  assert parse(r['gold']),('gold parse failure',i)
 (root/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
 manifest={'questions':48,'samples_per_question':4,'sources':sources,'seed':SEED,'model':MODEL,'revision':REV,'thinking':False,'sampling':{'temperature':.7,'top_p':.8,'top_k':20,'min_p':0.,'max_tokens':8192},'records_sha256':hashlib.sha256((root/'records.jsonl').read_bytes()).hexdigest(),'purpose':'Development-only collection/checker pilot, excluded from future benchmark; no predictor training or final evaluation','cloud_root':ROOT}
 (root/'manifest.json').write_text(json.dumps(manifest,indent=2));data.commit();cache.commit();return manifest
@app.function(image=gpu,gpu='H100',cpu=8,memory=49152,timeout=1800,retries=0,max_containers=1,scaledown_window=5,volumes={'/runs':data,'/cache':cache})
def generate():
 import time,hashlib
 from vllm import LLM,SamplingParams
 data.reload();root=Path(ROOT)
 if (root/'generation.json').exists():return json.loads((root/'generation.json').read_text())
 rows=[json.loads(s) for s in (root/'records.jsonl').open()];manifest=json.loads((root/'manifest.json').read_text())
 llm=LLM(model=MODEL,revision=REV,tokenizer_revision=REV,dtype='bfloat16',max_model_len=10240,gpu_memory_utilization=.85,max_num_seqs=32,max_num_batched_tokens=8192,enable_chunked_prefill=True,enforce_eager=True,seed=SEED,generation_config='vllm',enable_prefix_caching=False)
 tok=llm.get_tokenizer();start=time.monotonic()
 outputs=llm.generate([{'prompt_token_ids':tok.encode(r['prompt'],add_special_tokens=False)} for r in rows],[SamplingParams(n=4,seed=SEED+1009*r['index'],**manifest['sampling']) for r in rows],use_tqdm=False)
 result=[{'index':r['index'],'samples':[{'text':s.text,'tokens':len(s.token_ids),'finish_reason':s.finish_reason} for s in o.outputs]} for r,o in zip(rows,outputs)]
 (root/'rollouts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result))
 meta={'questions':len(rows),'answers':sum(len(r['samples']) for r in result),'seconds':time.monotonic()-start,'tokens':sum(s['tokens'] for r in result for s in r['samples']),'sha256':hashlib.sha256((root/'rollouts.jsonl').read_bytes()).hexdigest()}
 (root/'generation.json').write_text(json.dumps(meta,indent=2));data.commit();cache.commit();return meta
@app.function(image=cpu,cpu=2,memory=8192,timeout=900,volumes={'/runs':data})
def grade():
 from math_verify import parse,verify
 from collections import defaultdict
 data.reload();root=Path(ROOT);rows={r['index']:r for r in map(json.loads,(root/'records.jsonl').open())};rollouts=list(map(json.loads,(root/'rollouts.jsonl').open()))
 groups=defaultdict(list);details=[]
 for r in rollouts:
  row=rows[r['index']];gold=parse(row['gold']);out=[]
  for s in r['samples']:
   text=s['text']; start=text.rfind('\\boxed{'); final=''
   if start>=0:
    depth=1; j=start+7
    while j<len(text) and depth:
     if text[j]=='{':depth+=1
     elif text[j]=='}':depth-=1
     j+=1
    if depth==0:final=text[start:j]
   pred=parse(final) if final else [];correct=bool(verify(gold,pred)) if pred else False
   item={'correct':correct,'parsed':bool(pred),'boxed':'\\boxed' in s['text'],'truncated':s['finish_reason']=='length','tokens':s['tokens']};out.append(item)
   groups[row['source']].append(item);groups[row['source']+':'+row['level']].append(item)
  details.append({'index':r['index'],'successes':sum(s['correct'] for s in out),'samples':out})
 def agg(g):return {'answers':len(g),'correct':sum(s['correct'] for s in g),'success_rate':sum(s['correct'] for s in g)/len(g),'unparsed':sum(not s['parsed'] for s in g),'missing_box':sum(not s['boxed'] for s in g),'truncated':sum(s['truncated'] for s in g)}
 summary={'groups':{k:agg(g) for k,g in groups.items()},'mixed_outcome_questions':sum(0<r['successes']<4 for r in details),'questions':len(details),'checker':'math-verify 0.8.0 on last complete boxed final answer only; missing final answer is failure; manual review required','scope':'Pilot only; source levels are not claims of measured model difficulty'}
 (root/'grades.json').write_text(json.dumps(details,indent=2));(root/'summary.json').write_text(json.dumps(summary,indent=2));data.commit();return summary
@app.local_entrypoint()
def main(stage:str='all'):
 if stage=='grade':
  r=grade.remote();(LOCAL/'long_summary.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2));return
 for name,fn in [('manifest',prepare),('generation',generate),('summary',grade)]:
  r=fn.remote();(LOCAL/('long_'+name+'.json')).write_text(json.dumps(r,indent=2));print(json.dumps({name:r},indent=2))
