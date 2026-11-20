"""Bounded Qwen3 generation and frozen-state extraction on one H100."""
import hashlib
import json
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parent
app=modal.App('cs467-qwen3-future-pilot')
cache=modal.Volume.from_name('cs467-self-success-cache',create_if_missing=True)
base=(modal.Image.debian_slim(python_version='3.11')
 .pip_install('torch==2.6.0','transformers==4.51.3','numpy==2.2.6','safetensors==0.5.3','accelerate==1.6.0','huggingface-hub==0.30.2')
 .env({'HF_HOME':'/cache/hf','HF_HUB_DISABLE_XET':'1','TOKENIZERS_PARALLELISM':'false'}))
generation=(base.pip_install('vllm==0.8.5','numpy==1.26.4')
 .env({'VLLM_USE_V1':'0','VLLM_WORKER_MULTIPROC_METHOD':'spawn','DO_NOT_TRACK':'1'}))

@app.function(image=base,cpu=4,memory=8192,timeout=1800,retries=0,volumes={'/cache':cache})
def prefetch(spec:dict):
    import time
    from huggingface_hub import snapshot_download
    start=time.monotonic()
    path=snapshot_download(spec['id'],revision=spec['revision'],allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.model','*.tiktoken'],max_workers=8)
    cache.commit()
    return {'path':path,'seconds':time.monotonic()-start,'scope':'CPU only model download'}

@app.cls(image=generation,gpu='H100',cpu=8,memory=49152,timeout=1800,retries=0,max_containers=1,scaledown_window=30,volumes={'/cache':cache})
class Solver:
    @modal.enter()
    def setup(self):
        import time,torch,vllm
        from vllm import LLM
        self.spec={'id':'Qwen/Qwen3-8B','revision':'b968826d9c46dd6066d109eabc6255188de91218'}
        t=time.monotonic()
        self.llm=LLM(model=self.spec['id'],revision=self.spec['revision'],tokenizer_revision=self.spec['revision'],dtype='bfloat16',max_model_len=18432,gpu_memory_utilization=.88,max_num_seqs=96,max_num_batched_tokens=8192,enable_chunked_prefill=True,enforce_eager=False,seed=4673021,generation_config='vllm',enable_prefix_caching=False)
        self.startup_seconds=time.monotonic()-t
        self.runtime={'torch':str(torch.__version__),'vllm':str(vllm.__version__),'gpu':torch.cuda.get_device_name(),'enforce_eager':False,'max_num_seqs':96,'max_num_batched_tokens':8192,'enable_chunked_prefill':True}

    @modal.method()
    def generate(self,rows:list,run_id:str,key:str,sampling:dict,seed:int):
        import time
        from vllm import SamplingParams
        root=Path('/cache/results')/run_id;root.mkdir(parents=True,exist_ok=True)
        fingerprint=hashlib.sha256(json.dumps({'rows':rows,'sampling':sampling,'seed':seed},sort_keys=True).encode()).hexdigest()
        dest=root/f'{key}.json';outpath=root/f'{key}.jsonl'
        if dest.exists():
            result=json.loads(dest.read_text());assert result['fingerprint']==fingerprint;return result
        tokenizer=self.llm.get_tokenizer()
        inputs=[{'prompt_token_ids':tokenizer.encode(r['prompt'],add_special_tokens=False)} for r in rows]
        assert all(len(x['prompt_token_ids'])<=768 for x in inputs)
        params=[SamplingParams(n=r['samples'],seed=seed+1009*r['index'],**sampling) for r in rows]
        t=time.monotonic();outputs=self.llm.generate(inputs,params,use_tqdm=False);elapsed=time.monotonic()-t
        result_rows=[]
        for r,inp,out in zip(rows,inputs,outputs):
            result_rows.append({'index':r['index'],'prompt_token_ids':inp['prompt_token_ids'],'samples':[{'text':s.text,'token_ids':list(s.token_ids),'output_tokens':len(s.token_ids),'finish_reason':s.finish_reason,'stop_reason':s.stop_reason} for s in out.outputs]})
        outpath.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result_rows))
        result={'key':key,'questions':len(rows),'samples':sum(len(r['samples']) for r in result_rows),'output_tokens':sum(s['output_tokens'] for r in result_rows for s in r['samples']),'generation_seconds':elapsed,'startup_seconds':self.startup_seconds,'model':self.spec,'sampling':sampling,'seed':seed,'fingerprint':fingerprint,'runtime':self.runtime,'reference_answers_received':False,'sha256':hashlib.sha256(outpath.read_bytes()).hexdigest()}
        dest.write_text(json.dumps(result,indent=2));cache.commit();print(json.dumps(result),flush=True);return result

def download(run_id,key,folder='rollouts'):
    dest=ROOT/folder;dest.mkdir(exist_ok=True)
    # Metadata is the local completion marker: publish it only after the data.
    for suffix in ['.jsonl','.json']:
        temporary=dest/(key+suffix+'.partial')
        with temporary.open('wb') as f:
            for chunk in cache.read_file(f'results/{run_id}/{key}{suffix}'):f.write(chunk)
        temporary.replace(dest/(key+suffix))

@app.local_entrypoint()
def main(stage:str='scout'):
    p=json.loads((ROOT/('scout_protocol.json' if stage in ['prefetch','scout'] else 'protocol.json')).read_text())
    if stage=='prefetch':print(json.dumps(prefetch.remote(p['model']),indent=2));return
    if stage=='test':assert (ROOT/'LOCK.json').exists(),'Lock student/model choices before test generation.'
    source='scout_prompts.jsonl' if stage=='scout' else 'prompts.jsonl'
    rows=list(map(json.loads,(ROOT/source).read_text().splitlines()))
    splits=['scout'] if stage=='scout' else ['train','validation'] if stage=='fit' else ['test']
    solver=Solver()
    for split in splits:
        subset=[r for r in rows if r['split']==split]
        chunk_size=16 if stage=='scout' else (64 if split in ['train','test'] else 32)
        for offset in range(0,len(subset),chunk_size):
            key=f'{split}_{offset:04d}'
            if (ROOT/'rollouts'/f'{key}.json').exists():print('Local cache',key,flush=True);continue
            try:meta=json.loads(b''.join(cache.read_file(f"results/{p['run_id']}/{key}.json")))
            except FileNotFoundError:meta=solver.generate.remote(subset[offset:offset+chunk_size],p['run_id'],key,p['sampling'],p['seed'])
            download(p['run_id'],key);print(json.dumps({'completed':key,'output_tokens':meta['output_tokens'],'seconds':meta['generation_seconds']}),flush=True)
