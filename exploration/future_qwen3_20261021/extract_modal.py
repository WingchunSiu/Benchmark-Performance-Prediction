"""Read only cached token IDs, never reference answers or correctness labels."""
import json
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parent
app=modal.App('cs467-qwen3-future-features')
cache=modal.Volume.from_name('cs467-self-success-cache',create_if_missing=True)
base=(modal.Image.debian_slim(python_version='3.11')
 .pip_install('torch==2.6.0','transformers==4.51.3','numpy==2.2.6','safetensors==0.5.3','accelerate==1.6.0','huggingface-hub==0.30.2')
 .env({'HF_HOME':'/cache/hf','HF_HUB_DISABLE_XET':'1','TOKENIZERS_PARALLELISM':'false'}))

@app.function(image=base,gpu='H100',cpu=8,memory=49152,timeout=1800,retries=0,max_containers=1,volumes={'/cache':cache})
def extract(run_id:str,keys:list,spec:dict,tag:str,layers:list):
    import hashlib,time
    import numpy as np
    import torch
    from transformers import AutoModel,AutoTokenizer
    root=Path('/cache/results')/run_id;dest=root/f'features_{tag}.npz';metapath=root/f'features_{tag}.json'
    hashes={key:hashlib.sha256((root/f'{key}.jsonl').read_bytes()).hexdigest() for key in keys}
    if dest.exists():
        meta=json.loads(metapath.read_text());assert meta['source_hashes']==hashes and meta['layers']==layers;return meta
    torch.set_num_threads(4);started=time.monotonic()
    model=AutoModel.from_pretrained(spec['id'],revision=spec['revision'],torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    tokenizer=AutoTokenizer.from_pretrained(spec['id'],revision=spec['revision'])
    raw=[r for key in keys for r in map(json.loads,(root/f'{key}.jsonl').read_text().splitlines())]
    pre_ids=[];pre={layer:[] for layer in layers};post_ids=[];post={layer:[] for layer in layers}
    captured={}
    def hook_for(layer):
        def hook(module,args,output):
            h=output[0] if isinstance(output,tuple) else output
            captured[layer]=h[:,-1].float().cpu().numpy().astype(np.float16)
        return hook
    handles=[model.layers[layer-1].register_forward_hook(hook_for(layer)) for layer in layers]
    pad=tokenizer.pad_token_id or tokenizer.eos_token_id
    def forward(sequences):
        width=max(map(len,sequences));x=torch.full((len(sequences),width),pad,device='cuda',dtype=torch.long);mask=torch.zeros_like(x)
        for j,tokens in enumerate(sequences):x[j,-len(tokens):]=torch.tensor(tokens,device='cuda');mask[j,-len(tokens):]=1
        positions=(mask.cumsum(-1)-1).clamp_min(0)
        with torch.inference_mode():model(input_ids=x,attention_mask=mask,position_ids=positions,use_cache=False,return_dict=True)
    torch.cuda.synchronize();prefill_start=time.monotonic()
    for off in range(0,len(raw),16):
        batch=raw[off:off+16];forward([r['prompt_token_ids'] for r in batch]);pre_ids.extend(r['index'] for r in batch)
        for layer in layers:pre[layer].extend(captured[layer])
    torch.cuda.synchronize();pre_seconds=time.monotonic()-prefill_start
    tasks=[]
    for r in raw:
        for j,s in enumerate(r['samples']):
            output=list(s['token_ids'])
            while output and output[-1]==tokenizer.eos_token_id:output.pop()
            tasks.append((r['index'],j,r['prompt_token_ids']+output))
    tasks.sort(key=lambda task:len(task[2]));offset=0;post_start=time.monotonic()
    while offset<len(tasks):
        stop=offset+1
        while stop<len(tasks) and stop-offset<8 and len(tasks[stop][2])*(stop-offset+1)<=16384:stop+=1
        batch=tasks[offset:stop];forward([r[2] for r in batch]);post_ids.extend((r[0],r[1]) for r in batch)
        for layer in layers:post[layer].extend(captured[layer])
        offset=stop
        if offset%64<len(batch):print(json.dumps({'feature_progress':offset,'total':len(tasks)}),flush=True)
    torch.cuda.synchronize();post_seconds=time.monotonic()-post_start
    for handle in handles:handle.remove()
    data={'pre_ids':np.array(pre_ids),'post_ids':np.array(post_ids)}
    for layer in layers:data[f'pre_{layer}']=np.stack(pre[layer]);data[f'post_{layer}']=np.stack(post[layer])
    np.savez_compressed(dest,**data)
    meta={'tag':tag,'questions':len(pre_ids),'trajectories':len(post_ids),'layers':layers,'model':spec,'source_hashes':hashes,'seconds':time.monotonic()-started,'prefill_seconds':pre_seconds,'post_forward_seconds':post_seconds,'max_allocated_gb':torch.cuda.max_memory_allocated()/1e9,'reference_or_outcomes_received':False,'feature_scope':'raw residual stream after transformer layers, final non-padding token; pre sees question only; post sees exact cached sampled tokens'}
    metapath.write_text(json.dumps(meta,indent=2));cache.commit();print(json.dumps(meta),flush=True);return meta

@app.local_entrypoint()
def main(stage:str='fit'):
    p=json.loads((ROOT/'protocol.json').read_text());splits=['train','validation'] if stage=='fit' else ['test']
    if stage=='test':assert (ROOT/'LOCK.json').exists()
    keys=[path.stem for split in splits for path in sorted((ROOT/'rollouts').glob(split+'_*.json'))]
    meta=extract.remote(p['run_id'],keys,p['model'],stage,p['feature_layers'])
    for suffix in ['.npz','.json']:
        with (ROOT/f'features_{stage}{suffix}').open('wb') as f:
            for chunk in cache.read_file(f"results/{p['run_id']}/features_{stage}{suffix}"):f.write(chunk)
    print(json.dumps(meta,indent=2))
