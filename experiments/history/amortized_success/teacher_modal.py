"""Cache fixed-policy public-prompt generations; no reference answers sent to GPU."""
import hashlib
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("cs467-amortized-success-teacher")
cache = modal.Volume.from_name("cs467-self-success-cache", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "transformers==4.51.3", "numpy==2.2.6", "safetensors==0.5.3", "accelerate==1.6.0", "huggingface-hub==0.30.2")
    .env({"HF_HOME":"/cache/hf","HF_HUB_DISABLE_XET":"1","TOKENIZERS_PARALLELISM":"false"})
    .pip_install("vllm==0.8.5","numpy==1.26.4")
    .env({"VLLM_USE_V1":"0","VLLM_WORKER_MULTIPROC_METHOD":"spawn","DO_NOT_TRACK":"1"}))


@app.cls(image=image,gpu="H100",cpu=8,memory=49152,timeout=1800,retries=0,max_containers=1,scaledown_window=30,volumes={"/cache":cache})
class Teacher:
    @modal.enter()
    def setup(self):
        import time
        import torch
        import vllm
        from transformers import AutoTokenizer
        from vllm import LLM
        t=time.monotonic()
        self.model={"id":"Qwen/Qwen2.5-Math-1.5B-Instruct","revision":"aafeb0fc6f22cbf0eaeed126eff8be45b0360a35"}
        self.tokenizer=AutoTokenizer.from_pretrained(self.model["id"],revision=self.model["revision"])
        self.llm=LLM(model=self.model["id"],revision=self.model["revision"],tokenizer_revision=self.model["revision"],dtype="bfloat16",max_model_len=4096,gpu_memory_utilization=.85,max_num_seqs=256,max_num_batched_tokens=16384,enforce_eager=True,seed=4672020,generation_config="vllm",enable_prefix_caching=False)
        self.startup_seconds=time.monotonic()-t
        self.runtime={"torch":str(torch.__version__),"vllm":str(vllm.__version__),"gpu":torch.cuda.get_device_name()}

    @modal.method()
    def generate(self,rows:list,run_id:str,chunk_key:str,sampling:dict,seed:int):
        import time
        from vllm import SamplingParams
        root=Path("/cache/results")/run_id
        root.mkdir(exist_ok=True,parents=True)
        prompts_hash=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
        meta_path=root/(chunk_key+".json")
        if meta_path.exists():
            meta=json.loads(meta_path.read_text()); assert meta["prompts_hash"]==prompts_hash
            assert meta["sampling"]==sampling and meta["seed"]==seed
            return meta
        inputs=[{"prompt_token_ids":self.tokenizer.encode(r["prompt"],add_special_tokens=False)} for r in rows]
        assert all(len(r["prompt_token_ids"])<=512 for r in inputs)
        params=[SamplingParams(n=r["samples"],seed=seed+int(r["index"])*1009,**sampling) for r in rows]
        t=time.monotonic()
        outputs=self.llm.generate(inputs,params,use_tqdm=False)
        elapsed=time.monotonic()-t
        out_rows=[]
        for r,inp,out in zip(rows,inputs,outputs):
            out_rows.append({"index":r["index"],"input_tokens":len(inp["prompt_token_ids"]),"samples":[{"text":s.text,"output_tokens":len(s.token_ids),"finish_reason":s.finish_reason,"stop_reason":s.stop_reason} for s in out.outputs]})
        dest=root/(chunk_key+".jsonl")
        dest.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in out_rows))
        meta={"chunk_key":chunk_key,"rows":len(rows),"samples":sum(len(r["samples"]) for r in out_rows),"output_tokens":sum(s["output_tokens"] for r in out_rows for s in r["samples"]),"generation_seconds":elapsed,"startup_seconds":self.startup_seconds,"model":self.model,"sampling":sampling,"seed":seed,"prompts_hash":prompts_hash,"artifact_sha256":hashlib.sha256(dest.read_bytes()).hexdigest(),"runtime":self.runtime,"reference_answers_received":False}
        meta_path.write_text(json.dumps(meta,indent=2));cache.commit()
        print(json.dumps(meta),flush=True)
        return meta


def download(key,run_id):
    dest=ROOT/"rollouts";dest.mkdir(exist_ok=True)
    for suffix in [".jsonl",".json"]:
        path=dest/(key+suffix)
        with path.open("wb") as f:
            for chunk in cache.read_file(f"results/{run_id}/{key}{suffix}"):
                f.write(chunk)


@app.local_entrypoint()
def main(stage:str="fit"):
    p=json.loads((ROOT/"protocol.json").read_text())
    if stage in ["benchmark","costcheck"]:
        from live_benchmark import run
        run(Teacher(),cache,p,extra_cost=stage=="costcheck")
        return
    rows=[json.loads(l) for l in (ROOT/"prompts.jsonl").read_text().splitlines()]
    splits=["train","validation"] if stage=="fit" else ["test"]
    if stage=="test":
        assert (ROOT/"LOCK.json").exists(),"Lock predictor choices before final test generation"
    teacher=Teacher()
    for split in splits:
        selected=[r for r in rows if r["split"]==split]
        size=250 if split=="train" else 100
        for offset in range(0,len(selected),size):
            batch=selected[offset:offset+size]
            key=f"{split}_{offset:04d}"
            meta_file=ROOT/"rollouts"/(key+".json")
            if meta_file.exists():
                print("Reusing local chunk",key,flush=True);continue
            try:
                meta=json.loads(b"".join(cache.read_file(f"results/{p['run_id']}/{key}.json")))
                print("Recovering committed chunk",key,flush=True)
            except FileNotFoundError:
                meta=teacher.generate.remote(batch,p["run_id"],key,p["sampling"],p["seed"])
            download(key,p["run_id"])
            print(json.dumps({"completed":key,"rows":meta["rows"],"output_tokens":meta["output_tokens"],"seconds":meta["generation_seconds"]}),flush=True)
