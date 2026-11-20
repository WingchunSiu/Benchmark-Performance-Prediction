"""Train controlled frozen-head and LoRA students; no test outcomes accepted."""
import json
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parent
app=modal.App("cs467-amortized-success-student")
cache=modal.Volume.from_name("cs467-self-success-cache",create_if_missing=True)
image=(modal.Image.debian_slim(python_version="3.11")
 .pip_install("torch==2.6.0","transformers==4.51.3","numpy==2.2.6","safetensors==0.5.3","accelerate==1.6.0","huggingface-hub==0.30.2")
 .env({"HF_HOME":"/cache/hf","HF_HUB_DISABLE_XET":"1","TOKENIZERS_PARALLELISM":"false"})
 .pip_install("peft==0.15.2").add_local_python_source("student_core"))


@app.function(image=image,gpu="H100",cpu=8,memory=49152,timeout=1800,retries=0,max_containers=1,volumes={"/cache":cache})
def train(rows:list,protocol:dict):
    from student_core import train_all
    path=f"/cache/results/{protocol['run_id']}/student"
    result=train_all(rows,protocol,path);cache.commit();return result


@app.local_entrypoint()
def main():
    p=json.loads((ROOT/"protocol.json").read_text());rows=[json.loads(l) for l in (ROOT/"prompts.jsonl").read_text().splitlines()]
    labels={}
    for split in ["train","validation"]:
        labels.update({r["index"]:r["rate"] for r in json.loads((ROOT/f"labels_{split}.json").read_text())["rows"]})
    for r in rows:
        if r["split"]!="test":r["q"]=labels[r["index"]]
    base=f"results/{p['run_id']}/student"
    try:
        meta=json.loads(b"".join(cache.read_file(base+"/training_metadata.json")))
        print("Recovering completed student artifacts",flush=True)
    except FileNotFoundError:meta=train.remote(rows,p)
    out=ROOT/"student";out.mkdir(exist_ok=True)
    for name in ["features.npz","neural_predictions.npz","training_metadata.json","frozen_head.pt"]:
        with (out/name).open("wb") as f:
            for chunk in cache.read_file(base+"/"+name):f.write(chunk)
    selected=out/"selected_adapter";selected.mkdir(exist_ok=True)
    for name in ["adapter_config.json","adapter_model.safetensors","head.pt"]:
        with (selected/name).open("wb") as f:
            for chunk in cache.read_file(base+"/"+meta["lora_selected"]+"/"+name):f.write(chunk)
    print(json.dumps({"seconds":meta["seconds"],"selected_lora":meta["lora_selected"],"peak_gpu_memory_gb":meta["peak_gpu_memory_gb"]},indent=2))
