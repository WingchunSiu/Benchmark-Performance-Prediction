"""Post-hoc 2x2 adapter/head ablation; no retraining or policy reselection."""
import json
from pathlib import Path

import modal

ROOT=Path(__file__).resolve().parent
app=modal.App("cs467-amortized-success-ablation")
cache=modal.Volume.from_name("cs467-self-success-cache",create_if_missing=True)
image=(modal.Image.debian_slim(python_version="3.11")
 .pip_install("torch==2.6.0","transformers==4.51.3","numpy==2.2.6","safetensors==0.5.3","accelerate==1.6.0","huggingface-hub==0.30.2")
 .env({"HF_HOME":"/cache/hf","HF_HUB_DISABLE_XET":"1","TOKENIZERS_PARALLELISM":"false"})
 .pip_install("peft==0.15.2").add_local_python_source("student_core"))


@app.function(image=image,gpu="H100",cpu=8,memory=32768,timeout=600,retries=0,max_containers=1,volumes={"/cache":cache})
def ablate(rows:list,p:dict):
    import time
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer
    from student_core import Head,load_backbone,predict
    start=time.monotonic();root=Path("/cache/results")/p["run_id"]/"student"
    meta=json.loads((root/"training_metadata.json").read_text());chosen=root/meta["lora_selected"]
    tokenizer=AutoTokenizer.from_pretrained(p["teacher"]["id"],revision=p["teacher"]["revision"]);tokenizer.padding_side="left";tokenizer.pad_token=tokenizer.eos_token
    base=load_backbone(p["teacher"],True);model=PeftModel.from_pretrained(base,chosen,is_trainable=False).eval()
    frozen=Head(base.config.hidden_size).cuda();frozen.load_state_dict(torch.load(root/"frozen_head.pt",map_location="cpu",weights_only=True))
    updated=Head(base.config.hidden_size).cuda();updated.load_state_dict(torch.load(chosen/"head.pt",map_location="cpu",weights_only=True))
    with model.disable_adapter():
        p00=predict(model,frozen,tokenizer,rows);p01=predict(model,updated,tokenizer,rows)
    p10=predict(model,frozen,tokenizer,rows);p11=predict(model,updated,tokenizer,rows)
    dest=root/"ablation_predictions.npz";np.savez_compressed(dest,indices=np.array([r["index"] for r in rows]),base_frozen_head=p00,base_updated_head=p01,adapter_frozen_head=p10,adapter_updated_head=p11)
    result={"seconds":time.monotonic()-start,"scope":"Post-test diagnostic. Toggle adapter and independently restore frozen/updated heads. Same prompts, no outcome labels, no retraining or model selection."}
    (root/"ablation_metadata.json").write_text(json.dumps(result,indent=2));cache.commit();return result


@app.local_entrypoint()
def main():
    assert (ROOT/"test_results.json").exists()
    p=json.loads((ROOT/"protocol.json").read_text());rows=[json.loads(l) for l in (ROOT/"prompts.jsonl").read_text().splitlines()];base=f"results/{p['run_id']}/student"
    try:meta=json.loads(b"".join(cache.read_file(base+"/ablation_metadata.json")))
    except FileNotFoundError:meta=ablate.remote(rows,p)
    for name in ["ablation_predictions.npz","ablation_metadata.json"]:
        with (ROOT/"student"/name).open("wb") as f:
            for chunk in cache.read_file(base+"/"+name):f.write(chunk)
    print(json.dumps(meta,indent=2))
