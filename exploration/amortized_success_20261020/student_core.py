"""GPU training implementation. Only the prompt enters the predictor forward."""
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel,AutoTokenizer


class Head(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,1))
    def forward(self,x):return self.net(x.float()).squeeze(-1)


def load_backbone(spec,math_prefix=True):
    model=AutoModel.from_pretrained(spec["id"],revision=spec["revision"],torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval()
    model.config.use_cache=False
    if math_prefix:
        model.layers=nn.ModuleList(list(model.layers)[:21])
        model.norm=nn.Identity()
        model.config.num_hidden_layers=21
    return model


def inputs(tokenizer,rows):
    b=tokenizer([r["prompt"] for r in rows],add_special_tokens=False,padding=True,return_tensors="pt")
    assert b.input_ids.shape[1]<=512
    return {k:v.cuda() for k,v in b.items()}


def predict(model,head,tokenizer,rows,batch=32):
    model.eval();head.eval();out=[]
    with torch.inference_mode():
        for off in range(0,len(rows),batch):
            h=model(**inputs(tokenizer,rows[off:off+batch]),use_cache=False,return_dict=True).last_hidden_state[:,-1]
            out.extend(head(h).sigmoid().cpu().tolist())
    return np.array(out)


def benchmark(model,head,tokenizer,rows):
    if not rows:return None
    predict(model,head,tokenizer,rows[:32])
    times=[]
    for _ in range(3):
        torch.cuda.synchronize();t=time.monotonic()
        predict(model,head,tokenizer,rows)
        torch.cuda.synchronize();times.append(time.monotonic()-t)
    return {"questions":len(rows),"batch_size":32,"seconds":times,"median_seconds":float(np.median(times)),"scope":"Warm local tokenization + GPU prefill + head + CPU probability transfer; excludes model loading and remote RPC."}


def train_all(rows,p,root):
    from peft import LoraConfig,TaskType,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
    torch.set_num_threads(4)
    started=time.monotonic();root=Path(root);root.mkdir(exist_ok=True,parents=True)
    tokenizer=AutoTokenizer.from_pretrained(p["teacher"]["id"],revision=p["teacher"]["revision"])
    tokenizer.padding_side="left";tokenizer.pad_token=tokenizer.eos_token
    train=np.array([r["split"]=="train" for r in rows]);dev=np.array([r["split"]=="validation" for r in rows]);test=np.array([r["split"]=="test" for r in rows])
    q=np.array([r.get("q",float("nan")) for r in rows]);assert np.isfinite(q[train|dev]).all() and np.isnan(q[test]).all()
    train_ids=np.where(train)[0];dev_rows=[r for r in rows if r["split"]=="validation"]
    test_rows=[r for r in rows if r["split"]=="test"]
    yd=torch.tensor(q[dev],device="cuda",dtype=torch.float32)
    qgpu=torch.tensor(q,device="cuda",dtype=torch.float32)
    arrays={"indices":np.array([r["index"] for r in rows])};preds={};meta={"candidates":{},"benchmarks":{},"runtime":{"torch":str(torch.__version__),"gpu":torch.cuda.get_device_name()}}
    for key,spec,prefix in [("math",p["teacher"],True),("generic",p["generic"],False)]:
        feature_tokenizer=tokenizer if prefix else AutoTokenizer.from_pretrained(spec["id"],revision=spec["revision"])
        feature_tokenizer.padding_side="left";feature_tokenizer.pad_token=feature_tokenizer.eos_token
        model=load_backbone(spec,False)
        if prefix:
            b=inputs(tokenizer,rows[:4])
            with torch.inference_mode():ref=model(**b,output_hidden_states=True,use_cache=False).hidden_states[21].clone()
            model.layers=nn.ModuleList(list(model.layers)[:21]);model.norm=nn.Identity();model.config.num_hidden_layers=21
            with torch.inference_mode():actual=model(**b,use_cache=False).last_hidden_state
            maxdiff=float((ref-actual).abs().max());assert torch.allclose(ref,actual,rtol=1e-3,atol=1e-3)
            meta["truncation_check_max_abs_difference"]=maxdiff
            del ref,actual,b
        features=[]
        with torch.inference_mode():
            for off in range(0,len(rows),32):
                h=model(**inputs(feature_tokenizer,rows[off:off+32]),use_cache=False).last_hidden_state[:,-1]
                features.append(h.float().cpu().numpy().astype(np.float16))
        arrays[key]=np.concatenate(features)
        dummy=Head(model.config.hidden_size).cuda()
        meta["benchmarks"][f"{key}_frozen_prefill"]=benchmark(model,dummy,feature_tokenizer,test_rows)
        del model,dummy,features;torch.cuda.empty_cache()
    np.savez_compressed(root/"features.npz",**arrays)
    X=torch.tensor(arrays["math"].astype(np.float32),device="cuda")
    width=X.shape[1];best=None
    for lr in p["frozen_head"]["learning_rates"]:
        torch.manual_seed(p["seed"]);head=Head(width).cuda();opt=torch.optim.AdamW(head.parameters(),lr=lr,weight_decay=.01)
        current_best=float("inf");patience=0;history=[];best_state=None
        for epoch in range(p["frozen_head"]["max_epochs"]):
            head.train();losses=[]
            order=torch.randperm(len(train_ids),device="cuda")
            ids=torch.tensor(train_ids,device="cuda")[order]
            for chunk in ids.split(64):
                opt.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(head(X[chunk]),qgpu[chunk]);loss.backward();opt.step();losses.append(float(loss.detach()))
            head.eval()
            with torch.inference_mode():v=head(X[dev]).sigmoid();score=float(((v-yd)**2).mean())
            history.append({"epoch":epoch+1,"train_ce":float(np.mean(losses)),"validation_rate_mse":score})
            if score<current_best-1e-6:
                current_best=score;best_state=copy.deepcopy(head.state_dict());patience=0
            else:patience+=1
            if patience>=p["frozen_head"]["patience"]:break
        if best is None or current_best<best[0]:best=(current_best,best_state,lr)
        meta["candidates"][f"frozen_mlp_lr{lr}"]={"best_validation_rate_mse":current_best,"history":history}
    head=Head(width).cuda();head.load_state_dict(best[1]);head.eval()
    with torch.inference_mode():preds["frozen_mlp"]=head(X).sigmoid().cpu().numpy()
    frozen_head={k:v.cpu() for k,v in best[1].items()};torch.save(frozen_head,root/"frozen_head.pt")
    meta["frozen_mlp_selected_lr"]=best[2]
    del head,X;torch.cuda.empty_cache()
    chosen=None
    for lr in p["lora"]["learning_rates"]:
        candidate_started=time.monotonic()
        torch.manual_seed(p["seed"])
        base=load_backbone(p["teacher"],True)
        conf=LoraConfig(r=p["lora"]["r"],lora_alpha=p["lora"]["alpha"],lora_dropout=p["lora"]["dropout"],target_modules=p["lora"]["targets"],task_type=TaskType.FEATURE_EXTRACTION,bias="none")
        model=get_peft_model(base,conf)
        assert all("lora_" in name for name,v in model.named_parameters() if v.requires_grad),"Unexpected unfrozen base parameter"
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        head=Head(width).cuda();head.load_state_dict(frozen_head)
        params=[v for v in model.parameters() if v.requires_grad]+list(head.parameters())
        opt=torch.optim.AdamW(params,lr=lr,weight_decay=.01)
        total_steps=math.ceil(len(train_ids)/16)*p["lora"]["epochs"]
        warm=max(1,int(.1*total_steps));step=0;history=[];current_best=float("inf");state=None
        for epoch in range(p["lora"]["epochs"]):
            model.train();head.train();order=np.random.default_rng(p["seed"]+epoch).permutation(train_ids);losses=[]
            for off in range(0,len(order),16):
                opt.zero_grad(set_to_none=True);group=order[off:off+16]
                for j in range(0,len(group),4):
                    ids=group[j:j+4]
                    h=model(**inputs(tokenizer,[rows[i] for i in ids]),use_cache=False,return_dict=True).last_hidden_state[:,-1]
                    loss=nn.functional.binary_cross_entropy_with_logits(head(h),qgpu[ids]);(loss*len(ids)/len(group)).backward();losses.append(float(loss.detach()))
                grad=float(torch.nn.utils.clip_grad_norm_(params,1.0))
                step+=1;factor=min(step/warm,1.0)*max(0.05,.5*(1+math.cos(math.pi*max(0,step-warm)/max(1,total_steps-warm))))
                for pg in opt.param_groups:pg["lr"]=lr*factor
                opt.step()
            v=predict(model,head,tokenizer,dev_rows);score=float(np.mean((v-q[dev])**2))
            record={"epoch":epoch+1,"train_ce":float(np.mean(losses)),"validation_rate_mse":score,"last_gradient_norm":grad};history.append(record)
            print(json.dumps({"lora_lr":lr,**record}),flush=True)
            if score<current_best:
                current_best=score;state=({k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()},{k:v.detach().cpu().clone() for k,v in head.state_dict().items()})
        set_peft_model_state_dict(model,state[0]);head.load_state_dict(state[1])
        key=f"lora_lr{lr}"
        preds[key]=predict(model,head,tokenizer,rows)
        adapter_b_norm=float(sum(v.float().square().sum().item() for k,v in state[0].items() if "lora_B" in k)**.5)
        assert adapter_b_norm>0,"Adapter remained at zero update"
        meta["candidates"][key]={"best_validation_rate_mse":current_best,"history":history,"trainable_parameters":sum(v.numel() for v in params),"learned_lora_b_l2_norm":adapter_b_norm,"base_parameters_frozen":True,"candidate_seconds_before_benchmark":time.monotonic()-candidate_started,"readout":"same MLP initialized from selected frozen-head weights"}
        target=root/key;target.mkdir(exist_ok=True);model.save_pretrained(target);torch.save(state[1],target/"head.pt")
        meta["benchmarks"][key]=benchmark(model,head,tokenizer,test_rows)
        if chosen is None or current_best<chosen[0]:chosen=(current_best,key)
        del model,base,head,opt,params,state;torch.cuda.empty_cache()
    preds["lora_selected"]=preds[chosen[1]];meta["lora_selected"]=chosen[1]
    np.savez_compressed(root/"neural_predictions.npz",indices=arrays["indices"],**preds)
    meta["seconds"]=time.monotonic()-started;meta["peak_gpu_memory_gb"]=torch.cuda.max_memory_allocated()/1e9
    (root/"training_metadata.json").write_text(json.dumps(meta,indent=2))
    print(json.dumps({"student_training_complete":True,"seconds":meta["seconds"],"selected_lora":chosen[1]}),flush=True)
    return meta
