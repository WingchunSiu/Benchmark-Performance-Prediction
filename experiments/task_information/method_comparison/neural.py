"""A trainable, prompt-only encoder; no generated tokens or target answers."""
import copy
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from transformers import AutoModel,AutoTokenizer
from peft import LoraConfig,get_peft_model

class TextPredictor(nn.Module):
    def __init__(self,spec,lora=True):
        super().__init__()
        self.backbone=AutoModel.from_pretrained(spec['model'],revision=spec['revision'],
                                               torch_dtype=torch.bfloat16,attn_implementation='sdpa',
                                               reference_compile=False)
        if lora:
            c=spec['training']
            self.backbone=get_peft_model(self.backbone,LoraConfig(r=c['lora_rank'],lora_alpha=c['lora_alpha'],
                lora_dropout=c['lora_dropout'],target_modules=c['target_modules'],bias='none'))
        self.head=nn.Linear(spec['hidden_size'],1)

    def forward(self,batch,features=False):
        h=self.backbone(**batch).last_hidden_state.float();mask=batch['attention_mask'].unsqueeze(-1)
        x=(h*mask).sum(1)/mask.sum(1)
        return x if features else self.head(x).squeeze(-1)

def batch(tokens,ii,pad):
    width=max(len(tokens[i]) for i in ii)
    ids=torch.full((len(ii),width),pad,dtype=torch.long,device='cuda');mask=torch.zeros_like(ids)
    for j,i in enumerate(ii):
        ids[j,:len(tokens[i])]=torch.as_tensor(tokens[i],device='cuda');mask[j,:len(tokens[i])]=1
    return {'input_ids':ids,'attention_mask':mask}

def predict(model,tokens,ids,pad,size=32,features=False):
    model.eval();out=[]
    with torch.inference_mode():
        for j in range(0,len(ids),size):
            out.append(model(batch(tokens,ids[j:j+size],pad),features=features).float().cpu().numpy())
    return np.concatenate(out)

def state(model):
    names={n for n,p in model.named_parameters() if p.requires_grad}
    return {n:v.detach().cpu().clone() for n,v in model.state_dict().items() if n in names}

def load(model,weights):
    result=model.load_state_dict(weights,strict=False)
    assert not result.unexpected_keys
    assert all(not p.requires_grad or n in weights for n,p in model.named_parameters())

def train(model,tokens,ii,labels,pad,c,seed):
    rng=np.random.default_rng(seed);Y=torch.as_tensor(labels,device='cuda',dtype=torch.float32)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=c['learning_rate'],weight_decay=c['weight_decay'])
    trace=[];started=time.monotonic()
    for epoch in range(c['epochs']):
        model.train();order=rng.permutation(ii);losses=[]
        for k in range(0,len(order),c['batch_size']):
            jj=order[k:k+c['batch_size']].tolist();optimizer.zero_grad(set_to_none=True)
            z=model(batch(tokens,jj,pad));loss=nn.functional.binary_cross_entropy_with_logits(z,Y[jj])
            assert torch.isfinite(loss)
            loss.backward();nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],c['gradient_clip'])
            optimizer.step();losses.append(float(loss.detach()))
        trace.append(float(np.mean(losses)))
    return {'seconds':time.monotonic()-started,'epoch_bce':trace,'train_questions':len(ii)}
