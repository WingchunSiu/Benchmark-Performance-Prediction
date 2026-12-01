"""Train only a soft readout suffix; frozen prefix KV never carries a gradient."""
import time
import numpy as np
import torch
from torch import nn
from core import read,rows,sha,write,score_metrics
from reader_core import candidate_choice


class Engine:
    def __init__(self,model,tokenizer):
        self.model=model.eval().requires_grad_(False);self.tokenizer=tokenizer
        self.versions=[p._version for p in model.parameters()]

    def prefix(self,sequences):
        width=max(map(len,sequences));b=len(sequences)
        ids=torch.full((b,width),self.tokenizer.pad_token_id,device='cuda',dtype=torch.long)
        mask=torch.zeros_like(ids)
        for j,seq in enumerate(sequences):
            ids[j,-len(seq):]=torch.tensor(seq,device='cuda');mask[j,-len(seq):]=1
        with torch.no_grad():
            out=self.model(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=True)
        cache=out.past_key_values
        legacy=cache.to_legacy_cache() if hasattr(cache,'to_legacy_cache') else cache
        return legacy,mask,ids

    def read(self,prefix,soft):
        from transformers.cache_utils import DynamicCache
        legacy,mask,_=prefix;b=mask.shape[0];n=soft.shape[0]
        cache=DynamicCache.from_legacy_cache(legacy)
        attention=torch.cat([mask,torch.ones((b,n),device='cuda',dtype=mask.dtype)],1)
        positions=mask.sum(1,keepdim=True)+torch.arange(n,device='cuda')[None]
        out=self.model(inputs_embeds=soft[None].expand(b,-1,-1).to(torch.bfloat16),
                       attention_mask=attention,position_ids=positions,past_key_values=cache,use_cache=True)
        return out.last_hidden_state[:,-1].float()

    def extract(self,sequences,softs):
        output=np.empty((len(softs),len(sequences),2048),np.float32)
        order=sorted(range(len(sequences)),key=lambda i:len(sequences[i]))
        with torch.no_grad():
            for offset in range(0,len(order),8):
                ii=order[offset:offset+8];prefix=self.prefix([sequences[i] for i in ii])
                for j,soft in enumerate(softs): output[j,ii]=self.read(prefix,soft).cpu().numpy()
        return output

    def check_frozen(self):
        assert all(not p.requires_grad and p.grad is None for p in self.model.parameters())
        assert self.versions==[p._version for p in self.model.parameters()]

    def validate(self,soft):
        seqs=[self.tokenizer('A short task.')['input_ids'],self.tokenizer('A slightly longer task with two options.')['input_ids']]
        prefix=self.prefix(seqs);legacy,mask,ids=prefix
        lengths=[k.shape[-2] for k,v in legacy]
        with torch.no_grad():
            cached=self.read(prefix,soft)
            emb=torch.cat([self.model.get_input_embeddings()(ids),soft[None].expand(len(seqs),-1,-1).to(torch.bfloat16)],1)
            fullmask=torch.cat([mask,torch.ones((len(seqs),len(soft)),device='cuda',dtype=mask.dtype)],1)
            full=self.model(inputs_embeds=emb,attention_mask=fullmask,
                            position_ids=(fullmask.cumsum(-1)-1).clamp_min(0),use_cache=False).last_hidden_state[:,-1].float()
            cosine=torch.nn.functional.cosine_similarity(cached,full,dim=1)
            assert float(cosine.min())>.999
        learned=nn.Parameter(soft.detach().clone())
        self.read(prefix,learned)[0,0].backward()
        gradient=float(learned.grad.norm());assert np.isfinite(gradient) and gradient>0
        assert lengths==[k.shape[-2] for k,v in legacy]
        self.check_frozen()
        return dict(cache_full_cosines=cosine.cpu().tolist(),token_gradient_norm=gradient,
                    original_prefix_cache_unchanged=True,backbone_frozen=True)


def transformed(raw,mean,scale):
    z=(raw-mean)/scale
    return torch.cat([z,torch.tensor([0.,11/13,0.],device=raw.device).expand(len(raw),-1)],1)


def state(member):
    return {k:member[k].detach().cpu().clone() for k in ['soft','w','b','mean','scale']}


def run(root,dest,p,commit):
    from transformers import AutoModel,AutoTokenizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import study
    if (dest/'readers.json').exists(): return read(dest/'readers.json')
    started=time.monotonic();torch.set_num_threads(4)
    prepare=read(dest/'prepare.json');assert sha(dest/'inputs.jsonl')==prepare['inputs_sha256']
    seqs=[x['tokens'] for x in rows(dest/'inputs.jsonl')]
    source=np.load(root/'source_arrays.npz');y=source['labels'];groups=source['groups']
    tok=AutoTokenizer.from_pretrained(study.P['solver']['model'],revision=study.P['solver']['revision'])
    model=AutoModel.from_pretrained(study.P['solver']['model'],revision=study.P['solver']['revision'],
                                   torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
    engine=Engine(model,tok)
    with torch.no_grad():
        base=model.get_input_embeddings()(torch.tensor(prepare['initial_token_ids'],device='cuda')).float()
    initial=[]
    for seed in p['seeds']:
        generator=torch.Generator(device='cuda').manual_seed(seed)
        initial.append(base+torch.randn(base.shape,generator=generator,device='cuda')*base.std()*.01)
    validation=engine.validate(initial[0]);write(dest/'validation.json',validation);commit()
    if (dest/'fixed_features.npy').exists():
        fixed=np.load(dest/'fixed_features.npy')
    else:
        fixed=engine.extract(seqs,initial);np.save(dest/'fixed_features.npy',fixed);commit()
    np.save(dest/'initial_soft_tokens.npy',torch.stack(initial).cpu().numpy());commit()
    results={};selections={};costs={};joint_predictions={}
    grid=[1e-5,1e-4,.001,.01,.1]
    for budget in p['budgets']:
        folder=dest/'readers'/budget;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'summary.json').exists():
            result=read(folder/'summary.json');results[budget]=result;selections[budget]=result['selection'];continue
        begin=time.monotonic()
        split=np.load(root/'weights'/budget/'split.npz');train,dev=split['train'],split['dev']
        scalers=[StandardScaler().fit(fixed[s,train]) for s in range(3)]
        initial_heads={};trials=[]
        for c in grid:
            mets=[];models=[]
            for seed_index,scaler in enumerate(scalers):
                x=np.column_stack([scaler.transform(fixed[seed_index,:2183]),np.tile([0,11/13,0],(2183,1))]).astype(np.float32)
                head=LogisticRegression(C=c*2015/len(train),max_iter=3000,tol=1e-5).fit(x[train],y[train])
                assert head.n_iter_.max()<3000
                mets.append(score_metrics(y[dev],head.predict_proba(x[dev])[:,1],groups[dev]));models.append(head)
            trials.append(dict(c=c,dev_subject_mae_pp=float(np.mean([m['subject_mae_pp'] for m in mets])),
                               dev_nll=float(np.mean([m['nll'] for m in mets]))));initial_heads[c]=models
        choice=candidate_choice(trials);c=choice['c'];members=[]
        for lr in p['reader_training']['token_learning_rates']:
            for j,seed in enumerate(p['seeds']):
                head=initial_heads[c][j];scaler=scalers[j]
                member=dict(lr=lr,seed=seed,soft=nn.Parameter(initial[j].clone()),
                    w=nn.Parameter(torch.tensor(head.coef_[0],device='cuda',dtype=torch.float32)),
                    b=nn.Parameter(torch.tensor(head.intercept_[0],device='cuda',dtype=torch.float32)),
                    mean=torch.tensor(scaler.mean_,device='cuda',dtype=torch.float32),
                    scale=torch.tensor(scaler.scale_,device='cuda',dtype=torch.float32),initial=initial[j],
                    penalty=1/(c*2015))
                member['optimizer']=torch.optim.AdamW([dict(params=[member['soft']],lr=lr),
                    dict(params=[member['w'],member['b']],lr=.0001)],weight_decay=0)
                torch.save(state(member),folder/f'lr{lr}_e0_s{seed}.pt');members.append(member)
        history=[];candidates=[]
        for lr in p['reader_training']['token_learning_rates']:
            candidates.append(dict(lr=lr,epoch=0,dev_subject_mae_pp=choice['dev_subject_mae_pp'],dev_nll=choice['dev_nll']))
        for epoch in range(1,5):
            epoch_started=time.monotonic();order=np.random.default_rng(4671128+epoch).permutation(train)
            bce_sums=np.zeros(len(members));grad_sums=np.zeros(len(members));step_count=0
            for offset in range(0,len(order),8):
                ii=order[offset:offset+8];prefix=engine.prefix([seqs[i] for i in ii]);yy=torch.tensor(y[ii],device='cuda',dtype=torch.float32)
                for j,member in enumerate(members):
                    opt=member['optimizer'];opt.zero_grad(set_to_none=True)
                    h=engine.read(prefix,member['soft']);x=transformed(h,member['mean'],member['scale'])
                    z=x@member['w']+member['b'];bce=nn.functional.binary_cross_entropy_with_logits(z,yy)
                    loss=bce+.5*member['penalty']*member['w'].square().sum()+.01*(member['soft']-member['initial']).square().mean()
                    assert torch.isfinite(loss);loss.backward()
                    assert member['soft'].grad is not None and torch.isfinite(member['soft'].grad).all()
                    grad_sums[j]+=float(member['soft'].grad.norm());bce_sums[j]+=float(bce.detach())*len(ii)
                    nn.utils.clip_grad_norm_([member['soft'],member['w'],member['b']],1.);opt.step()
                step_count+=1
            engine.check_frozen()
            record=dict(epoch=epoch,seconds=time.monotonic()-epoch_started,
                        online_train_bce=(bce_sums/len(train)).tolist(),mean_token_gradient=(grad_sums/step_count).tolist())
            if epoch in [1,2,4]:
                dev_features=engine.extract([seqs[i] for i in dev],[m['soft'] for m in members]);scores=[]
                with torch.no_grad():
                    for j,m in enumerate(members):
                        xx=transformed(torch.tensor(dev_features[j],device='cuda'),m['mean'],m['scale'])
                        pp=(xx@m['w']+m['b']).sigmoid().cpu().numpy().astype(float)
                        metrics=score_metrics(y[dev],pp,groups[dev]);scores.append(metrics)
                        torch.save(state(m),folder/f"lr{m['lr']}_e{epoch}_s{m['seed']}.pt")
                for lr in p['reader_training']['token_learning_rates']:
                    chosen=[scores[j] for j,m in enumerate(members) if m['lr']==lr]
                    candidates.append(dict(lr=lr,epoch=epoch,dev_subject_mae_pp=float(np.mean([s['subject_mae_pp'] for s in chosen])),
                                           dev_nll=float(np.mean([s['nll'] for s in chosen]))))
                record['dev_metrics']=scores
            history.append(record)
            write(folder/'progress.json',dict(history=history,candidates=candidates));commit()
            print(json_message(dict(stage='reader_train',budget=budget,epoch=epoch,seconds=record['seconds'],
                                    best_dev_score=candidate_choice(candidates)['dev_subject_mae_pp'])),flush=True)
        selection=candidate_choice(candidates);states=[]
        for seed in p['seeds']:
            states.append(torch.load(folder/f"lr{selection['lr']}_e{selection['epoch']}_s{seed}.pt",map_location='cuda',weights_only=True))
        features=fixed.copy() if selection['epoch']==0 else engine.extract(seqs,[s['soft'] for s in states])
        np.save(dest/f'trained_features_{budget}.npy',features)
        joint=[]
        with torch.no_grad():
            for j,s in enumerate(states):
                x=transformed(torch.tensor(features[j,2183:],device='cuda'),s['mean'],s['scale'])
                joint.append((x@s['w']+s['b']).sigmoid().cpu().numpy().astype(float))
        np.save(dest/f'joint_predictions_{budget}.npy',np.stack(joint))
        result=dict(selection=selection,initial_head_selection=choice,initial_head_trials=trials,candidates=candidates,history=history,
            source_train_n=len(train),source_dev_n=len(dev),seconds=time.monotonic()-begin,
            token_displacement_rms=[float(torch.sqrt(torch.mean((s['soft']-initial[j])**2))) for j,s in enumerate(states)],
            selected_feature_sha256=sha(dest/f'trained_features_{budget}.npy'))
        write(folder/'summary.json',result);commit();results[budget]=result;selections[budget]=selection
        del members,states,features
    engine.check_frozen()
    out=dict(seconds=time.monotonic()-started,selection=selections,budgets=results,validation=validation,
             backbone_frozen=True,trainable_reader_parameters=4*2048,trainable_joint_head_parameters=2052,
             source_only_training=True,query_outcomes_read=False,fixed_features_sha256=sha(dest/'fixed_features.npy'),
             original_outcomes_sha256=sha(root/'outcomes.npz'))
    write(dest/'readers.json',out);commit();return out


def json_message(value):
    import json
    return json.dumps(value)
