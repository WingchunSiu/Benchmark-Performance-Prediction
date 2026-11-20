"""Matched small residual readers on frozen representations."""
import copy
import json
import time
import numpy as np
import torch
from torch import nn
from scipy.special import expit, logit

class Reader(nn.Module):
    def __init__(self, dim=2052, width=32, mode='attention', dropout=.1):
        super().__init__();self.mode=mode
        self.project=nn.Sequential(nn.Linear(dim,width),nn.GELU())
        self.query=nn.Parameter(torch.zeros(width)) if mode=='attention' else None
        self.dropout=nn.Dropout(dropout);self.output=nn.Linear(width*2,1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,last,tokens,mask,base):
        zlast=self.project(last)
        if self.mode=='last':summary=zlast
        else:
            z=self.project(tokens)
            if self.mode=='mean':weights=mask.float()/mask.sum(1,keepdim=True)
            else:
                a=(z*self.query).sum(-1)/(z.shape[-1]**.5)
                weights=a.masked_fill(~mask,-torch.inf).softmax(1)
            summary=(weights.unsqueeze(-1)*z).sum(1)
        correction=self.output(self.dropout(torch.cat([zlast,summary],dim=-1))).squeeze(-1)
        return base+correction

def sanity():
    torch.manual_seed(467)
    x=torch.randn(4,5);t=torch.randn(4,3,5);m=torch.ones(4,3,dtype=torch.bool);b=torch.randn(4)
    a=Reader(5,4,'attention',0).eval();checks={}
    checks['zero_residual_preserves_base']=bool(torch.equal(a(x,t,m,b),b))
    nn.init.normal_(a.output.weight);nn.init.normal_(a.query)
    pad=torch.cat([t,100*torch.randn(4,2,5)],1);pm=torch.cat([m,torch.zeros(4,2,dtype=torch.bool)],1)
    checks['padding_invariance']=bool(torch.allclose(a(x,t,m,b),a(x,pad,pm,b),atol=1e-6))
    last=Reader(5,4,'last',0).eval();last.load_state_dict({k:v for k,v in a.state_dict().items() if k!='query'})
    checks['single_token_equivalence']=bool(torch.allclose(a(x,x[:,None],m[:,:1],b),last(x,t,m,b),atol=1e-6))
    z=np.array([[-2.,.5],[1.,3.]])
    checks['probability_ensemble']=bool(np.allclose(expit(logit(expit(z).mean(0))),expit(z).mean(0)))
    yy=np.array([0.,1.]);zz=np.array([-1000.,1000.]);checks['stable_log_loss']=bool(np.isfinite(np.logaddexp(0,zz)-yy*zz).all())
    assert all(checks.values()),checks
    return {'checks':checks,'all_passed':True}

def fit(commit):
    import research as r
    R=r.root();c=r.cfg();cfg=c['reader'];started=time.monotonic()
    if (R/'fit_readers.json').exists():return r.read(R/'fit_readers.json')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    rr=r.rows(R/'records.jsonl');role,cats,_=r.masks(rr)
    train=np.flatnonzero(role=='train');dev=np.flatnonzero(role=='dev');all_ids=np.arange(len(rr))
    y=r.old_labels(rr,{'train','dev'});assert np.isnan(y[~np.isin(role,['train','dev'])]).all()
    Y=torch.tensor(y,dtype=torch.float32,device='cuda')
    last=torch.tensor(np.load(R/'last_standardized.npy'),dtype=torch.float32,device='cuda')
    lastmeta=torch.tensor([1.,0.,0.,1.],device='cuda').expand(len(rr),4)
    last=torch.cat([last,lastmeta],-1)
    tokens=torch.tensor(np.load(R/'tokens.npy'),device='cuda')
    metadata=torch.tensor(np.load(R/'token_meta.npy'),device='cuda')
    offsets=torch.tensor(np.load(R/'token_offsets.npy'),device='cuda')
    lengths=offsets[1:]-offsets[:-1]
    stat=np.load(R/'token_transform.npz');mean=torch.tensor(stat['mean'],device='cuda');scale=torch.tensor(stat['scale'],device='cuda')
    base=torch.tensor(np.load(R/'linear_predictions.npz')['cached_linear'],dtype=torch.float32,device='cuda')
    def batch(ids,mode):
        ii=torch.as_tensor(ids,device='cuda',dtype=torch.long)
        if mode=='last':
            return last[ii],last[ii,None],torch.ones((len(ids),1),device='cuda',dtype=torch.bool),base[ii]
        n=int(lengths[ii].max());pos=torch.arange(n,device='cuda');mask=pos[None]<lengths[ii,None]
        indices=(offsets[ii,None]+pos[None]).masked_fill(~mask,0)
        raw=(tokens[indices].float()-mean)/scale
        raw=torch.cat([raw,metadata[indices].float()],-1)
        return last[ii],raw,mask,base[ii]
    def prediction(model,ids):
        model.eval();values=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for offset in range(0,len(ids),cfg['batch_size']):
                ii=ids[offset:offset+cfg['batch_size']]
                values.append(model(*batch(ii,model.mode)).float().cpu().numpy())
        return np.concatenate(values)
    runs={};selected={};ensemble={};seed_pred={};timings={};parameters={}
    for mode in cfg['modes']:
        trials=[];wd_bundles=[]
        for wd in cfg['weight_decay']:
            this=[]
            for seed in cfg['seeds']:
                key=f'{mode}_wd{wd}_seed{seed}';dest=R/'reader_fits'/key;dest.mkdir(parents=True,exist_ok=True)
                if (dest/'summary.json').exists():
                    entry=r.read(dest/'summary.json');this.append(entry);continue
                torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
                model=Reader(width=cfg['width'],mode=mode,dropout=cfg['dropout']).cuda()
                optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=wd)
                dz=prediction(model,dev);best=r.macro(y[dev],dz,cats[dev]);best_epoch=0;stale=0
                state=copy.deepcopy(model.state_dict());trace=[{'epoch':0,'dev_nll':best}];start=time.monotonic()
                for epoch in range(1,cfg['epochs']+1):
                    model.train();order=rng.permutation(train);train_losses=[]
                    for offset in range(0,len(order),cfg['batch_size']):
                        ii=order[offset:offset+cfg['batch_size']];optimizer.zero_grad(set_to_none=True)
                        with torch.autocast('cuda',dtype=torch.bfloat16):z=model(*batch(ii,mode))
                        loss=nn.functional.binary_cross_entropy_with_logits(z.float(),Y[ii])
                        assert torch.isfinite(loss)
                        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
                        train_losses.append(float(loss.detach()))
                    dz=prediction(model,dev);score=r.macro(y[dev],dz,cats[dev])
                    trace.append({'epoch':epoch,'dev_nll':score,'train_batch_nll':float(np.mean(train_losses))})
                    if score<best-1e-5:best=score;best_epoch=epoch;stale=0;state=copy.deepcopy(model.state_dict())
                    else:stale+=1
                    if stale>=cfg['patience']:break
                torch.save({k:v.cpu() for k,v in state.items()},dest/'state.pt')
                entry={'seed':seed,'weight_decay':wd,'mode':mode,'selected_epoch':best_epoch,'dev_nll':best,
                       'epochs_run':epoch,'seconds':time.monotonic()-start,'trace':trace,
                       'parameters':sum(p.numel() for p in model.parameters())}
                r.write(dest/'summary.json',entry);commit();this.append(entry)
                print(json.dumps({'reader':key,'epoch':best_epoch,'dev_nll':best,'seconds':entry['seconds']}),flush=True)
                del model,optimizer
            avg=float(np.mean([v['dev_nll'] for v in this]));trials.append({'weight_decay':wd,'mean_seed_dev_nll':avg});wd_bundles.append(this)
        j=min(range(len(trials)),key=lambda j:trials[j]['mean_seed_dev_nll']);wd=cfg['weight_decay'][j]
        selected[mode]={'weight_decay':wd,'seeds':wd_bundles[j],'trials':trials};predictions=[];models=[]
        for seed in cfg['seeds']:
            key=f'{mode}_wd{wd}_seed{seed}';model=Reader(width=cfg['width'],mode=mode,dropout=cfg['dropout']).cuda()
            model.load_state_dict(torch.load(R/'reader_fits'/key/'state.pt',weights_only=True));model.eval()
            z=prediction(model,all_ids);seed_pred[f'{mode}_seed{seed}']=z;predictions.append(expit(z));models.append(model)
        name=mode+'_reader';ensemble[name]=logit(np.clip(np.mean(predictions,axis=0),1e-7,1-1e-7))
        selected[mode]['ensemble_dev_nll']=r.macro(y[dev],ensemble[name][dev],cats[dev])
        selected[mode]['ensemble_train_nll']=r.macro(y[train],ensemble[name][train],cats[train])
        parameters[name]=sum(p.numel() for p in models[0].parameters())
        ids=np.random.default_rng(c['seed']).choice(train,64,replace=False)
        costs=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for k in range(0,64,8):
                inp=batch(ids[k:k+8],mode)
                for model in models:model(*inp)
                torch.cuda.synchronize();t=time.perf_counter()
                for model in models:model(*inp)
                torch.cuda.synchronize();costs.append((time.perf_counter()-t)/8)
        timings[name]={'ensemble_ms_per_question':1000*float(np.mean(costs)), 'scope':'Three heads, warm batch 8, GPU-resident features, excludes batch construction'}
        del models
    np.savez(R/'reader_predictions.npz',**ensemble);np.savez(R/'reader_seed_predictions.npz',**seed_pred)
    value={'selected':selected,'parameters':parameters,'timing':timings,'seconds':time.monotonic()-started,
           'test_labels_read':False,'synthetic':sanity(),'summary':{k:v['ensemble_dev_nll'] for k,v in selected.items()}}
    r.write(R/'fit_readers.json',value);commit();return value
