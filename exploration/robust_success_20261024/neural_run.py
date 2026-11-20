import json
from pathlib import Path
import modal

LOCAL=Path(__file__).resolve().parent
app=modal.App('cs467-robust-head-20261024')
volume=modal.Volume.from_name('cs467-public-outcomes-20261023')
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('numpy==2.2.6','scipy==1.15.2','scikit-learn==1.6.1','joblib==1.4.2','torch==2.6.0')
       .env({'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4'})
       .add_local_dir(LOCAL,'/root/study',ignore=['*.log','__pycache__']))

@app.function(image=image,gpu='L4',cpu=4,memory=16384,timeout=1800,retries=0,max_containers=1,scaledown_window=5,volumes={'/runs':volume})
def train():
    import sys,time,copy
    sys.path.insert(0,'/root/study')
    import joblib
    import numpy as np
    import torch
    from torch import nn
    from study import ROOT,load,label,macro,metrics,write,sha
    volume.reload();started=time.monotonic();torch.set_num_threads(4)
    if (ROOT/'neural_development.json').exists():return json.loads((ROOT/'neural_development.json').read_text())
    code=ROOT/'code'
    for name in ['neural_run.py','neural_protocol.json']:(code/name).write_bytes((Path('/root/study')/name).read_bytes())
    volume.commit()
    h,m=load();tr=np.flatnonzero(m['role']=='train');yt=label('train',m)
    obj=joblib.load(ROOT/'fits/broad_all/model.joblib');sc=obj['scaler'];lm=obj['head']
    roles=['development','id_validation','ood_test','id_test']
    X=torch.tensor(sc.transform(h[tr]),device='cuda',dtype=torch.float32)
    y=torch.tensor(yt,device='cuda');w=torch.tensor(lm.coef_[0],device='cuda',dtype=torch.float32);b=float(lm.intercept_[0])
    base=X@w+b
    tensors={role:torch.tensor(sc.transform(h[m['role']==role]),device='cuda',dtype=torch.float32) for role in roles}
    logits={role:t@w+b for role,t in tensors.items()}
    yd=label('development',m);gd=m['subject'][m['role']=='development']
    initial=macro(yd,torch.sigmoid(logits['development']).cpu().numpy(),gd)
    result={'initial_development_macro_nll':initial,'variants':{},'gpu':torch.cuda.get_device_name()}
    for penalty in [.1,1.]:
        name='neural_'+str(penalty).replace('.','p');dest=ROOT/'fits'/name;dest.mkdir(exist_ok=True)
        trials=[];all_predictions=[]
        for seed in [11,23,37]:
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            net=nn.Sequential(nn.Linear(X.shape[1],64),nn.GELU(),nn.Dropout(.2),nn.Linear(64,1)).cuda()
            nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
            opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01)
            best=initial;best_epoch=0;best_state=copy.deepcopy(net.state_dict());history=[]
            for epoch in range(1,61):
                net.train();permutation=torch.randperm(len(X),device='cuda')
                for idx in permutation.split(256):
                    delta=net(X[idx]).flatten();loss=nn.functional.binary_cross_entropy_with_logits(base[idx]+delta,y[idx])+penalty*(delta**2).mean()
                    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                net.eval()
                with torch.no_grad():pr=torch.sigmoid(logits['development']+net(tensors['development']).flatten()).cpu().numpy()
                value=macro(yd,pr,gd);history.append({'epoch':epoch,'development_macro_nll':value})
                if value<best-1e-6:best=value;best_epoch=epoch;best_state=copy.deepcopy(net.state_dict())
                if epoch-best_epoch>=10:break
            net.load_state_dict(best_state);net.eval();pred={}
            with torch.no_grad():
                for role in roles:pred[role]=torch.sigmoid(logits[role]+net(tensors[role]).flatten()).cpu().numpy()
            torch.save({'state_dict':best_state,'base_model':'broad_all','seed':seed,'penalty':penalty},dest/f'seed_{seed}.pt')
            all_predictions.append(pred);trials.append({'seed':seed,'best_epoch':best_epoch,'development_nll':best,'history':history})
            print(json.dumps({'variant':name,'seed':seed,'epoch':best_epoch,'development_nll':best}),flush=True)
        averaged={role:np.mean([a[role] for a in all_predictions],axis=0) for role in roles}
        np.savez_compressed(dest/'predictions.npz',**averaged)
        summary={'name':name,'training_n':len(tr),'training_success':float(yt.mean()),'penalty':penalty,'trials':trials,
                 'metrics':{role:metrics(label(role,m),averaged[role],m['subject'][m['role']==role]) for role in ['development','id_validation']},
                 'predictions_sha256':sha(dest/'predictions.npz')}
        write(dest/'result.json',summary);result['variants'][name]=summary
    result['seconds']=time.monotonic()-started
    write(ROOT/'neural_development.json',result);volume.commit();return result

@app.local_entrypoint()
def main():
    r=train.remote();(LOCAL/'neural_development.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({'seconds':r['seconds'],'gpu':r['gpu'],'variants':{k:v['metrics']['development']['macro_subject_nll'] for k,v in r['variants'].items()}},indent=2))
