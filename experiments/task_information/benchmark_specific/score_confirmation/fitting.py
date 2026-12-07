"""Matched BCE training with score-based versus NLL-based source-dev selection."""
import copy
import time

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

from core import balanced_subset, read, score_metrics, select_trial, sha, write


def mlp(dimension):
    return nn.Sequential(nn.Linear(dimension, 256), nn.ReLU(), nn.Dropout(.3), nn.Linear(256, 1))


def fit_all(root, protocol, commit):
    if (root/'fit.json').exists():
        return read(root/'fit.json')
    started = time.monotonic()
    source = np.load(root/'source_arrays.npz')
    raw, y, groups, roles = [source[k] for k in ['features','labels','groups','roles']]
    train_all, dev_all = [np.flatnonzero(roles==role) for role in ['train','dev']]
    assert len(train_all)==2015 and len(dev_all)==168 and np.isin(y,[0,1]).all()
    fits, selections, source_rates, budgets = {}, {}, {}, {}
    torch.set_num_threads(4)
    for budget, counts in protocol['budgets'].items():
        train = balanced_subset(train_all, groups, counts['train'], protocol['source_subset_seed'])
        dev = balanced_subset(dev_all, groups, counts['dev'], protocol['source_subset_seed']+1)
        assert not set(train) & set(dev)
        paid = np.r_[train,dev]
        scaler = StandardScaler().fit(raw[train])
        features = scaler.transform(raw).astype(np.float32)
        # Fixed policy covariates match the prior benchmark-specific study.
        features = np.column_stack([features, np.tile([0.,11/13,0.],(len(features),1))]).astype(np.float32)
        folder = root/'weights'/budget
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, folder/'scaler.joblib')
        np.savez(folder/'split.npz',train=train,dev=dev)
        budgets[budget] = dict(train=len(train),dev=len(dev),total=len(paid),
                               train_groups={str(g):int((groups[train]==g).sum()) for g in sorted(set(groups))},
                               dev_groups={str(g):int((groups[dev]==g).sum()) for g in sorted(set(groups))})
        source_rates[budget] = dict(overall=float(y[paid].mean()),
                                   subjects={str(g):float(y[paid][groups[paid]==g].mean()) for g in sorted(set(groups))})
        trials = []
        for c in protocol['selection']['logistic_C_reference']:
            head = LogisticRegression(C=c*2015/len(train),max_iter=3000,tol=1e-5)
            head.fit(features[train],y[train])
            assert head.n_iter_.max()<3000
            metrics = score_metrics(y[dev],head.predict_proba(features[dev])[:,1],groups[dev])
            trial = dict(config_value=c,dev_subject_mae_pp=metrics['subject_mae_pp'],dev_macro_nll=metrics['macro_nll'])
            trials.append(trial)
            joblib.dump(head,folder/f'logistic_{c}.joblib')
        selections[budget] = {'logistic':{rule:select_trial(trials,rule) for rule in ['score','nll']}}
        fits[budget] = dict(logistic_trials=trials,mlp_trials=[])
        x, yy = torch.tensor(features,device='cuda'), torch.tensor(y,device='cuda',dtype=torch.float32)
        candidates = {}
        for decay in protocol['selection']['mlp_weight_decay']:
            for seed in protocol['seeds']:
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                model = mlp(features.shape[1]).cuda()
                optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=decay)
                for epoch in range(1,101):
                    model.train()
                    order = rng.permutation(train)
                    for offset in range(0,len(order),128):
                        indices = order[offset:offset+128]
                        optimizer.zero_grad(set_to_none=True)
                        loss = nn.functional.binary_cross_entropy_with_logits(model(x[indices]).squeeze(-1),yy[indices])
                        assert torch.isfinite(loss)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(),1.)
                        optimizer.step()
                    if epoch in protocol['selection']['checkpoint_epochs']:
                        model.eval()
                        with torch.inference_mode():
                            predicted = model(x[dev]).squeeze(-1).sigmoid().cpu().numpy().astype(float)
                        metric = score_metrics(y[dev],predicted,groups[dev])
                        state = {key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
                        path = folder/f'mlp_{decay}_e{epoch}_s{seed}.pt'
                        torch.save(state,path)
                        candidate = dict(config_value=decay,epoch=epoch,seed=seed,
                                         dev_subject_mae_pp=metric['subject_mae_pp'],dev_macro_nll=metric['macro_nll'])
                        fits[budget]['mlp_trials'].append(candidate)
                        candidates.setdefault((decay,epoch),[]).append(candidate)
                print(dict(stage='fit',budget=budget,weight_decay=decay,seed=seed),flush=True)
        averaged=[]
        for (decay,epoch), values in candidates.items():
            assert len(values)==3
            averaged.append(dict(config_value=decay,epoch=epoch,
                                 dev_subject_mae_pp=float(np.mean([v['dev_subject_mae_pp'] for v in values])),
                                 dev_macro_nll=float(np.mean([v['dev_macro_nll'] for v in values]))))
        selections[budget]['mlp']={rule:select_trial(averaged,rule) for rule in ['score','nll']}
        fits[budget]['mlp_mean_trials']=averaged
        del x,yy,model,optimizer
        torch.cuda.empty_cache()
    result=dict(completed_unix=time.time(),seconds=time.monotonic()-started,budgets=budgets,
                selections=selections,trials=fits,source_rates=source_rates,query_outcomes_read=False,
                source_arrays_sha256=sha(root/'source_arrays.npz'),
                weights_sha256={str(p.relative_to(root)):sha(p) for p in sorted((root/'weights').rglob('*')) if p.is_file()})
    write(root/'fit.json',result)
    commit()
    return result


def predict_all(root, protocol, commit):
    if (root/'prediction_lock.json').exists():
        return read(root/'prediction_lock.json')
    started=time.monotonic()
    fit=read(root/'fit.json')
    assert all(sha(root/path)==digest for path,digest in fit['weights_sha256'].items())
    raw=np.load(root/'query_features.npy').astype(np.float32)
    metadata=read(root/'query_metadata.json')
    groups=np.array([r['group'] for r in metadata])
    predictions={}
    for budget, choices in fit['selections'].items():
        folder=root/'weights'/budget
        scaler=joblib.load(folder/'scaler.joblib')
        x=np.column_stack([scaler.transform(raw),np.tile([0.,11/13,0.],(len(raw),1))]).astype(np.float32)
        for method,rules in choices.items():
            for rule, choice in rules.items():
                for seed in protocol['seeds']:
                    if method=='logistic':
                        head=joblib.load(folder/f"logistic_{choice['config_value']}.joblib")
                        p=head.predict_proba(x)[:,1]
                    else:
                        head=mlp(x.shape[1])
                        head.load_state_dict(torch.load(folder/f"mlp_{choice['config_value']}_e{choice['epoch']}_s{seed}.pt",map_location='cpu',weights_only=True))
                        head.eval()
                        with torch.inference_mode():
                            p=head(torch.tensor(x)).squeeze(-1).sigmoid().numpy().astype(float)
                    predictions[f'{budget}__{method}__{rule}__s{seed}']=p
        rates=fit['source_rates'][budget]
        predictions[f'{budget}__source_rate']=np.full(len(raw),rates['overall'])
        predictions[f'{budget}__source_subject_rate']=np.array([rates['subjects'].get(g,rates['overall']) for g in groups])
    assert all(np.isfinite(p).all() and len(p)==len(metadata) for p in predictions.values())
    np.savez(root/'predictions.npz',**predictions)
    result=dict(locked_unix=time.time(),seconds=time.monotonic()-started,methods=list(predictions),
                predictions_sha256=sha(root/'predictions.npz'),fit_sha256=sha(root/'fit.json'),
                features_sha256=sha(root/'query_features.npy'),query_outcomes_exist=False)
    assert not (root/'outcomes.npz').exists() and not (root/'generate_mmlu.json').exists() and not (root/'generate_gpqa.json').exists()
    write(root/'prediction_lock.json',result)
    commit()
    return result
