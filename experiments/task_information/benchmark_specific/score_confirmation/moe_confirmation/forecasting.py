"""Frozen parent heads only: no fit, selection, calibration or model updates."""
from pathlib import Path
import numpy as np
from core import read,sha

SEEDS=[467,468,469]
BUDGETS=['128','2183']


def fingerprints(parent):
    fit=read(parent/'fit.json');reader=parent/'predictor_protocol';heads=read(reader/'heads.json')
    files={parent/'fit.json':sha(parent/'fit.json'),reader/'heads.json':sha(reader/'heads.json'),
           parent/'source_arrays.npz':fit['source_arrays_sha256']}
    for budget in BUDGETS:
        for suffix in ['scaler.joblib','split.npz']:
            key=f'weights/{budget}/{suffix}';files[parent/key]=fit['weights_sha256'][key]
        for method,rules in fit['selections'][budget].items():
            for choice in rules.values():
                names=([f"logistic_{choice['config_value']}.joblib"] if method=='logistic' else
                       [f"mlp_{choice['config_value']}_e{choice['epoch']}_s{s}.pt" for s in SEEDS])
                for name in names:
                    key=f'weights/{budget}/{name}';files[parent/key]=fit['weights_sha256'][key]
        tag=budget+'__aligned_existing';selection=heads['selection'][tag]
        for seed in SEEDS:
            names=[f'scaler_s{seed}.joblib',f"gate_c{selection['domain_moe']['gate_c']}_s{seed}.joblib"]
            names += [f"experts_c{selection[m]['c']}_s{seed}.joblib" for m in ['domain_moe','uniform_experts']]
            for name in names:
                key=f'heads/{tag}/{name}';files[reader/key]=heads['weights_sha256'][key]
    assert all(sha(path)==digest for path,digest in files.items()),'Frozen head artifact changed'
    return {str(path):digest for path,digest in files.items()}


def predict(parent,raw,groups,suites):
    import joblib
    import torch
    from debug_overestimation import heads as load_baselines,forecasts
    from reader_core import mixture
    torch.set_num_threads(4)
    fit=read(parent/'fit.json');reader=parent/'predictor_protocol';choices=read(reader/'heads.json')['selection']
    result={};diagnostics={}
    for budget in BUDGETS:
        scaler,models=load_baselines(parent,budget)
        baseline=forecasts(scaler.transform(raw).astype(np.float32),models)
        for name,values in baseline.items():
            for seed,pp in zip(SEEDS,values): result[f'{budget}__{name}__s{seed}']=pp
        folder=reader/'heads'/f'{budget}__aligned_existing';selection=choices[f'{budget}__aligned_existing']
        for seed in SEEDS:
            scaler=joblib.load(folder/f'scaler_s{seed}.joblib')
            xx=np.column_stack([scaler.transform(raw),np.tile([0,11/13,0],(len(raw),1))]).astype(np.float32)
            for method in ['domain_moe','uniform_experts']:
                choice=selection[method]
                experts=joblib.load(folder/f"experts_c{choice['c']}_s{seed}.joblib")
                ep=np.column_stack([m.predict_proba(xx)[:,1] for m in experts])
                if method=='domain_moe':
                    gate=joblib.load(folder/f"gate_c{choice['gate_c']}_s{seed}.joblib")
                    assert list(gate.classes_)==['chemistry','engineering','math']
                    gp=gate.predict_proba(xx)
                else: gp=np.full(ep.shape,1/3)
                name=f'{budget}__{method}__s{seed}';result[name]=mixture(ep,gp)
                diagnostics[name]={str(s):dict(mean_gate=gp[suites==s].mean(0).tolist(),
                    mean_expert_forecasts=ep[suites==s].mean(0).tolist()) for s in sorted(set(suites))}
        rates=fit['source_rates'][budget]
        result[budget+'__source_rate']=np.full(len(raw),rates['overall'])
        result[budget+'__source_subject_rate']=np.array([rates['subjects'].get(g,rates['overall']) for g in groups])
    assert len(result)==40
    assert all(len(v)==len(raw) and np.isfinite(v).all() and ((v>=0)&(v<=1)).all() for v in result.values())
    return result,diagnostics


def verify_parent_replay(parent):
    raw=np.load(parent/'aligned_readout/query_features.npy');meta=read(parent/'query_metadata.json')
    result,_=predict(parent,raw,np.array([m['group'] for m in meta]),np.array([m['suite'] for m in meta]))
    base=dict(np.load(parent/'aligned_readout/predictions.npz'))
    expert=dict(np.load(parent/'predictor_protocol/predictions.npz'));maximum=0.
    for name,pp in result.items():
        parts=name.split('__');budget,method=parts[:2]
        if method.startswith('source_'): expected=base[name]
        elif method in ['domain_moe','uniform_experts']:
            expected=expert[f'{budget}__aligned_existing__{method}__{parts[2]}']
        else:
            head,rule=method.rsplit('_',1);expected=base[f'{budget}__{head}__{rule}__{parts[2]}']
        delta=float(np.max(abs(pp-expected)));maximum=max(maximum,delta)
        assert np.allclose(pp,expected,atol=2e-6,rtol=0),(name,delta)
    return dict(vectors=40,questions=637,maximum_absolute_delta=maximum,all_match=True)
