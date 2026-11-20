"""Retrospective finite-population benchmark estimation; no new answers."""
import json
from pathlib import Path
import modal

LOCAL=Path(__file__).resolve().parent
app=modal.App('cs467-evaluation-efficiency-20261025')
volume=modal.Volume.from_name('cs467-public-outcomes-20261023')
image=(modal.Image.debian_slim(python_version='3.11').pip_install('numpy==2.2.6')
       .add_local_dir(LOCAL,'/root/pilot',ignore=['*.log','__pycache__']))

@app.function(image=image,cpu=2,memory=2048,timeout=600,retries=0,volumes={'/runs':volume})
def pilot():
    import numpy as np
    volume.reload()
    source=Path('/runs/cs467-robust-success-20261024-v1')
    out=Path('/runs/cs467-evaluation-efficiency-20261025-v2');out.mkdir(exist_ok=True)
    if (out/'results.json').exists():return json.loads((out/'results.json').read_text())
    with np.load(source/'metadata.npz') as a:metadata={k:a[k].copy() for k in a.files}
    pred=np.load(source/'fits/broad_all/predictions.npz')
    config={'source':'broad_all; fixed before this pilot','seed':4671025,'repeats':5000,'budgets':[50,100,200],
            'target':'Question-weighted mean of the finite historical outcome vector, not new stochastic rollouts or pass@k',
            'methods':['random sample mean','full prediction mean plus sample mean(y-p)','five prediction-quantile strata, proportional allocation','known-subject strata, minimum two observations per subject then proportional allocation; only when budget permits'],
            'revision':'Added subject-only sampling after v1 to check whether prediction adds value over existing metadata. No predictor changes.',
            'intervals':'Normal 1.96 standard-error intervals with finite-population correction; empirical coverage measured, no finite-sample coverage guarantee',
            'cost':'Reports answer-count efficiency only. Feature computation and predictor-training costs are excluded and must be added before claiming net savings.'}
    (out/'protocol.json').write_text(json.dumps(config,indent=2))
    result={'protocol':config,'evaluations':{}}
    for role in ['ood_test','id_test','math_test']:
        label_role='ood_test' if role=='math_test' else role
        with np.load(source/f'labels_{label_role}.npz') as a:y=a['y'].astype(float)
        p=pred[label_role].astype(float)
        g=metadata['subject'][metadata['role']==label_role]
        if role=='math_test':
            mask=np.isin(g,['mmlu:abstract_algebra','mmlu:college_mathematics','mmlu:high_school_statistics']);p=p[mask];y=y[mask];g=g[mask]
        N=len(y);truth=float(y.mean());res=y-p
        # Equal-size groups depend only on frozen predictions, never outcomes.
        groups=np.array_split(np.argsort(p,kind='stable'),5);weights=np.array([len(g)/N for g in groups])
        subject_groups=[np.flatnonzero(g==s) for s in sorted(set(g))];subject_weights=np.array([len(a)/N for a in subject_groups])
        entry={'N':N,'true_historical_mean':truth,'uncorrected_prediction_mean':float(p.mean()),
               'residual_variance_ratio':float(res.var(ddof=1)/y.var(ddof=1)),'budgets':{}}
        for budget in config['budgets']:
            rng=np.random.default_rng(config['seed']+budget)
            methods=['random','corrected','stratified']
            if budget>=2*len(subject_groups):methods.append('subject_only')
            estimates={k:[] for k in methods};cover={k:[] for k in estimates};widths={k:[] for k in estimates}
            alloc=np.floor(weights*budget).astype(int)
            for j in np.argsort(-(weights*budget-alloc))[:budget-alloc.sum()]:alloc[j]+=1
            assert alloc.sum()==budget and np.all(alloc>=2)
            if 'subject_only' in methods:
                remainder=(budget-2*len(subject_groups))*subject_weights
                subject_alloc=2+np.floor(remainder).astype(int)
                for j in np.argsort(-(remainder-np.floor(remainder)))[:budget-subject_alloc.sum()]:subject_alloc[j]+=1
                assert subject_alloc.sum()==budget and all(n<=len(a) for n,a in zip(subject_alloc,subject_groups))
            for _ in range(config['repeats']):
                idx=rng.choice(N,budget,replace=False)
                mean_y=float(y[idx].mean());mean_r=float(res[idx].mean())
                calculations={'random':(mean_y,(1-budget/N)*y[idx].var(ddof=1)/budget),
                              'corrected':(float(p.mean()+mean_r),(1-budget/N)*res[idx].var(ddof=1)/budget)}
                sm=0.;sv=0.
                for group,w,n in zip(groups,weights,alloc):
                    ix=rng.choice(group,int(n),replace=False)
                    sm+=w*y[ix].mean();sv+=w*w*(1-n/len(group))*y[ix].var(ddof=1)/n
                calculations['stratified']=(sm,sv)
                if 'subject_only' in methods:
                    sm=0.;sv=0.
                    for group,w,n in zip(subject_groups,subject_weights,subject_alloc):
                        ix=rng.choice(group,int(n),replace=False)
                        sm+=w*y[ix].mean();sv+=w*w*(1-n/len(group))*y[ix].var(ddof=1)/n
                    calculations['subject_only']=(sm,sv)
                for name,(estimate,var) in calculations.items():
                    half=1.96*np.sqrt(max(0,var));estimates[name].append(estimate);cover[name].append(abs(estimate-truth)<=half);widths[name].append(2*half)
            summary={}
            for name,values in estimates.items():
                a=np.asarray(values);mse=np.mean((a-truth)**2)
                equivalent_random_n=1/(mse/y.var(ddof=1)+1/N)
                summary[name]={'bias':float(a.mean()-truth),'rmse':float(np.sqrt(mse)),
                               'coverage_95_normal':float(np.mean(cover[name])),
                               'mean_interval_width':float(np.mean(widths[name])),
                               'equivalent_random_sample_n':float(equivalent_random_n)}
            entry['budgets'][str(budget)]=summary
        result['evaluations'][role]=entry
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'remote_pilot.py').write_bytes(Path('/root/pilot/remote_pilot.py').read_bytes())
    volume.commit();return result

@app.local_entrypoint()
def main():
    r=pilot.remote();(LOCAL/'results.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:v['budgets']['100'] for k,v in r['evaluations'].items()},indent=2))
