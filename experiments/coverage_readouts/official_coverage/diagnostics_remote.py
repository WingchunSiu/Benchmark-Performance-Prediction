"""Read-only descriptive follow-up and additional integrity checks; no refitting."""
import json
from pathlib import Path
import modal

HERE=Path(__file__).resolve().parent
app=modal.App('cs467-official-coverage-diagnostics-20261107')
volume=modal.Volume.from_name('cs467-public-outcomes-20261023')
image=modal.Image.debian_slim(python_version='3.11').pip_install(
    'numpy==1.26.4','scipy==1.15.2','scikit-learn==1.6.1')


@app.function(image=image,cpu=2,memory=8192,timeout=1800,volumes={'/runs':volume})
def diagnostics():
    import hashlib,re,unicodedata,time
    from collections import Counter
    import numpy as np
    from scipy.special import expit,logsumexp
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    root=Path('/runs/cs467-official-coverage-20261107-v1')
    read=lambda p:json.loads(Path(p).read_text())
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    canonical=lambda s:re.sub(r'\s+','',unicodedata.normalize('NFKC',s)).casefold()
    rr=[json.loads(s) for s in (root/'records.jsonl').open()]
    manifest=read(root/'manifest.json'); c=read(root/'code/protocol.json'); checks={}; reserved=set()
    for p,h in manifest['reserve_sources'].items():
        checks['reserve_unchanged/'+p]=sha(p)==h
        for line in Path(p).open():
            value=json.loads(line); reserved.add(canonical(value.get('stem',value.get('problem',''))))
    checks['selected_reserve_stems_disjoint']=all(canonical(r['official']['question']) not in reserved for r in rr)
    checks['exact_role_counts']=dict(Counter(r['role']+'/'+r['official']['category'] for r in rr))==manifest['counts']
    roles=np.array([r['role'] for r in rr]); cats=np.array([r['official']['category'] for r in rr])
    result={'kind':'Descriptive follow-up; fixed heads; no selection or refitting',
            'created_unix':time.time(),'solvers':{},'checks':checks}

    def metric(y,z):
        p=expit(z); logits=np.stack([np.zeros_like(z),z],axis=1)
        nll=logsumexp(logits,axis=1)-y*z
        return {'n':len(y),'success_rate':float(y.mean()),'predicted':float(p.mean()),
                'bias_pp':float(100*(p-y).mean()),'nll':float(nll.mean()),
                'auroc':float(roc_auc_score(y,z)) if 0<y.mean()<1 else None}

    for solver in c['solvers']:
        dest=root/solver; assert (dest/'complete.json').exists()
        yy=np.full(len(rr),np.nan); unparsed=np.zeros(len(rr),dtype=bool)
        for p in (dest/'labels').glob('*.json'):
            value=read(p); yy[value['indices']]=value['labels']
            outputs=read(dest/'answers'/p.name)
            unparsed[value['indices']]=[not o['pred'] for o in outputs]
        assert np.isfinite(yy).all()
        pp=[json.loads(line) for line in (dest/'prompts.jsonl').open()]
        lengths=np.array([len(p['tokens']) for p in pp]); zz=np.load(dest/'logits.npz')
        fit=read(dest/'fit.json'); output={'rates':{},'methods':{},'error_groups':{}}
        for recipe,info in fit['recipes'].items():
            for method,details in info['methods'].items():
                checks[solver+'/frozen_fit/'+recipe+'/'+method]=sha(dest/'fits'/f'{recipe}__{method}.joblib')==details['fit_sha256']
        for role in ['train','dev','test']:
            output['rates'][role]={}
            for cat in sorted(set(cats[roles==role])):
                use=(roles==role)&(cats==cat)
                output['rates'][role][cat]={'n':int(use.sum()),'successes':int(yy[use].sum()),
                                          'rate':float(yy[use].mean()),'unparsed':int(unparsed[use].sum())}
        for key in zz.files:
            recipe,method=key.split('__'); train=np.array([recipe in r['recipes'] for r in rr])
            output['methods'][key]={'own_training':metric(yy[train],zz[key][train]),
                'dev':{cat:metric(yy[(roles=='dev')&(cats==cat)],zz[key][(roles=='dev')&(cats==cat)]) for cat in c['dev']},
                'test':{cat:metric(yy[(roles=='test')&(cats==cat)],zz[key][(roles=='test')&(cats==cat)]) for cat in c['test']}}
            test=roles=='test'; expected=read(root/'evaluation.json')['solvers'][solver]['methods'][key]['overall']['nll']
            checks[solver+'/independent_nll/'+key]=abs(metric(yy[test],zz[key][test])['nll']-expected)<1e-10
            if method=='final_logistic':
                p=expit(zz[key]); ii=np.where(test)[0]
                ll=logsumexp(np.stack([np.zeros(len(ii)),zz[key][ii]],axis=1),axis=1)-yy[ii]*zz[key][ii]
                hardest=ii[np.argsort(ll)[-40:]]
                output['error_groups'][recipe]={'selection':'40 largest fixed-head test log losses, descriptive only',
                    'category_counts':dict(Counter(cats[hardest])),'successes':int(yy[hardest].sum()),
                    'mean_probability':float(p[hardest].mean()),'mean_prompt_tokens':float(lengths[hardest].mean()),
                    'official_unparsed_fallbacks':int(unparsed[hardest].sum())}
        # Descriptive decomposition, added before inspecting primary NLL effects.
        # It does not fit or change any predictor.
        output['coverage_shift']={}
        for method in c['heads']:
            a=zz['math_only__'+method]; b=zz['mixed__'+method]; use=roles=='test'
            output['coverage_shift'][method]={
                'test_rank_correlation':float(spearmanr(a[use],b[use]).statistic) if method!='training_constant' else None,
                'train_rate_change_pp':100*(fit['recipes']['mixed']['training_rate']-fit['recipes']['math_only']['training_rate']),
                'categories':{cat:{'forecast_change_pp':float(100*(expit(b[(roles=='test')&(cats==cat)])-expit(a[(roles=='test')&(cats==cat)])).mean()),
                                   'math_bias_pp':output['methods']['math_only__'+method]['test'][cat]['bias_pp'],
                                   'mixed_bias_pp':output['methods']['mixed__'+method]['test'][cat]['bias_pp']}
                              for cat in c['test']}}
        result['solvers'][solver]=output
    result['all_passed']=all(checks.values()); result['passed']=sum(checks.values()); result['total']=len(checks)
    assert result['all_passed']
    (root/'diagnostics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n'); volume.commit()
    return result


@app.local_entrypoint()
def main():
    result=diagnostics.remote()
    (HERE/'diagnostics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'checks':result['total'],'all_passed':result['all_passed']},indent=2))
