"""Source-dev-only selection of the best actually trained MoE, without refitting."""
import json,sys
from pathlib import Path
import modal
HERE=Path(__file__).resolve().parent if modal.is_local() else Path('/root/score_confirmation/joint_training')
sys.path.insert(0,str(HERE))
import run_training as original
app=modal.App('cs467-joint-training-interpretation')

@app.function(image=original.image,cpu=4,memory=16384,timeout=1800,volumes=original.volumes,max_containers=1,scaledown_window=2,retries=0)
def diagnose():
    import joblib,numpy as np,torch
    import training as t
    t.check();torch.set_num_threads(4);f=t.read(t.ROOT/'fit.json');a=np.load(t.ROOT/'inputs.npz');p=t.read(t.HERE/'trained_only_protocol.json')
    rows=[r for r in f['fits']['full']['moe_averaged'] if r['epoch']>0]
    c=min(rows,key=lambda r:(r['score'],r['config']['id'],r['epoch']))
    warm=joblib.load(t.ROOT/'weights/full_logistic_c0.0001.joblib');qx=torch.tensor(a['qx']);vv=[]
    for seed in t.SEEDS:
        m=t.make_model('moe',c['config'],2051,.5,warm);path=t.ROOT/'weights'/f'full__moe__c{c["config"]["id"]}__s{seed}__e{c["epoch"]}.pt'
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));m.eval()
        with torch.inference_mode():vv.append(m(qx).numpy().astype(float))
    v=np.array(vv);np.savez(t.ROOT/'trained_only_predictions.npz',**{f's{seed}':x for seed,x in zip(t.SEEDS,v)})
    lock={'choice':c,'protocol_sha256':t.sha(t.HERE/'trained_only_protocol.json'),'runner_sha256':t.sha(t.HERE/'diagnose_trained.py'),
          'new_prediction_sha256':t.sha(t.ROOT/'trained_only_predictions.npz'),'query_outcomes_read_for_selection':False}
    t.write(t.ROOT/'trained_only_lock.json',lock);original.work.commit()
    y=np.r_[np.load(t.source.OLD/'outcomes.npz')['y'],np.load(t.source.FRESH/'outcomes.npz')['y'],np.load(t.source.CODE/'all_labels.npy')[a['code_query']]]
    fam=a['families'];cats=sorted(set(fam));pp=np.load(t.ROOT/'predictions.npz');baselines={m:np.array([pp[f'full__{m}__score__s{seed}'] for seed in t.SEEDS]) for m in ['logistic','mlp']}
    def stats(mat,ix):
        out={s:{'actual_percent':float(100*y[ix[fam[ix]==s]].mean()),'predicted_percent':float(100*mat[:,ix[fam[ix]==s]].mean()),
                'ae_pp':float(np.mean(100*abs(mat[:,ix[fam[ix]==s]].mean(1)-y[ix[fam[ix]==s]].mean())))} for s in cats}
        return float(np.mean([x['ae_pp'] for x in out.values()])),out
    ix=np.arange(len(y));mae,detail=stats(v,ix);per=[stats(x[None,:],ix)[0] for x in v]
    strata=[np.flatnonzero((a['cohorts']==c)&(a['qgroups']==g)) for c in sorted(set(a['cohorts'])) for g in sorted(set(a['qgroups'][a['cohorts']==c]))]
    rng=np.random.default_rng(4671203);boot={m:[] for m in baselines}
    for _ in range(2000):
        ii=np.concatenate([rng.choice(s,len(s),replace=True) for s in strata]);score,_=stats(v,ii)
        for name,mat in baselines.items():boot[name].append(score-stats(mat,ii)[0])
    paired={m:{'delta_pp':mae-stats(mat,ix)[0],'ci95':np.quantile(boot[m],[.025,.975]).tolist()} for m,mat in baselines.items()}
    result={'scope':p['status'],'choice':c,'primary_mae_pp':mae,'families':detail,'per_seed_primary_mae_pp':per,'paired':paired,
            'lock':lock,'new_fits':0,'new_solver_calls':0,'summary':{'primary_mae_pp':mae,'epoch':c['epoch'],'config':c['config'],'new_fits':0}}
    t.write(t.ROOT/'trained_only_diagnostic.json',result);original.work.commit();return result

@app.local_entrypoint()
def main():
    d=diagnose.remote();(HERE/'trained_only_diagnostic.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');print(json.dumps(d['summary']))
