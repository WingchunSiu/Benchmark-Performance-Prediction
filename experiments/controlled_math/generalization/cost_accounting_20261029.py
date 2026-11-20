"""Read cached cloud records; return only aggregates and benchmark a CPU head fit."""
import json
from pathlib import Path
import modal
import remote_run
app=modal.App('cs467-cost-accounting-20261029')
@app.function(image=remote_run.cpu,cpu=6,memory=16384,timeout=300,volumes={'/runs':remote_run.data})
def account():
 import numpy as np,joblib,time
 from sklearn.base import clone
 from threadpoolctl import threadpool_limits
 threadpool_limits(6)
 result={}
 for run in ['cs467-data-quality-20261028-v1','cs467-generalization-eval-20261028-v1']:
  root=Path('/runs')/run;rows=list(map(json.loads,(root/'records.jsonl').open()));outputs={}
  for shard in range(4):
   for path in (root/f'shard_{shard}').glob('batch_*.jsonl'):
    for row in map(json.loads,path.open()):outputs[row['index']]=row
  groups={role:[r['index'] for r in rows if r['role']==role] for role in sorted({r['role'] for r in rows})}
  if 'data-quality' in run:
   for name in ['mixed','all_data_final']:groups[name]=np.load(root/f'fits/{name}/train_indices.npy').tolist()
  result[run]={}
  for group,indices in groups.items():
   prompt=sum(rows[i]['prompt_tokens'] for i in indices);generated=sum(s['tokens'] for i in indices for s in outputs[i]['samples']);answers=sum(len(outputs[i]['samples']) for i in indices)
   prompt_per_answer=sum(rows[i]['prompt_tokens']*len(outputs[i]['samples']) for i in indices)
   result[run][group]=dict(questions=len(indices),answers=answers,prompt_tokens_once=prompt,prompt_tokens_per_answer=prompt_per_answer,generated_tokens=generated,mean_generated_tokens=generated/answers,approx_dense_forward_flops_generation=16e9*(generated+prompt_per_answer),approx_dense_forward_flops_features=16e9*prompt)
 root=Path('/runs/cs467-data-quality-20261028-v1');h=np.load(root/'features.npy');gg=json.loads((root/'grades.json').read_text());y=np.array([g['successes']/g['n'] for g in gg]);timings={}
 for name in ['mixed','all_data_final']:
  fitted=joblib.load(root/f'fits/{name}/model.joblib');ix=np.load(root/f'fits/{name}/train_indices.npy');x=fitted['transform'].transform(h[ix,0 if name=='mixed' else 1].astype(np.float32));xx=np.concatenate([x,x]);yy=np.r_[np.ones(len(ix)),np.zeros(len(ix))];weights=np.r_[y[ix],1-y[ix]]
  head=clone(fitted['head']);start=time.perf_counter();head.fit(xx,yy,sample_weight=weights);elapsed=time.perf_counter()-start
  timings[name]=dict(cpu_fit_seconds=elapsed,cpu_threads=6,parameters=head.coef_.size+head.intercept_.size,iterations=head.n_iter_.tolist(),C=head.C)
 result['cpu_head_fit']=timings
 return result
@app.local_entrypoint()
def main():
 r=account.remote();(Path(__file__).parent/'cost_accounting_20261029.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
