import json
from pathlib import Path
import modal
app=modal.App('cs467-midterm-audit-20261027')
v=modal.Volume.from_name('cs467-public-outcomes-20261023')
image=modal.Image.debian_slim(python_version='3.11').pip_install('numpy==2.2.6')
@app.function(image=image,cpu=2,memory=4096,timeout=600,volumes={'/runs':v})
def audit():
 import numpy as np
 v.reload()
 root=Path('/runs/cs467-multilayer-success-20261025-v1'); source=Path('/runs/cs467-robust-success-20261024-v1')
 with np.load(root/'metadata.npz') as f:m={k:f[k] for k in f.files}
 counts={}
 for role in sorted(set(m['role'])):
  with np.load(source/f'labels_{role}.npz') as f:y=f['y'];ids=f['ids'];assert np.array_equal(ids,m['ids'][m['role']==role])
  counts[role]={'n':len(y),'success':int(y.sum()),'failure':int(len(y)-y.sum())}
 with np.load(source/'labels_development.npz') as f:y=f['y']
 with np.load(root/'fits/layer24/predictions.npz') as f:p=f['development']
 sel=np.random.default_rng(4671027).choice(len(y),size=40,replace=False)
 ids=m['ids'][m['role']=='development'];subjects=m['subject'][m['role']=='development']
 with Path('/runs/cs467-public-outcomes-qwen3-20261023-v1/records.jsonl').open() as f:records={r['index']:r for r in map(json.loads,f)}
 examples=[]
 for j in sel:
  r=records[int(ids[j])]
  examples.append({'index':int(ids[j]),'source_index':r.get('source_index'),'subject':str(subjects[j]),'p':float(p[j]),'y':int(y[j]),'wrong_at_half':bool((p[j]>=.5)!=y[j]),'problem':r['problem']})
 result={'seed':4671027,'sample_size':40,'counts':counts,'sample_success':int(y[sel].sum()),'sample_wrong_at_half':int(np.sum((p[sel]>=.5)!=y[sel])),'examples':examples}
 out=Path('/runs/cs467-midterm-audit-20261027-v1');out.mkdir(exist_ok=True);(out/'audit.json').write_text(json.dumps(result,indent=2));v.commit();return result
@app.function(image=image,cpu=2,memory=4096,timeout=600,volumes={'/runs':v})
def inspect_errors():
 v.reload()
 a=json.loads(Path('/runs/cs467-midterm-audit-20261027-v1/audit.json').read_text())
 errors={int(e['source_index'].split(':')[1]):e for e in a['examples'] if e['wrong_at_half']}
 paths=list(Path('/runs/gcm-audit-v1/raw_cache').rglob('graded_dataset_generations.jsonl'))
 results=[]
 for path in paths:
  if 'Qwen3-8B' not in str(path) or 'Trivia' in str(path):continue
  with path.open() as f:
   for i,line in enumerate(f):
    if i in errors:
     r=json.loads(line);results.append({'source_row':i,'p':errors[i]['p'],'reference':r['correct_answer'],'response_tail':r['cleaned_model_completion'][-1800:]})
 return {'files_found':len(paths),'examples':results}
@app.local_entrypoint()
def main(stage:str="audit"):
 if stage=="errors":
  print(json.dumps(inspect_errors.remote(),indent=2));return
 r=audit.remote()
 Path(__file__).with_name('aggregate.json').write_text(json.dumps({k:v for k,v in r.items() if k!='examples'},indent=2))
 print(json.dumps({**{k:v for k,v in r.items() if k!='examples'},'errors':[e for e in r['examples'] if e['wrong_at_half']]},indent=2))
