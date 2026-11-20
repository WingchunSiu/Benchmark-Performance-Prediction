import json
from pathlib import Path
import modal
app=modal.App('cs467-balanced-math-review-20261027')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
image=modal.Image.debian_slim(python_version='3.11').pip_install('numpy==2.2.6','math-verify[antlr4_13_2]==0.8.0')
@app.function(image=image,cpu=2,memory=4096,timeout=600,volumes={'/runs':data})
def review():
 import numpy as np
 from math_verify import parse
 data.reload();root=Path('/runs/cs467-balanced-math-20261027-v2')
 if not (root/'summary.json').exists():return {'status':'not_ready'}
 records={r['index']:r for r in map(json.loads,(root/'records.jsonl').open())};outputs={r['index']:r for r in map(json.loads,(root/'rollouts.jsonl').open())};grades=json.loads((root/'grades.json').read_text())
 rng=np.random.default_rng(4671028);items=[]
 for r in grades:
  for j,s in enumerate(r['samples']):items.append((r['index'],j,s))
 selected=[]
 for key,predicate in [('success',lambda s:s['correct']),('complete_failure',lambda s:not s['correct'] and not s['truncated']),('truncated',lambda s:s['truncated'])]:
  group=[x for x in items if predicate(x[2])]
  for pos in rng.choice(len(group),min(4,len(group)),replace=False):
   i,j,g=group[int(pos)];r=records[i];o=outputs[i]['samples'][j]
   selected.append({'group':key,'index':i,'sample':j,'source':r['source'],'level':r['level'],'question':r['problem'][:800],'gold_parsed':[str(x) for x in parse(r['gold'])],'grade':g,'response_tail':o['text'][-1000:]})
 (root/'manual_review_sample.json').write_text(json.dumps(selected,indent=2));data.commit();return {'examples':selected}
@app.local_entrypoint()
def main():print(json.dumps(review.remote(),indent=2))
