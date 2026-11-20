"""Conservative numeric boxed-answer audit; preserves original labels."""
import json,re
from decimal import Decimal,InvalidOperation
from pathlib import Path
P=Path(__file__).resolve().parent
d=json.loads((P/'public_data.json').read_text());a=json.loads((P/'analysis.json').read_text())
def number(s):
 s=s.strip().replace(',','').replace('\\$','').replace('$','').replace(' ','')
 try: return Decimal(s) if re.fullmatch(r'-?\d+(\.\d+)?',s) else None
 except InvalidOperation:return None
out=[];fixed={}
for split in ['train','test']:
 fixed[split]=[]
 for i,r in enumerate(d[split]):
  ys=[]
  for k,s in enumerate(r['generated_solutions']):
   boxes=re.findall(r'\\boxed\{([^{}]*)\}',s['text']);pred=number(boxes[-1]) if boxes else None;truth=number(r['ground_truth']); y=s['score']
   if pred is not None and truth is not None:
    new=int(pred==truth)
    if new!=y:out.append(dict(split=split,index=i,sample=k,original=y,audited=new,ground_truth=r['ground_truth'],boxed=boxes[-1],tail=s['text'][-600:]))
    y=new
   ys.append(y)
  fixed[split].append(ys)
prior=sum(sum(ys)/len(ys) for ys in fixed['train'])/len(fixed['train']);metrics={}
for arm in ['zero','examples','prior']:
 ps=[prior]*16 if arm=='prior' else [r['p'] for r in a['forecast_'+arm]['results']]
 b=[sum((p-y)**2 for y in ys)/len(ys) for p,ys in zip(ps,fixed['test'])]
 metrics[arm]=dict(brier=sum(b)/len(b),without_case7=sum(v for i,v in enumerate(b) if i!=7)/15)
result=dict(discrepancies=out,corrected_train_prior=prior,corrected_test_success=sum(map(sum,fixed['test']))/80,metrics=metrics,scope='Only simple numeric final boxed outputs normalized; other outputs retain source labels. This is not a full symbolic grader. Prompts used original training labels, not these post-hoc corrections.')
(P/'label_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))
