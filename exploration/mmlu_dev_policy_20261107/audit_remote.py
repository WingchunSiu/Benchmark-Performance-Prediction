"""Read-only audit of mapping failures; never export raw examples to local files."""
import json
import sys
import modal
if not modal.is_local(): sys.path.insert(0, '/root/research')
from remote import cpu, data

app=modal.App('cs467-mmlu-dev-mapping-audit-20261107')


@app.function(image=cpu,cpu=2,memory=8192,timeout=1800,volumes={'/runs':data})
def audit():
    import sys
    sys.path.insert(0,'/root/research')
    import research
    from choice_grader import boxed
    import numpy as np
    data.reload();root=research.ROOT;rr=research.rows();out=research.outputs()
    grades={g['index']:g for g in research.read(root/'grades.json')}
    rng=np.random.default_rng(research.config()['seed']+3);examples=[];counts={}
    for group in research.config()['subjects']:
        for style in research.config()['styles']:
            pairs=[(r['index'],j) for r in rr if r['group']==group and r['style']==style
                   for j,s in enumerate(grades[r['index']]['samples']) if not s['mapped']]
            counts[group+'/'+style]=len(pairs)
            if not pairs:continue
            for selected in rng.choice(len(pairs),size=min(2,len(pairs)),replace=False):
                i,j=pairs[int(selected)];r=rr[i];sample=out[i]['samples'][j]
                examples.append({'index':i,'qindex':r['qindex'],'sample':j,'group':group,'style':style,
                    'question':r['problem'][:1600],'reference_letter':chr(65+r['gold_index']),
                    'reference_content':r['choices'][r['gold_index']],'boxed_content':boxed(sample['text']),
                    'response_tail':sample['text'][-1400:]})
    result={'counts':counts,'selection':'At most two random unmapped outcomes per group/style, independent of predictor scores.',
            'examples':examples}
    research.write(root/'mapping_audit_examples.json',result);data.commit();return result


@app.local_entrypoint()
def main():
    print(json.dumps(audit.remote(),indent=2,allow_nan=False))
