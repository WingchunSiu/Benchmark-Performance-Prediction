"""Read-only operational summary; never read labels or expose raw predictions."""
import json
from pathlib import Path
import modal
app=modal.App('cs467-assessor-usage-20261114')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
@app.function(image=modal.Image.debian_slim(python_version='3.11'),volumes={'/runs':data},timeout=120,scaledown_window=5)
def usage():
    data.reload();R=Path('/runs/cs467-strong-assessor-20261114-v1');groups={}
    for path in (R/'responses').glob('*.json'):
        r=json.loads(path.read_text());condition=r['key'].split('_',1)[1]
        v=groups.setdefault(condition,{'completed':0,'fallbacks':0,'input_tokens':0,'output_tokens':0,'reasoning_tokens':0,'seconds':0,'usd':0})
        if not r['complete']:continue
        v['completed']+=1;v['fallbacks']+=int(r['fallback'] is not None)
        for k in ['input_tokens','output_tokens','reasoning_tokens','seconds']:v[k]+=r[k]
        v['usd']+=r['estimated_usd_uncached']
    return groups
@app.local_entrypoint()
def main():
    result=usage.remote();print(json.dumps(result))
    (Path(__file__).parent/'usage_monitor.json').write_text(json.dumps(result,indent=2)+'\n')
