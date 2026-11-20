"""Record an operational-only credential mount fix before any benchmark API call."""
from pathlib import Path
import json,hashlib
import modal
app=modal.App('cs467-assessor-runtime-repair-20261114')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
@app.function(image=modal.Image.debian_slim(python_version='3.11'),volumes={'/runs':data},timeout=120)
def repair(source,local_hashes):
    import time
    data.reload();R=Path('/runs/cs467-strong-assessor-20261114-v1')
    assert not list((R/'responses').glob('*.json'))
    assert not (R/'infer.json').exists()
    m=json.loads((R/'manifest.json').read_text());old=m['code_sha256']
    assert {k:v for k,v in old.items() if k!='remote.py'}=={k:v for k,v in local_hashes.items() if k!='remote.py'}
    new=hashlib.sha256(source.encode()).hexdigest();assert new==local_hashes['remote.py']
    (R/'manifest_before_runtime_fix.json').write_bytes((R/'manifest.json').read_bytes())
    (R/'code/remote_before_runtime_fix.py').write_bytes((R/'code/remote.py').read_bytes())
    change={'time_unix':time.time(),'file':'remote.py','before_sha256':old['remote.py'],'after_sha256':new,
            'reason':'Consistent Secret dependency in local/remote Modal function definitions. No benchmark requests or responses existed.',
            'prepared_inputs_unchanged':True}
    m['runtime_amendments']=[change];m['code_sha256']['remote.py']=new
    (R/'code/remote.py').write_text(source);(R/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    (R/'runtime_repair.json').write_text(json.dumps(change,indent=2)+'\n');data.commit();return change
@app.local_entrypoint()
def main():
    R=Path(__file__).parent
    hashes={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['core.py','remote.py','protocol.json','DESIGN.md']}
    result=repair.remote((R/'remote.py').read_text(),hashes)
    (R/'runtime_repair.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
