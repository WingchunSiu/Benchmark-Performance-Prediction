import json
import sys
from pathlib import Path
import modal
if not modal.is_local():sys.path.insert(0,'/root/research')
from remote import cpu,data

app=modal.App('cs467-mmlu-format-sensitivity-20261107')


@app.function(image=cpu,cpu=2,memory=8192,timeout=1800,volumes={'/runs':data,'/cache':modal.Volume.from_name('cs467-self-success-cache')})
def run(stage):
    sys.path.insert(0,'/root/research')
    import research,format_audit
    data.reload()
    if stage=='examples':return research.read(research.ROOT/'format_audit_examples.json')
    return format_audit.run(data.commit)


@app.local_entrypoint()
def main(stage:str='run', limit:int=12):
    result=run.remote(stage)
    if stage=='examples':
        chosen=[];seen=set()
        for item in result:
            key=(item['dataset'],item['group'])
            if key not in seen:chosen.append(item);seen.add(key)
        for item in result:
            if item not in chosen and len(chosen)<limit:chosen.append(item)
        print(json.dumps(chosen[:limit],indent=2));return
    Path(__file__).with_name('format_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({name:{key:{k:r[k] for k in ['strict_success','format_tolerant_success','unmapped','recovered_correct','removed_correct']}
                           for key,r in data['panels'].items()} for name,data in result['datasets'].items()},indent=2))
