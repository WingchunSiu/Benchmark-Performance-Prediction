"""At the first committed chunk, stop our job and resize by compute only."""
import hashlib,json,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def main():
    first=ROOT/'rollouts/train_0000.json'
    while not first.exists():time.sleep(2)
    meta=json.loads(first.read_text())
    # No outcome labels or generated answer text are read for this decision.
    subprocess.run(['modal','app','stop','ap-Jkkg1VOpQev8pLAUWzcfyS'],check=True)
    archive=ROOT/'original_larger_plan';archive.mkdir(exist_ok=True)
    for name in ['protocol.json','manifest.json','records.jsonl','prompts.jsonl']:shutil.copyfile(ROOT/name,archive/name)
    p=json.loads((ROOT/'protocol.json').read_text())
    old=p['splits'];p['splits']={'train':{'questions':256,'samples':2},'validation':{'questions':64,'samples':2},'test':{'questions':128,'samples':4}}
    p['timing']='Original formal protocol preceded MMLU-Pro generation. Dataset size amended by first-chunk compute only, before reading any formal labels, validation outcomes, or test outcomes. The original plan is archived; model, sampling and learning rules are unchanged.'
    temporary=ROOT/'protocol.updated.json';temporary.write_text(json.dumps(p,indent=2));temporary.replace(ROOT/'protocol.json')
    amendment={'utc':datetime.now(timezone.utc).isoformat(),'reason':'First 128-answer batch wall time is much longer than expected; keep strong model and long reasoning, reduce initial dataset size.','original_splits':old,'new_splits':p['splits'],'observed_generation_seconds':meta['generation_seconds'],'observed_output_tokens':meta['output_tokens'],'formal_labels_read':False,'original_protocol_sha256':hashlib.sha256((archive/'protocol.json').read_bytes()).hexdigest()}
    (ROOT/'budget_amendment.json').write_text(json.dumps(amendment,indent=2))
    result=subprocess.run([sys.executable,'prepare_mmlu.py'],cwd=ROOT)
    if result.returncode:raise SystemExit(result.returncode)
    records={r['index']:r for r in map(json.loads,(ROOT/'records.jsonl').read_text().splitlines())}
    for path in (ROOT/'rollouts').glob('train_*.jsonl'):
        for row in map(json.loads,path.read_text().splitlines()):assert records[row['index']]['split']=='train'
    with (ROOT/'formal_fit_generation_resized.log').open('w') as log:
        result=subprocess.run(['modal','run','compute_modal.py','--stage','fit'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    print(json.dumps({'resized_fit_returncode':result.returncode}),flush=True)
    raise SystemExit(result.returncode)

if __name__=='__main__':main()
