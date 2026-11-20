"""Sequential stages for this foreground research task; no scheduled jobs."""
import argparse,json,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def status(stage,state,**extra):
    row={'stage':stage,'state':state,'utc':datetime.now(timezone.utc).isoformat(),**extra}
    (ROOT/'pipeline_status.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)

def fit_ready():
    p=json.loads((ROOT/'protocol.json').read_text())
    for split in ['train','validation']:
        try:
            count=sum(m['samples'] for path in (ROOT/'rollouts').glob(split+'_*.json') for m in [json.loads(path.read_text())])
        except json.JSONDecodeError:
            # The generator may still be writing its local completion metadata.
            return False
        if count!=p['splits'][split]['questions']*p['splits'][split]['samples']:return False
    apps=json.loads(subprocess.check_output(['modal','app','list','--json'],text=True))
    return all(a['State']=='stopped' for a in apps if a['Description']=='cs467-qwen3-future-pilot')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['analysis','test'],required=True);args=ap.parse_args()
    if args.stage=='analysis':
        status('fit_generation','waiting')
        while not fit_ready():time.sleep(15)
        commands=[('grade_fit',[sys.executable,'grade_outputs.py','--split','fit']),('extract_fit',['modal','run','extract_modal.py','--stage','fit']),('fit_predictors',[sys.executable,'fit_predictors.py','--stage','fit'])]
    else:
        assert (ROOT/'LOCK.json').exists()
        commands=[('generate_test',['modal','run','compute_modal.py','--stage','test']),('extract_test',['modal','run','extract_modal.py','--stage','test']),('predict_test',[sys.executable,'fit_predictors.py','--stage','predict']),('grade_test',[sys.executable,'grade_outputs.py','--split','test']),('evaluate',[sys.executable,'fit_predictors.py','--stage','evaluate']),('integrity',[sys.executable,'verify_integrity.py']),('report',[sys.executable,'make_report.py'])]
    for name,command in commands:
        status(name,'running');log=ROOT/(name+'.log')
        with log.open('w') as out:
            result=subprocess.run(command,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
        if result.returncode:
            status(name,'failed',returncode=result.returncode,log=str(log));raise SystemExit(result.returncode)
        status(name,'completed',log=str(log))
    status(args.stage,'completed')

if __name__=='__main__':main()
