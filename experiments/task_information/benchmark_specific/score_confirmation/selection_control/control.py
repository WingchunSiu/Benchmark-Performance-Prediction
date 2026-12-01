"""CPU-only matched-selection control; no new training or solver inference."""
import json
from pathlib import Path
import sys
import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/score_confirmation/selection_control')
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE))
import runner

app = modal.App('cs467-moe-matched-selection')


@app.function(image=runner.image,cpu=4,memory=16384,timeout=3600,
              max_containers=1,scaledown_window=2,retries=0,volumes=runner.volumes)
def cpu(stage):
    import sys
    sys.path.insert(0,'/root/score_confirmation/moe_confirmation')
    sys.path.insert(0,'/root/score_confirmation/selection_control')
    import selection_study
    runner.data.reload()
    return getattr(selection_study,stage)(runner.data.commit)


@app.local_entrypoint()
def main(stage:str='pipeline'):
    stages=['prepare','select','predict','evaluate'] if stage=='pipeline' else [stage]
    for name in stages:
        result=cpu.remote(name)
        (HERE/f'{name}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(stage=name,complete=True,summary={k:result[k] for k in
              ['seconds','choices','checks','conclusion'] if k in result})),flush=True)
