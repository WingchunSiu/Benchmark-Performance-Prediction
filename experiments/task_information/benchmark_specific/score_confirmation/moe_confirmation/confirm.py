"""Prospective new-item confirmation, one GPU stage at a time."""
import json
from pathlib import Path
import sys
import modal

HERE=Path(__file__).resolve().parent if modal.is_local() else Path('/root/score_confirmation/moe_confirmation')
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE))
import runner

app=modal.App('cs467-moe-independent-confirmation')
image=runner.image
volumes={**runner.volumes,'/scaled':modal.Volume.from_name('cs467-scaled-value-20261022')}
if modal.is_local():
    image=image.add_local_file(HERE.parents[4]/'experiments/task_information/information_channels/history_hashes.json',
                               '/root/protected_history_hashes.json')


@app.function(image=image,cpu=4,memory=16384,timeout=3600,volumes=volumes,
              max_containers=1,scaledown_window=2,retries=0)
def cpu(stage):
    import execution
    runner.data.reload()
    return getattr(execution,stage)(runner.data.commit)


@app.function(image=image,cpu=8,memory=49152,gpu='A100-80GB',timeout=10800,volumes=volumes,
              max_containers=1,single_use_containers=True,scaledown_window=2,retries=0)
def gpu(stage):
    import execution
    runner.data.reload()
    return getattr(execution,stage)(runner.data.commit)


@app.local_entrypoint()
def main(stage:str='pipeline'):
    stages=['prepare','extract','predict','generate_mmlu','generate_gpqa','evaluate'] if stage=='pipeline' else [stage]
    for name in stages:
        result=(gpu if name in ['extract','generate_mmlu','generate_gpqa'] else cpu).remote(name)
        (HERE/f'{name}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(stage=name,complete=True,summary={k:result[k] for k in
            ['seconds','query_counts','checks','official_scores','conclusion'] if k in result})),flush=True)
