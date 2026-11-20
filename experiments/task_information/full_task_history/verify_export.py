"""Replay frozen checks; normalize NumPy scalar types for JSON export."""
import json
from pathlib import Path
import sys

import modal
if not modal.is_local():
    sys.path.insert(0, '/root/task_prediction')
import runner

app = modal.App('cs467-task-difficulty-verification')


@app.function(image=runner.image, cpu=4, memory=32768, timeout=3600,
              volumes=runner.volumes, retries=0, max_containers=1, scaledown_window=5)
def verify():
    import sys
    sys.path.insert(0, '/root/task_prediction')
    import study
    import scoring
    runner.data.reload()
    original_write = study.write

    def normalize(value):
        return json.loads(json.dumps(value, default=lambda item: item.item(), allow_nan=False))

    def json_safe_write(path, value):
        return original_write(path, normalize(value))

    study.write = json_safe_write
    result = normalize(scoring.verify(runner.data.commit))
    result['export_note'] = 'NumPy scalar booleans normalized for JSON; frozen training/scoring source and predictions unchanged.'
    original_write(study.root() / 'verification.json', result)
    runner.data.commit()
    return result


@app.local_entrypoint()
def main():
    result = verify.remote()
    Path(__file__).with_name('verify_execution.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
