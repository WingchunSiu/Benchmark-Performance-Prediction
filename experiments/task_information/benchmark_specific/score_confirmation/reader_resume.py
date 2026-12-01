"""Resume heads after a timing-variable NameError; preserve all registered sources.

The executed one-line correction and its original source are archived on Modal
before fitting. The frozen protocol, training, selection and evaluation are unchanged.
"""
import json
import hashlib
import sys
import time
import modal
if not modal.is_local():
    sys.path.insert(0, '/root/score_confirmation')
import reader_experiment as original
import runner

app = modal.App('cs467-predictor-protocol-timing-fix')


def amended_context():
    from core import read, write, sha
    root, dest, protocol = original.context()
    text = (runner.HERE / 'reader_heads.py').read_text()
    before = 'seconds=time.monotonic()-begin,'
    after = 'seconds=time.monotonic()-beginning,'
    assert text.count(before) == 1 and text.count(after) == 0
    fixed = text.replace(before, after)
    folder = dest / 'implementation_amendment'
    folder.mkdir(exist_ok=True)
    hashes = dict(original_source=hashlib.sha256(text.encode()).hexdigest(),
                  executed_source=hashlib.sha256(fixed.encode()).hexdigest(),
                  resume_runner=sha(runner.HERE / 'reader_resume.py'))
    registration = read(dest / 'registration.json')
    assert hashes['original_source'] == registration['code_sha256']['reader_heads.py']
    path = folder / 'record.json'
    if path.exists():
        assert read(path)['hashes'] == hashes
    else:
        assert not (dest / 'heads.json').exists() and not (dest / 'evaluation.json').exists()
        (folder / 'reader_heads_original.py').write_text(text)
        (folder / 'reader_heads_executed.py').write_text(fixed)
        write(path, dict(recorded_unix=time.time(), hashes=hashes,
              failed_app='ap-Zan03feZDXUZgYLJ8zD6Dz',
              error="NameError: name 'begin' is not defined, reader_heads.py:125",
              replacement=dict(before=before, after=after),
              scope='Timing output only. Reuse completed readers; refit unfinished head cells. No target evaluation occurred before the failure.'))
        runner.data.commit()
    namespace = dict(__name__='reader_heads_timing_fix', __file__=str(folder / 'reader_heads_executed.py'))
    exec(compile(fixed, namespace['__file__'], 'exec'), namespace)
    return root, dest, protocol, namespace


@app.function(image=runner.image, cpu=8, memory=49152, gpu='A100-80GB', timeout=7200,
              volumes=runner.volumes, max_containers=1, single_use_containers=True, scaledown_window=2, retries=0)
def heads():
    root, dest, protocol, functions = amended_context()
    return functions['fit_predict'](root, dest, protocol, runner.data.commit)


@app.function(image=runner.image, cpu=4, memory=16384, timeout=1800,
              volumes=runner.volumes, max_containers=1, scaledown_window=2, retries=0)
def evaluate():
    root, dest, protocol, functions = amended_context()
    return functions['evaluate'](root, dest, protocol, runner.data.commit)


@app.local_entrypoint()
def main():
    for name, function in [('heads', heads), ('evaluate', evaluate)]:
        result = function.remote()
        (runner.HERE / f'reader_{name}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(json.dumps(dict(stage=name, complete=True, summary={k:result[k] for k in ['seconds','checks'] if k in result})), flush=True)
