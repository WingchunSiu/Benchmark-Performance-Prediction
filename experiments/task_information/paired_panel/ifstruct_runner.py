"""Audit a proposed untouched IF source; no scoring, fit, split selection or raw export."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/task_audit')
REVISION = '73e03a6d3a8508357ba430675a106d4887abedf3'
SOURCE = f'https://raw.githubusercontent.com/Liquid4All/ifstruct/{REVISION}/data/test.jsonl'
PROTECTED = Path('/runs/cs467-general-task-prediction-20261119-v1/design/data_manifest.json')
OUTPUT = Path('/runs/cs467-ifstruct-readiness-20261119-v1')
app = modal.App('cs467-ifstruct-readiness')
volume = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('scikit-learn==1.6.1', 'numpy==2.2.6', 'scipy==1.15.2')
         .env({'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'}))
if modal.is_local():
    image = (image.add_local_file(HERE / 'audit.py', '/root/task_audit/audit.py')
             .add_local_file(HERE / 'near_audit.py', '/root/task_audit/near_audit.py')
             .add_local_file(HERE.parent / 'full_task_history' / 'protocol.json', '/root/protected_protocol.json'))


def inventory(source, protected):
    from audit import canonical
    from near_audit import compare

    sha = hashlib.sha256()
    prompts, seeds = {}, set()
    exact, schema_hashes = set(), set()
    types, formats, by_type_unique = Counter(), Counter(), Counter()
    for line in source:
        sha.update(line)
        row = json.loads(line)
        seed, prompt = row['seed'], row['prompt']
        assert seed not in seeds and prompt.strip()
        seeds.add(seed)
        types[row['entity_type']] += 1
        formats[row['output_format']] += 1
        schema_hashes.add(hashlib.sha256(json.dumps(row['json_schema'], sort_keys=True).encode()).hexdigest())
        key = canonical(prompt)
        if key in protected:
            exact.add(key)
        if key not in prompts:
            by_type_unique[row['entity_type']] += 1
        prompts[key] = prompt
    assert len(seeds) == 2000
    coverage, flags = compare(protected, {'ifstruct': {k: v for k, v in prompts.items() if k not in exact}})
    return {'source': SOURCE, 'revision': REVISION, 'source_sha256': sha.hexdigest(),
            'records': len(seeds), 'unique_canonical_prompts': len(prompts), 'exact_protected_matches': len(exact),
            'protected_catalog_unique': len(protected), 'lexical_overlap': coverage['ifstruct'],
            'entity_types': dict(sorted(types.items())), 'entity_types_unique_prompts': dict(sorted(by_type_unique.items())),
            'unique_exact_schema_objects': len(schema_hashes), 'formats': dict(sorted(formats.items())),
            'labels_read_or_generated': False, 'split_selected': False,
            'limits': 'Only lexical screening against the current protected manifest. Entity labels and schema objects used for inventory, not model inputs. Counts do not establish independence or suitability for the target policy.'}, flags


@app.function(image=image, volumes={'/runs': volume}, cpu=2, memory=4096, timeout=420,
              scaledown_window=5, retries=0)
def screen():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(HERE))
    from near_audit import digest, protected_catalog

    volume.reload()
    path_hints = Path('/root/protected_protocol.json')
    protected = protected_catalog(json.loads(PROTECTED.read_text()), json.loads(path_hints.read_text()))
    with urlopen(SOURCE, timeout=60) as source:
        report, flags = inventory(source, protected)
    report['protected_manifest_sha256'] = digest(PROTECTED)
    report['path_hints_sha256'] = digest(path_hints)
    report['screen_code_sha256'] = digest(HERE / 'near_audit.py')
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for path, obj in [('ifstruct_audit.json', report), ('ifstruct_review_ids.json', flags)]:
        (OUTPUT / path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    volume.commit()
    return report


@app.local_entrypoint()
def main():
    report = screen.remote()
    (HERE / 'ifstruct_audit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: report[k] for k in ('records', 'unique_canonical_prompts', 'exact_protected_matches',
                     'lexical_overlap', 'unique_exact_schema_objects', 'formats')}, indent=2))
