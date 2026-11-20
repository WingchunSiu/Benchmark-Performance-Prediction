"""Local synthetic checks: exact upstream scorer and second-pass label replay."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import random
import re
import tempfile

HERE = Path(__file__).resolve().parent
source = json.loads((HERE/'official_sources.json').read_text())
checks = {}
for name, info in source['files'].items():
    checks['pinned_bytes/'+name] = hashlib.sha256((HERE/'official'/name).read_bytes()).hexdigest()==info['sha256']

# Compile only the original pure functions, unchanged, to avoid local CUDA packages.
tree = ast.parse((HERE/'official/evaluate_from_local.py').read_text())
names = {'extract_answer','extract_again','extract_final','save_res'}
selected = ast.Module(body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names],type_ignores=[])
namespace = {'re':re,'random':random,'json':json}
exec(compile(selected,'unchanged_author_functions','exec'),namespace)
spec = importlib.util.spec_from_file_location('coverage_research',HERE/'research.py')
research = importlib.util.module_from_spec(spec); spec.loader.exec_module(research)

fixtures = [('the answer is (C)', 'C'), ('Answer: B','B'), ('I choose D.', 'D'), ('no selection',None)]
with contextlib.redirect_stdout(io.StringIO()):
    checks['author_extraction'] = all(namespace['extract_answer'](text)==expected for text,expected in fixtures)
with tempfile.TemporaryDirectory() as directory:
    records = [{'pred': None if i%3==0 else ('A' if i%2 else 'B'),
                'answer':'A','answer_index':0,'options':['one','two','three']} for i in range(31)]
    for seed in [0,42,12345,467110711]:
        random.seed(seed); before = research.json_state(random.getstate())
        namespace['save_res'](records,str(Path(directory)/'first.json'))
        _,correct,wrong = namespace['save_res'](records,str(Path(directory)/'second.json'))
        labels,after = research.replay_author_labels(records,before)
        checks['two_pass_replay/'+str(seed)] = (sum(labels)==correct and len(labels)-sum(labels)==wrong
                                               and after==research.json_state(random.getstate()))
result = {'checks':checks,'all_passed':all(checks.values()),'passed':sum(checks.values()),'total':len(checks)}
(HERE/'adapter_checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2)); assert result['all_passed']
