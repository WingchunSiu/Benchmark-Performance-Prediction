"""Aggregate audit and plot data. Raw examples and label arrays stay on Modal."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from normalization import boxed, candidate_comparison, family

OLD = Path('/runs/cs467-data-quality-20261028-v1')
LATEST = Path('/runs/cs467-evaluation-20261106-v1')
DEST = Path('/runs/cs467-grading-audit-20261106-v1')


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit(commit):
    import numpy as np
    from math_verify import parse, verify
    from normalization import degree_amount

    # Integration controls for the exact reference-parser failures and near misses.
    assert not verify(parse(r'\boxed{\text{H, E}}'), parse(r'\boxed{H, E}'))
    assert not verify(parse(r'\boxed{30^\circ.}'), parse(r'\boxed{30^\circ}'))
    assert verify(parse(r'\boxed{30}'), parse(r'\boxed{30}'))
    assert not verify(parse(r'\boxed{30}'), parse(r'\boxed{15}'))
    assert degree_amount(r'\boxed{30^\circ C}', allow_bare=True) is None
    protected = [OLD/'records.jsonl', OLD/'grades.json', OLD/'fits/all_data_final/prediction.npy',
                 OLD/'fits/all_data_final/model.joblib']
    hashes = {str(p): sha(p) for p in protected}
    records = [json.loads(s) for s in (OLD/'records.jsonl').open()]
    grades = {g['index']: g for g in read(OLD/'grades.json')}
    excluded = set(read(OLD/'quality_decisions.json')['exclude_training_indices'])
    selected = [r for r in records if r['role'] in ['train', 'dev_id', 'dev_ood'] and r['index'] not in excluded]
    outputs = {}
    wanted = {r['index'] for r in selected}
    for shard in range(4):
        for p in sorted((OLD/f'shard_{shard}').glob('batch_*.jsonl')):
            for s in p.open():
                item = json.loads(s)
                if item['index'] in wanted:
                    assert item['index'] not in outputs
                    outputs[item['index']] = item
    assert wanted == set(outputs)
    counts = defaultdict(Counter)
    changes, cases, new_grades = [], [], []
    predictions = np.load(OLD/'fits/all_data_final/prediction.npy')
    metrics = defaultdict(list)
    for r in selected:
        i = r['index']; g = grades[i]
        cohort = ('gsm8k' if r['source']=='gsm8k' else 'easy_math' if r['level']<=2 else 'harder_math')
        keys = [r['role'], 'train/'+cohort] if r['role']=='train' else [r['role'], 'development']
        kind = family(r['problem'], r['gold'])
        proposed = []
        details = []
        for j, s in enumerate(outputs[i]['samples']):
            original = bool(g['samples'][j]['correct'])
            answer = boxed(s['text'])
            detected, pair = candidate_comparison(r['problem'], r['gold'], answer)
            alternative = None
            if pair is not None:
                if detected == 'conic_categories':
                    alternative = pair[0] == pair[1]
                else:
                    alternative = bool(verify(parse('\\boxed{'+pair[0]+'}'), parse('\\boxed{'+pair[1]+'}')))
            updated = original or alternative is True
            proposed.append(updated)
            for key in keys:
                counts[key].update(answers=1, original_successes=int(original), candidate_successes=int(updated),
                                   eligible_family_answers=int(kind is not None), comparable_answers=int(pair is not None),
                                   changed_answers=int(updated != original))
                if kind: counts[key][kind+'_answers'] += 1
                if updated != original: counts[key][kind+'_changed'] += 1
            if kind is not None:
                details.append({'sample': j, 'answer': answer, 'original': original,
                                'candidate_comparison': alternative, 'candidate_label': updated,
                                'truncated': g['samples'][j]['truncated']})
            if updated != original:
                changes.append({'index': i, 'sample': j, 'role': r['role'], 'family': kind})
        for key in keys:
            counts[key]['questions'] += 1
            counts[key]['eligible_family_questions'] += int(kind is not None)
            counts[key]['changed_questions'] += int(any(bool(g['samples'][j]['correct']) != v for j,v in enumerate(proposed)))
        if kind is not None:
            cases.append({'index': i, 'role': r['role'], 'topic': r['topic'], 'family': kind,
                          'question': r['problem'], 'reference': r['gold'], 'samples': details,
                          'reference_solution_tail': r['reference_solution'][-1000:]})
        new_grades.append({'index': i, 'original_successes': g['successes'],
                           'candidate_successes': sum(proposed), 'n': g['n']})
        if r['role'].startswith('dev'):
            p = float(np.clip(predictions[i], 1e-7, 1-1e-7))
            for key in [r['role'], 'development']:
                metrics[key].append((g['successes']/g['n'], sum(proposed)/g['n'], p))
    summary = {}
    for key, value in counts.items():
        summary[key] = dict(value)
        summary[key]['original_success_rate'] = value['original_successes']/value['answers']
        summary[key]['candidate_success_rate'] = value['candidate_successes']/value['answers']
    dev_effect = {}
    for key, items in metrics.items():
        a = np.array(items); p = a[:, 2]
        dev_effect[key] = {label: float(np.mean(-a[:,col]*np.log(p)-(1-a[:,col])*np.log1p(-p)))
                           for label,col in [('original_nll',0),('candidate_nll',1)]}
    check = {str(p): sha(p)==hashes[str(p)] for p in protected}
    assert all(check.values())
    result = {'scope': 'Two bounded format families, all eligible original training/development questions; no test inspection, no new generation, no fitting.',
              'status': 'Candidate comparison only. Original grades and fitted heads remain unchanged. Changed cases require content review before adoption.',
              'cohorts': summary, 'family_question_counts': dict(Counter(c['family'] for c in cases)),
              'changed_answers': len(changes), 'changed_question_indices': sorted({r['index'] for r in changes}),
              'frozen_head_development_effect': dev_effect, 'source_hashes': hashes, 'protected_files_unchanged': check,
              'integration_controls_passed': 5}
    DEST.mkdir(exist_ok=True)
    for name, value in [('audit.json', result), ('candidate_grades.json', new_grades), ('cases.json', cases), ('changes.json', changes)]:
        (DEST/name).write_text(json.dumps(value,indent=2)+'\n')
    commit()
    return result


def inspect(offset=0):
    cases = read(DEST/'cases.json')
    changed = {r['index'] for r in read(DEST/'changes.json')}
    # Review changed questions first, then a bounded random sample of unchanged
    # comparable cases. No predictor probabilities participate in selection.
    ordered = [r for r in cases if r['index'] in changed]
    return {'changed_questions': len(ordered), 'offset': offset,
            'cases': ordered[offset:offset+12]}


def controls():
    import numpy as np
    cases = read(DEST/'cases.json')
    changed = {r['index'] for r in read(DEST/'changes.json')}
    rng = np.random.default_rng(46711068)
    picked = []
    for outcome in [True, False]:
        pool = [r for r in cases if r['index'] not in changed
                and any(s['original'] == outcome and s['candidate_comparison'] == outcome for s in r['samples'])]
        if pool:
            picked.extend(pool[int(i)] for i in rng.choice(len(pool),min(3,len(pool)),replace=False))
    return {'selection': 'Up to three random unchanged success and failure questions among comparable cases. A question can appear in both strata.',
            'seed': 46711068, 'cases': picked}


def reference_check(commit):
    """Independent algebra and vector witness for one flagged source reference."""
    import sympy as s
    from math_verify import parse, verify
    rows = [json.loads(line) for line in (OLD/'records.jsonl').open()]
    r = rows[2155]
    assert r['index']==2155 and r['role']=='train'
    assert verify(parse(r['gold']),parse(r'\boxed{30}'))
    a = s.pi/12
    m = s.Matrix([1,0,0]); n = s.Matrix([s.cos(a),s.sin(a),0])
    p = s.Matrix([s.sin(a),0,s.cos(a)])
    triple = s.simplify(n.dot(p.cross(m)))
    assert triple == s.Rational(1,4)
    assert s.simplify(n.dot(n)) == 1 and s.simplify(p.dot(p)) == 1
    assert s.simplify(m.dot(n)-s.cos(a)) == 0
    assert s.simplify(p.dot(m.cross(n))-s.sin(a)*s.cos(a)) == 0
    reference_value = s.simplify(s.sin(s.pi/6)*s.cos(s.pi/6))
    assert reference_value != s.Rational(1,4)
    cases = read(DEST/'cases.json')
    original = next(c for c in cases if c['index']==2155)
    checks = [bool(verify(parse(r'\boxed{15}'),parse(t['answer']))) for t in original['samples']]
    result = {'index': 2155, 'role': 'train', 'topic': r['topic'],
              'issue': 'Source solution solves sin(2 alpha)=1/2 but reports alpha=30 degrees; the smallest valid angle is 15 degrees.',
              'reference_degrees': 30, 'verified_degrees': 15,
              'symbolic_substitution_at_verified_angle': str(triple),
              'symbolic_substitution_at_reference_angle': str(reference_value),
              'unit_vector_witness_verified': True,
              'original_successes': sum(t['original'] for t in original['samples']),
              'candidate_successes_with_corrected_reference': sum(checks), 'answers': len(checks),
              'status': 'Confirmed reference error, recorded separately from the two format checks. Original grades/model untouched; no retraining or policy adoption in this audit.'}
    (DEST/'reference_check.json').write_text(json.dumps(result,indent=2)+'\n')
    commit()
    return result


def selection(commit):
    """Does the bounded dev correction change C selection? No test labels used."""
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    threadpool_limits(2)
    rows = [json.loads(s) for s in (OLD/'records.jsonl').open()]
    grades = {g['index']: g for g in read(OLD/'grades.json')}
    candidate = {g['index']: g for g in read(DEST/'candidate_grades.json')}
    train = np.load(OLD/'fits/all_data_final/train_indices.npy')
    dev_id = np.array([r['index'] for r in rows if r['role']=='dev_id'])
    dev_ood = np.array([r['index'] for r in rows if r['role']=='dev_ood'])
    y = np.array([grades[r['index']]['successes']/grades[r['index']]['n'] for r in rows])
    revised = y.copy()
    for i,g in candidate.items(): revised[i] = g['candidate_successes']/g['n']
    assert np.array_equal(y[train], revised[train])
    features = np.load(OLD/'features.npy', mmap_mode='r')
    def score(target, p):
        p = np.clip(p, 1e-7, 1-1e-7)
        loss = -target*np.log(p)-(1-target)*np.log1p(-p)
        groups = sorted({rows[int(i)]['group'] for i in dev_id})
        return float(.5*np.mean([loss[[int(i) for i in dev_id if rows[int(i)]['group']==g]].mean() for g in groups])
                     +.5*loss[dev_ood].mean())
    out = {}
    for name, column in [('all_data',0),('all_data_final',1)]:
        raw = np.array(features[:,column], dtype=np.float32)
        transform = StandardScaler().fit(raw[train]); x = transform.transform(raw)
        xx = np.concatenate([x[train],x[train]])
        binary = np.r_[np.ones(len(train)),np.zeros(len(train))]
        weights = np.r_[y[train],1-y[train]]
        trials = []
        for c in [1e-5,1e-4,1e-3,1e-2,1e-1]:
            model = LogisticRegression(C=c,max_iter=3000,tol=1e-5).fit(xx,binary,sample_weight=weights)
            p = model.predict_proba(x)[:,1]
            trials.append({'C': c, 'original_development_nll': score(y,p),
                           'candidate_development_nll': score(revised,p)})
        original = min(trials,key=lambda t:t['original_development_nll'])
        updated = min(trials,key=lambda t:t['candidate_development_nll'])
        stored = read(OLD/'fits'/name/'result.json')
        assert original['C'] == stored['C']
        difference = original['original_development_nll']-stored['development_score']
        print(json.dumps({'replay': name, 'computed': original['original_development_nll'],
                          'stored': stored['development_score'], 'difference': difference}),flush=True)
        assert abs(difference) < 1e-4, (name, original, stored['development_score'])
        out[name] = {'trials': trials, 'original_selected_C': original['C'],
                     'candidate_selected_C': updated['C'], 'selection_unchanged': original['C']==updated['C'],
                     'original_development_nll_replay_difference': difference}
    result = {'methods': out, 'training_labels_changed': False,
              'scope': 'CPU replay of the original two heads and C grids, comparing original and candidate development labels. No test data or original artifacts changed.'}
    (DEST/'selection.json').write_text(json.dumps(result,indent=2)+'\n')
    commit()
    return result


def calibration(commit):
    import numpy as np
    rows = [json.loads(s) for s in (LATEST/'records.jsonl').open()]
    grades = {g['index']: g for g in read(LATEST/'fresh_grades.json')}
    p = np.load(LATEST/'predictions.npz')['final_logistic']
    saved = read(LATEST/'evaluate.json')['metrics']['final_logistic']['groups']
    rng = np.random.default_rng(46711067)
    out = {}
    for group in saved:
        ii = np.array([r['index'] for r in rows if r['group']==group])
        ii = ii[np.argsort(p[ii], kind='stable')]
        bins = []
        for quartile, indices in enumerate(np.array_split(ii,4),1):
            yy = np.array([grades[int(i)]['successes']/grades[int(i)]['n'] for i in indices])
            pp = p[indices]
            draws = rng.integers(len(indices), size=(2000,len(indices)))
            obs_ci = np.quantile(yy[draws].mean(axis=1), [.025,.975])
            gap_ci = np.quantile((pp[draws]-yy[draws]).mean(axis=1), [.025,.975])
            bins.append({'quartile': quartile, 'questions': len(indices),
                         'predicted': float(pp.mean()), 'observed': float(yy.mean()),
                         'observed_ci95': obs_ci.tolist(), 'gap_ci95': gap_ci.tolist()})
        assert np.isclose(np.mean([b['predicted'] for b in bins]), saved[group]['mean_raw_prediction'])
        assert np.isclose(np.mean([b['observed'] for b in bins]), saved[group]['observed'])
        out[group] = bins
    result = {'groups': out, 'seed': 46711067, 'draws': 2000,
              'scope': 'Descriptive replot of the previously studied fixed 800-question test, with original unchanged labels; not new independent evidence.',
              'interval': 'Whole-question bootstrap within each fixed prediction quartile. Conditional on bin membership; not retraining or simultaneous intervals.',
              'prediction_sha256': sha(LATEST/'predictions.npz'), 'grades_sha256': sha(LATEST/'fresh_grades.json')}
    DEST.mkdir(exist_ok=True)
    (DEST/'calibration.json').write_text(json.dumps(result,indent=2)+'\n')
    commit()
    return result
