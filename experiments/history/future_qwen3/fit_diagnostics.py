"""Inspect saved train/validation artifacts without changing primary predictors."""
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from fit_predictors import head_predict, project, score

ROOT = Path(__file__).resolve().parent


def main():
    artifact = joblib.load(ROOT / 'predictors.joblib')
    features = np.load(ROOT / 'features_fit.npz')
    records = {r['index']: r for r in map(json.loads, (ROOT / 'records.jsonl').read_text().splitlines())}
    labels = {split: {r['index']: r for r in json.loads((ROOT / f'labels_{split}.json').read_text())['rows']}
              for split in ['train', 'validation']}
    result = {'scope': 'Training-only diagnostic after primary selection lock; no changes to test selection or predictions.', 'heads': {}}
    for split in ['train', 'validation']:
        mask = np.array([int(i) in labels[split] for i in features['pre_ids']])
        ids = features['pre_ids'][mask]
        q = np.array([labels[split][int(i)]['rate'] for i in ids])
        X = project(artifact['pre_project'], features['pre_24'][mask].astype(np.float32))
        predictions = {name: np.mean([head_predict(m, X) for m in models], axis=0)
                       for name, models in artifact['head_bundles'].items()}
        if split == 'train':
            for name, models in artifact['head_bundles'].items():
                result['heads'][name] = {'training_metrics': score(predictions[name], q),
                                          'best_epochs': [m['best_epoch'] for m in models],
                                          'epochs_run': [len(m['history']) for m in models]}
            continue
        predictions['tfidf'] = artifact['baselines']['tfidf'].predict_proba(
            artifact['tfidf_vectorizer'].transform([records[int(i)]['problem'] for i in ids]))[:, 1]
        cases = []
        for j in np.argsort(abs(predictions['outcome'] - q))[-6:][::-1]:
            row = records[int(ids[j])]
            cases.append({'index': int(ids[j]), 'subject': row['subject'], 'question': row['raw_question'],
                          'observed_two_rollout_rate': float(q[j]),
                          'predictions': {name: float(values[j]) for name, values in predictions.items()}})
        (ROOT / 'validation_error_cases.json').write_text(json.dumps({
            'scope': 'Validation-only inspection after primary lock; no selection changes.', 'cases': cases},
            indent=2, ensure_ascii=False))
    (ROOT / 'fit_diagnostics.json').write_text(json.dumps(result, indent=2))
    audit = {split: dict(Counter(s['grading_method'] for r in rows.values() for s in r['samples']))
             for split, rows in labels.items()}
    (ROOT / 'fit_grader_audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps({'training_diagnostic': result, 'grading_audit': audit}, indent=2))


if __name__ == '__main__':
    main()
