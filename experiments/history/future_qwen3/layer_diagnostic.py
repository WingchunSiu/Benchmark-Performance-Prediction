"""Validation-only exploration of cached layers; never modifies primary artifacts."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from fit_predictors import fit_head, project, projection, score, softlogistic

ROOT = Path(__file__).resolve().parent


def main():
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    cached = np.load(ROOT / 'features_fit.npz')
    labels = {
        row['index']: row
        for split in ['train', 'validation']
        for row in json.loads((ROOT / f'labels_{split}.json').read_text())['rows']
    }
    ids = cached['pre_ids']
    train = np.array([labels[int(i)]['split'] == 'train' for i in ids])
    rates = np.array([labels[int(i)]['rate'] for i in ids])
    post_ids = cached['post_ids']
    post_train = np.array([labels[int(i)]['split'] == 'train' for i, j in post_ids])
    post_labels = np.array([labels[int(i)]['samples'][int(j)]['label'] for i, j in post_ids])
    results = {}
    for layer in protocol['feature_layers']:
        raw = cached[f'pre_{layer}'].astype(np.float32)
        transform = projection(raw[train], 128)
        X, V = project(transform, raw[train]), project(transform, raw[~train])
        linear_trials = []
        for C in [.001, .01, .1, 1.]:
            model = softlogistic(X, rates[train], C)
            linear_trials.append({'C': C, 'validation': score(model.predict_proba(V)[:, 1], rates[~train])})
        mlp_trials = []
        for lr in [.001, .0003]:
            fits = [fit_head(X, rates[train], V, rates[~train], rates[train], 'outcome', 0., seed, lr)
                    for seed in protocol['training_seeds']]
            pred = np.mean([f[1] for f in fits], axis=0)
            mlp_trials.append({'lr': lr, 'best_epochs': [f[0]['best_epoch'] for f in fits],
                               'validation': score(pred, rates[~train])})
        results[str(layer)] = {
            'linear': min(linear_trials, key=lambda t: t['validation']['brier']),
            'outcome_mlp': min(mlp_trials, key=lambda t: t['validation']['brier']),
        }
        post_raw = cached[f'post_{layer}'].astype(np.float32)
        post_transform = projection(post_raw[post_train], 128)
        PX = project(post_transform, post_raw[post_train])
        PV = project(post_transform, post_raw[~post_train])
        post_trials = []
        for C in [.001, .01, .1, 1.]:
            model = softlogistic(PX, post_labels[post_train], C)
            post_trials.append({'C': C, 'validation': score(model.predict_proba(PV)[:, 1], post_labels[~post_train])})
        results[str(layer)]['post_teacher'] = min(post_trials, key=lambda t: t['validation']['brier'])
    out = {'utc': datetime.now(timezone.utc).isoformat(),
           'scope': 'Exploratory validation-only layer comparison after primary lock. Primary layer24 and test predictors remain unchanged; no test outcomes used.',
           'layers': results}
    (ROOT / 'validation_layer_diagnostic.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
