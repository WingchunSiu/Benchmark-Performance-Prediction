"""Fit registered global and benchmark-specific predictors before reading query outcomes."""
import time

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import study as S
from metrics import macro_nll


def policy_features(records):
    return np.array([[row['payload']['generation_policy']['temperature'],
                      np.log2(row['payload']['generation_policy']['max_new_tokens']) / 13,
                      int(row['payload']['generation_policy']['thinking'])] for row in records], dtype=np.float32)


def prepare(records, solver, train, dev, scope, seed):
    policy = policy_features(records)
    scaler = StandardScaler().fit(solver[train])
    standardized = scaler.transform(solver).astype(np.float32)
    neural = np.column_stack([standardized, policy]).astype(np.float32)
    pca = PCA(n_components=64, random_state=seed).fit(standardized[train])
    tree = np.column_stack([pca.transform(standardized), policy]).astype(np.float32)
    weights = S.fit_weights(records, train, scope)
    return {'neural': neural, 'tree': tree, 'weights': weights,
            'groups': S.dev_groups(records, dev, scope), 'scaler': scaler, 'pca': pca}


def fit_logistic(data, labels, train, dev, config):
    model = LogisticRegression(C=config['C_reference'] * 2015 / len(train), max_iter=3000, tol=1e-5)
    model.fit(data['neural'][train], labels[train], sample_weight=data['weights'][train])
    prediction = model.predict_proba(data['neural'])[:, 1]
    return model, prediction, macro_nll(labels[dev], prediction[dev], data['groups'])


def fit_tree(data, labels, train, dev, config, seed):
    from lightgbm import LGBMClassifier
    model = LGBMClassifier(n_estimators=200, learning_rate=.05, feature_fraction=.8,
                           num_leaves=config['num_leaves'], min_child_samples=config['min_child_samples'],
                           random_state=seed, verbosity=-1, n_jobs=4)
    model.fit(data['tree'][train], labels[train], sample_weight=data['weights'][train])
    prediction = model.predict_proba(data['tree'])[:, 1]
    return model, prediction, macro_nll(labels[dev], prediction[dev], data['groups'])


def fit_neural(data, labels, train, dev, config, seed, rdrop):
    import torch
    from models import fit_mlp
    x = torch.as_tensor(data['neural'], device='cuda')
    y = torch.as_tensor(np.nan_to_num(labels), device='cuda')
    weights = torch.as_tensor(data['weights'], device='cuda')
    result = fit_mlp(x, y, train, dev, np.arange(len(labels)), weights, data['groups'], config, seed, rdrop)
    return result, result['prediction'], result['fit']['dev_nll']


def fit_one(method, data, labels, train, dev, config, seed):
    if method == 'logistic':
        model, prediction, score = fit_logistic(data, labels, train, dev, config)
        return {'model': model, 'prediction': prediction, 'dev_nll': score}
    if method == 'lightgbm':
        model, prediction, score = fit_tree(data, labels, train, dev, config, seed)
        return {'model': model, 'prediction': prediction, 'dev_nll': score}
    result, prediction, score = fit_neural(data, labels, train, dev, config, seed, method == 'rdrop_mlp')
    return {'model': result, 'prediction': prediction, 'dev_nll': score}


def configurations(method):
    definition = next(item for item in S.P['methods'] if item['id'] == method)
    grid = definition['selection_grid']
    if method == 'logistic':
        return [{'C_reference': value} for value in grid['C_reference']]
    if method == 'lightgbm':
        return [{'num_leaves': leaves, 'min_child_samples': minimum}
                for leaves in grid['num_leaves'] for minimum in grid['min_child_samples']]
    if method == 'mlp':
        return [{'weight_decay': value} for value in grid['weight_decay']]
    return [{'weight_decay': decay, 'alpha': alpha}
            for decay in grid['weight_decay'] for alpha in grid['alpha']]


def run(commit):
    S.check()
    if (S.R / 'fit.json').exists():
        return S.read(S.R / 'fit.json')
    started = time.monotonic()
    import torch
    from models import symmetric_kl_logits
    from metrics import symmetric_bernoulli_kl
    first = torch.tensor([-.7, .2, 1.1], device='cuda')
    second = torch.tensor([.4, -.3, .8], device='cuda')
    torch_kl = float(symmetric_kl_logits(first, second).mean())
    numpy_kl = float(symmetric_bernoulli_kl(first.sigmoid().cpu().numpy(), second.sigmoid().cpu().numpy()).mean())
    assert abs(torch_kl - numpy_kl) < 1e-6, (torch_kl, numpy_kl)
    records = S.catalog()
    orders = S.read(S.S / 'support_orders.json')
    labels = np.load(S.S / 'fit_labels.npy').astype(np.float64)
    solver = np.load(S.S / 'solver.npy').astype(np.float32)
    query_mask = np.array([row['role'] == 'query' for row in records])
    selection_seed = S.P['support_split']['selection_order']
    selections = {}
    for scope in S.P['fit_scopes']:
        scope_id = scope['id']
        train, dev = S.make_scopes(records, orders, selection_seed)[scope_id]
        data = prepare(records, solver, train, dev, scope_id, selection_seed)
        selections[scope_id] = {}
        for method in S.METHODS:
            trials = []
            for config in configurations(method):
                result = fit_one(method, data, labels, train, dev, config, selection_seed)
                trials.append((result['dev_nll'], config))
                print({'stage': 'select', 'scope': scope_id, 'method': method,
                       'config': config, 'dev_nll': result['dev_nll']}, flush=True)
            selected = S.choose_config(trials)
            selections[scope_id][method] = {
                'selected': selected, 'dev_nll': min(score for score, _ in trials),
                'trials': [{'dev_nll': score, 'config': config} for score, config in trials]}
    predictions = {}
    fits = {}
    for seed in S.SEEDS:
        scopes = S.make_scopes(records, orders, seed)
        for scope in S.P['fit_scopes']:
            scope_id = scope['id']
            train, dev = scopes[scope_id]
            data = prepare(records, solver, train, dev, scope_id, seed)
            for method in S.METHODS:
                config = selections[scope_id][method]['selected']
                result = fit_one(method, data, labels, train, dev, config, seed)
                key = f'{scope_id}__s{seed}__{method}'
                prediction = result['prediction'][query_mask]
                allowed = np.array([row['suite'] in scope['queries'] for row in records if row['role'] == 'query'])
                prediction[~allowed] = np.nan
                predictions[key] = prediction
                fits[key] = {'config': config, 'dev_nll': result['dev_nll'],
                             'train_questions': len(train), 'dev_questions': len(dev)}
                target = S.R / 'weights' / key
                target.parent.mkdir(parents=True, exist_ok=True)
                if method in ['mlp', 'rdrop_mlp']:
                    import torch
                    torch.save(result['model']['state'], target.with_suffix('.pt'))
                    fits[key].update(result['model']['fit'])
                    fits[key].pop('trace', None)
                else:
                    joblib.dump({'model': result['model'], 'scaler': data['scaler'], 'pca': data['pca']},
                                target.with_suffix('.joblib'))
                print({'stage': 'final', 'key': key, 'dev_nll': result['dev_nll']}, flush=True)
    np.savez(S.R / 'predictions.npz', **predictions)
    result = {'completed_unix': time.time(), 'query_labels_read': False,
              'selection_support_order': selection_seed, 'selections': selections, 'fits': fits,
              'predictions_sha256': S.sha(S.R / 'predictions.npz'),
              'summary': {'prediction_vectors': len(predictions), 'selected_models': len(selections),
                          'seconds': time.monotonic() - started, 'query_outcomes_read': False}}
    S.write(S.R / 'fit.json', result)
    commit()
    return result
