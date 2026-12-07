"""Post-result, no-refit decomposition of the frozen end-to-end MoE."""
import json, sys
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path('/root/score_confirmation/joint_training')
sys.path.insert(0, str(HERE))
import run_training as original
app = modal.App('cs467-joint-moe-first-principles-debug')


@app.function(image=original.image, cpu=4, memory=24576, timeout=3600,
              volumes=original.volumes, max_containers=1, scaledown_window=2, retries=0)
def debug():
    import time, collections
    import joblib, numpy as np, torch
    from sklearn.metrics import pairwise_distances, roc_auc_score
    import training as t
    start = time.monotonic()
    t.check(); torch.set_num_threads(4)
    a = np.load(t.ROOT/'inputs.npz'); f = t.read(t.ROOT/'fit.json')
    x, y, groups = a['x'], a['y'].astype(float), a['groups']
    tr, dv, qx = a['full'], a['dev'], a['qx']; fam = a['families']
    yq = np.r_[np.load(t.source.OLD/'outcomes.npz')['y'],
               np.load(t.source.FRESH/'outcomes.npz')['y'],
               np.load(t.source.CODE/'all_labels.npy')[a['code_query']]].astype(float)
    allx = np.r_[x, qx]; ally = np.r_[y, yq]; n = len(x)
    tx = torch.tensor(allx); warm = joblib.load(t.ROOT/'weights/full_logistic_c0.0001.joblib')
    lr = warm.predict_proba(allx)[:, 1]
    roles = {'train': tr, 'dev': dv, **{'query_'+s: n+np.flatnonzero(fam == s) for s in sorted(set(fam))}}
    group_roles = {role+'_'+s: ii[groups[ii] == s] for role, ii in [('train', tr), ('dev', dv)] for s in sorted(set(groups))}
    train_w = t.source.balanced_weights(groups[tr])

    def prob_loss(yy, pp):
        pp = np.clip(pp, 1e-7, 1-1e-7)
        return -(yy*np.log(pp)+(1-yy)*np.log1p(-pp))

    def metric(yy, pp):
        return {'predicted_percent': float(100*pp.mean()), 'actual_percent': float(100*yy.mean()),
                'bias_pp': float(100*(pp.mean()-yy.mean())), 'ae_pp': float(100*abs(pp.mean()-yy.mean())),
                'nll': float(prob_loss(yy, pp).mean()), 'brier': float(np.mean((pp-yy)**2)),
                'auroc': float(roc_auc_score(yy, pp)) if len(set(yy)) == 2 else None}

    def get(cfg, seed, epoch, inputs=tx):
        m = t.make_model('moe', cfg, 2051, .5, warm)
        path = t.ROOT/'weights'/f'full__moe__c{cfg["id"]}__s{seed}__e{epoch}.pt'
        m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)); m.eval()
        with torch.inference_mode():
            gl, el = m.components(inputs)
            original_p = (gl.softmax(-1)*el.sigmoid()).sum(-1).numpy().astype(float)
            gate, experts = gl.double().softmax(-1).numpy(), el.double().sigmoid().numpy()
            target = ally if len(inputs) == len(ally) else y[dv]
            sign = torch.tensor(2*target-1)[:, None]
            responsibility = (gl.double().log_softmax(-1)+torch.nn.functional.logsigmoid(el.double()*sign)).softmax(-1).numpy()
        return m, gate, experts, responsibility, original_p

    def component_stats(yy, gate, experts, g0, e0, r):
        p = (gate*experts).sum(1); uniform = experts.mean(1)
        out = {'n': len(yy), 'mixture': metric(yy, p), 'uniform': metric(yy, uniform),
               'initial_gate_trained_experts': metric(yy, (g0*experts).sum(1)),
               'trained_gate_initial_experts': metric(yy, (gate*e0).sum(1)),
               'expert_metrics': [metric(yy, experts[:, k]) for k in range(3)],
               'gate_mean': gate.mean(0).tolist(), 'hard_fraction': np.bincount(gate.argmax(1), minlength=3).astype(float).__truediv__(len(yy)).tolist(),
               'gate_entropy': float(-(gate*np.log(np.clip(gate, 1e-30, 1))).sum(1).mean()),
               'gate_max_mean': float(gate.max(1).mean()), 'expert_spread_mean': float(experts.std(1).mean()),
               'expert_mean': experts.mean(0).tolist(), 'responsibility_mean': r.mean(0).tolist(),
               'expert_quantiles': np.quantile(experts, [.1,.5,.9], axis=0).tolist(),
               'forecast_contributions_pp': (100*gate*experts).mean(0).tolist(),
               'gate_mean_by_outcome': {str(int(v)): gate[yy == v].mean(0).tolist() for v in sorted(set(yy))},
               'all_experts_above_actual_fraction': float((experts.min(1) > yy.mean()).mean()),
               'extreme_prediction_fraction': float(((p < .05) | (p > .95)).mean()),
               'forecast_delta_pp': {
                   'experts_with_initial_gate': float(100*(g0*(experts-e0)).sum(1).mean()),
                   'gate_with_trained_experts': float(100*((gate-g0)*experts).sum(1).mean()),
                   'total': float(100*((gate*experts).sum(1)-(g0*e0).sum(1)).mean())}}
        assert abs(out['forecast_delta_pp']['total']-sum(v for k,v in out['forecast_delta_pp'].items() if k != 'total')) < 1e-10
        if len(yy) > 3:
            out['expert_pair_correlations'] = [float(np.corrcoef(experts[:, i], experts[:, j])[0, 1])
                if min(experts[:, i].std(), experts[:, j].std()) > 1e-12 else None for i,j in [(0,1),(0,2),(1,2)]]
        return out, r

    result = {'status': t.read(t.HERE/'debug_protocol.json')['status'],
              'protocol_sha256': t.sha(t.HERE/'debug_protocol.json'), 'runner_sha256': t.sha(t.HERE/'debug_components.py'),
              'new_fits': 0, 'new_solver_calls': 0, 'new_labels': 0, 'records': [],
              'parameter_interpretation': 'Expert IDs are arbitrary across seeds. Indexed component quantities must be read within a seed.'}
    dev_pred = []; candidates = []; replay_error = 0.; replay_rows = []
    for cfg in t.configs('moe'):
        initial = {}
        for seed in t.SEEDS:
            mi, gi, ei, _, _ = get(cfg, seed, 0)
            initial[seed] = ({k: v.detach().numpy().copy() for k,v in mi.state_dict().items()}, gi, ei)
        for epoch in t.P['training']['checkpoints']:
            pp_seeds = []
            for seed in t.SEEDS:
                detailed = cfg['id'] in [0, 1, 3]
                # Same GEMM shape for every config, including identical epoch0 copies.
                m, gate, experts, resp, original_p = get(cfg, seed, epoch)
                p = (gate*experts).sum(1); dp = original_p[dv]
                pp_seeds.append(dp)
                saved = next(z for r in f['fits']['full']['moe'] if r['config']['id'] == cfg['id'] and r['seed'] == seed for z in r['trace'] if z['epoch'] == epoch)
                replay = t.metrics(y[dv], dp, groups[dv])
                error = abs(replay['nll']-saved['dev']['nll']); replay_error = max(replay_error, error)
                replay_rows.append({'config': cfg['id'], 'seed': seed, 'epoch': epoch, 'nll_error': error,
                                    'score_error_pp': abs(replay['score']-saved['dev']['score'])})
                if not detailed: continue
                ini, g0, e0 = initial[seed]
                state = {k: v.detach().numpy() for k,v in m.state_dict().items()}
                rec = {'config': cfg, 'seed': seed, 'epoch': epoch, 'roles': {}, 'source_groups': {}, 'parameters': {}}
                for name, ii in roles.items():
                    rec['roles'][name], _ = component_stats(ally[ii], gate[ii], experts[ii], g0[ii], e0[ii], resp[ii])
                    rec['roles'][name]['logistic'] = metric(ally[ii], lr[ii])
                for name, ii in group_roles.items():
                    rec['source_groups'][name], _ = component_stats(ally[ii], gate[ii], experts[ii], g0[ii], e0[ii], resp[ii])
                rr = resp[tr]
                rw = train_w[:, None]*rr
                rec['responsibility_weighted_effective_n'] = (rw.sum(0)**2/(rw**2).sum(0)).tolist()
                rec['responsibility_mass_by_source'] = {s: rw[groups[tr] == s].sum(0).tolist() for s in sorted(set(groups))}
                code_mass = sum(np.array(rec['responsibility_mass_by_source'][s]) for s in ['cruxeval_output','mbpp_plus'])
                code_id = int(code_mass.argmax())
                rec['most_code_responsibility_expert'] = {'index': code_id,
                    'code_fraction_of_its_responsibility': float(code_mass[code_id]/rw.sum(0)[code_id])}
                for name, ii in roles.items():
                    kept = gate[ii].copy(); kept[:, code_id] = 0; kept /= kept.sum(1, keepdims=True)
                    rec['roles'][name]['without_most_code_trained_expert'] = metric(ally[ii], (kept*experts[ii]).sum(1))
                ew, gw = state['experts.weight'], state['gate.weight']
                de = ew-ini['experts.weight']
                rec['parameters'] = {'norms': {k: float(np.linalg.norm(v)) for k,v in state.items()},
                    'update_norms': {k: float(np.linalg.norm(v-ini[k])) for k,v in state.items()},
                    'expert_weight_norms': np.linalg.norm(ew, axis=1).tolist(),
                    'expert_distance_from_lr': np.linalg.norm(ew-warm.coef_, axis=1).tolist(),
                    'expert_weight_cosines': [float(np.dot(ew[i],ew[j])/(np.linalg.norm(ew[i])*np.linalg.norm(ew[j]))) for i,j in [(0,1),(0,2),(1,2)]],
                    'shared_expert_update_norm': float(np.linalg.norm(de.mean(0))),
                    'differential_expert_update_norm': float(np.linalg.norm(de-de.mean(0))),
                    'expert_policy_weight_norm': float(np.linalg.norm(ew[:, -3:])),
                    'gate_policy_weight_norm': float(np.linalg.norm(gw[:, -3:]))}
                result['records'].append(rec)
            dev_pred.append(pp_seeds); candidates.append({'config': cfg, 'epoch': epoch})
        print(json.dumps({'config': cfg['id'], 'done': True, 'seconds': round(time.monotonic()-start, 1)}), flush=True)
    result['max_dev_nll_replay_error'] = replay_error
    result['replay_errors'] = replay_rows
    print(json.dumps({'max_replay_nll_error': replay_error, 'max_replay_score_error_pp': max(r['score_error_pp'] for r in replay_rows)}), flush=True)
    # GPU/CPU float32 differences are amplified by clipping at late saturated checkpoints.
    assert replay_error < .01
    assert max(r['nll_error'] for r in replay_rows if r['epoch'] <= 25) < 2e-4
    assert max(r['score_error_pp'] for r in replay_rows) < 2e-4
    pp = np.array(dev_pred); yy = y[dv]; gg = groups[dv]
    np.savez(t.ROOT/'debug_dev_predictions.npz', predictions=pp)
    # Recompute each objective after paired within-group dev resampling. No query input here.
    def scores(ii):
        blocks = [ii[gg[ii] == s] for s in sorted(set(gg))]
        score = np.mean([100*abs(pp[:, :, ix].mean(-1)-yy[ix].mean()) for ix in blocks], axis=(0,2))
        nll = np.mean([prob_loss(yy[ix], pp[:, :, ix]).mean(-1) for ix in blocks], axis=(0,2))
        return score, nll
    ss, nn = scores(np.arange(len(yy)))
    for i, c in enumerate(candidates):
        registered = next(z for z in f['fits']['full']['moe_averaged'] if z['config']['id'] == c['config']['id'] and z['epoch'] == c['epoch'])
        assert abs(ss[i]-registered['score']) < 2e-4
    rng = np.random.default_rng(4671204); counts = {s: collections.Counter() for s in ['score', 'nll', 'trained_score']}
    fixed = {(c['config']['id'], c['epoch']): i for i,c in enumerate(candidates)}
    diffs = {'cold25_minus_warm5_score': [], 'warm5_minus_init_score': [], 'cold25_minus_warm5_nll': []}
    trained = [i for i,c in enumerate(candidates) if c['epoch'] > 0]
    for _ in range(1000):
        ii = np.concatenate([rng.choice(np.flatnonzero(gg == s), int((gg == s).sum()), replace=True) for s in sorted(set(gg))])
        bs, bn = scores(ii)
        for name, vals, ids in [('score',bs,range(len(bs))), ('nll',bn,range(len(bn))), ('trained_score',bs,trained)]:
            k = min(ids, key=lambda i: (vals[i], candidates[i]['config']['id'], candidates[i]['epoch']))
            counts[name][k] += 1
        diffs['cold25_minus_warm5_score'].append(bs[fixed[3,25]]-bs[fixed[1,5]])
        diffs['warm5_minus_init_score'].append(bs[fixed[1,5]]-bs[fixed[0,0]])
        diffs['cold25_minus_warm5_nll'].append(bn[fixed[3,25]]-bn[fixed[1,5]])
    result['dev_resampling'] = {'repeats': 1000, 'scope': 'Paired within-source dev task resampling, conditional on existing support and fitted seeds; no query selection.',
        'winners': {name: [{**candidates[i], 'count': count} for i,count in cs.most_common()] for name,cs in counts.items()},
        'fixed_contrasts': {name: {'mean': float(np.mean(vals)), 'ci95': np.quantile(vals,[.025,.975]).tolist(),
                                 'fraction_below_zero': float((np.array(vals)<0).mean())} for name,vals in diffs.items()},
        'dev_counts': {s: int((gg == s).sum()) for s in sorted(set(gg))}}
    # Geometry is diagnostic, retaining only group aggregates locally.
    distances = pairwise_distances(allx[:, :2048], x[tr, :2048], n_jobs=1)
    for k, idx in enumerate(tr): distances[idx, k] = np.inf
    nearest = distances.min(1)
    result['geometry'] = {name: {'n': len(ii), 'feature_norm_quantiles': np.quantile(np.linalg.norm(allx[ii,:2048],axis=1),[.1,.5,.9,.99]).tolist(),
                                'nearest_train_distance_quantiles': np.quantile(nearest[ii],[.1,.5,.9,.99]).tolist()} for name,ii in {**roles, **group_roles}.items()}
    result['weighting'] = {'train_n': len(tr), 'dimension': x.shape[1], 'kish_effective_n': float(train_w.sum()**2/(train_w**2).sum()),
        'groups': {s: {'train_n': int((groups[tr]==s).sum()), 'dev_n': int((groups[dv]==s).sum()),
                       'weight_per_row': float(train_w[groups[tr]==s][0]), 'train_success_percent': float(100*y[tr[groups[tr]==s]].mean()),
                       'dev_success_percent': float(100*y[dv[groups[dv]==s]].mean())} for s in sorted(set(groups))},
        'decay_only_factor_after_5_epochs': {str(wd): float((1-.001*wd)**(5*int(np.ceil(len(tr)/128)))) for wd in [.01,.1,1.]},
        'logistic': {'C_reference': .0001, 'actual_C': .0001*2015/len(tr),
                     'equivalent_mean_loss_l2_lambda': float(1/(.0001*2015)),
                     'objective_convention': 'weighted mean BCE + lambda/2 * ||w||^2; intercept unpenalized. AdamW decay is not the same objective.'}}
    result['seconds'] = time.monotonic()-start
    result['summary'] = {'checkpoints_replayed': len(candidates)*len(t.SEEDS), 'detailed_records': len(result['records']),
                         'max_dev_nll_replay_error': replay_error, 'new_fits': 0, 'new_labels': 0, 'seconds': result['seconds']}
    t.write(t.ROOT/'debug_components.json', result); original.work.commit()
    return result


@app.local_entrypoint()
def main():
    result = debug.remote()
    (HERE/'debug_components.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result['summary']), flush=True)
