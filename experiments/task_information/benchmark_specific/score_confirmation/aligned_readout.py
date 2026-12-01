"""Evaluate the fixed canonical predictor reader against unchanged official outcomes."""
import json
from pathlib import Path
import sys
import time

import modal
if not modal.is_local():
    sys.path.insert(0,'/root/score_confirmation')
import runner

HERE=runner.HERE
app=modal.App('cs467-aligned-readout-repair')


def context():
    import study
    from core import read,sha,write
    runner.data.reload()
    study.check_lock()
    dest=study.R/'aligned_readout'
    dest.mkdir(exist_ok=True)
    protocol=read(HERE/'aligned_readout_protocol.json')
    names=['aligned_readout_protocol.json','aligned_readout.py','alignment_core.py',
           'debug_overestimation.py','core.py','fitting.py']
    hashes={n:sha(HERE/n) for n in names}
    if (dest/'registration.json').exists():
        assert read(dest/'registration.json')['code_sha256']==hashes
    else:
        write(dest/'registration.json',dict(registered_unix=time.time(),code_sha256=hashes,
              protocol=protocol,original_results_sha256=sha(study.R/'results.json')))
        runner.data.commit()
    return study.R,dest,protocol


@app.function(image=runner.image,cpu=4,memory=16384,timeout=1800,volumes=runner.volumes,
              max_containers=1,scaledown_window=2,retries=0)
def predict():
    import hashlib
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from alignment_core import predictor_text
    from debug_overestimation import heads,forecasts
    from core import read,rows,write,sha
    import study
    torch.set_num_threads(4)
    root,dest,protocol=context()
    if (dest/'prediction_lock.json').exists():
        return read(dest/'prediction_lock.json')
    started=time.monotonic()
    source=np.load(root/'source_arrays.npz')
    records=rows(study.S/'records.jsonl')
    source_same=all(predictor_text(text=records[i]['payload']['task']['text'])==records[i]['payload']['task']['text']
                    for i in source['original_indices'])
    assert source_same
    prompts=rows(root/'prompts.jsonl')
    metadata=read(root/'query_metadata.json')
    ii=np.array([i for i,r in enumerate(metadata) if r['suite']=='gpqa_diamond'])
    mm=np.array([i for i,r in enumerate(metadata) if r['suite']!='gpqa_diamond'])
    gpqa=read(root/'gpqa_questions.json')
    tok=AutoTokenizer.from_pretrained(study.P['solver']['model'],revision=study.P['solver']['revision'])
    normalized=[None]*len(prompts)
    for i in mm:
        normalized[i]=predictor_text(text=prompts[i]['text'])
        assert normalized[i]==prompts[i]['text']
    for i,q in zip(ii,gpqa):
        normalized[i]=predictor_text(messages=q['messages'])
        # This is precisely the fixed diagnostic extraction, not another chosen template.
        assert normalized[i]==q['messages'][0]['content']+read(HERE/'debug_protocol.json')['answer_prefix']
        assert tok.apply_chat_template(q['messages'],tokenize=False,add_generation_prompt=True,
                                       enable_thinking=False)==prompts[i]['text']
    debug=root/'overestimation_debug'
    saved=read(debug/'format_probe.json')
    assert sha(debug/'format_features.npz')==saved['features_sha256']
    assert read(debug/'registration.json')['sha256']=={n:sha(HERE/n) for n in ['debug_protocol.json','debug_overestimation.py']}
    features=np.load(root/'query_features.npy').copy()
    features[ii]=np.load(debug/'format_features.npz')['gpqa_raw_plus_answer_prefix']
    assert np.isfinite(features).all() and len(ii)==198 and len(mm)==439
    final_ids=[tok(t)['input_ids'][-1] for t in normalized]
    assert len(set(final_ids))==1 and final_ids[0]==13
    original=dict(np.load(root/'predictions.npz'))
    predicted={}
    fit=read(root/'fit.json')
    for budget in ['128','2183']:
        assert all(sha(root/name)==digest for name,digest in fit['weights_sha256'].items())
        scaler,models=heads(root,budget)
        probabilities=forecasts(scaler.transform(features).astype(np.float32),models)
        for method,values in probabilities.items():
            head,rule=method.split('_')
            for seed,p in zip([467,468,469],values):
                key=f'{budget}__{head}__{rule}__s{seed}'
                # CPU BLAS can have a small batch-size-dependent roundoff difference.
                assert np.allclose(p[mm],original[key][mm],atol=2e-6,rtol=0)
                # Identical MMLU inputs, weights and scalers reuse the exact existing forecasts.
                p[mm]=original[key][mm]
                predicted[key]=p
        for name in ['source_rate','source_subject_rate']:
            key=f'{budget}__{name}';predicted[key]=original[key].copy()
    assert set(predicted)==set(original) and all(np.array_equal(p[mm],original[k][mm]) for k,p in predicted.items())
    np.savez(dest/'predictions.npz',**predicted)
    np.save(dest/'query_features.npy',features)
    (dest/'predictor_prompts.jsonl').write_text(''.join(json.dumps(dict(index=i,text=t))+'\n' for i,t in enumerate(normalized)))
    result=dict(locked_unix=time.time(),seconds=time.monotonic()-started,
        source_prompts_exactly_unchanged=source_same,source_n=2183,mmlu_n=439,gpqa_n=198,
        canonical_final_token_id=13,all_mmlu_forecasts_exactly_unchanged=True,
        original_results_sha256=sha(root/'results.json'),original_outcomes_sha256=sha(root/'outcomes.npz'),
        original_predictions_sha256=sha(root/'predictions.npz'),original_fit_sha256=sha(root/'fit.json'),
        predictions_sha256=sha(dest/'predictions.npz'),features_sha256=sha(dest/'query_features.npy'),
        predictor_prompts_sha256=sha(dest/'predictor_prompts.jsonl'),
        diagnostic_feature_sha256=saved['features_sha256'],canonical_gpqa_extraction_seconds=saved['times']['gpqa_raw_plus_answer_prefix'],
        canonical_gpqa_prompt_tokens=sum(len(tok(normalized[i])['input_ids']) for i in ii),
        new_fit_count=0,new_forward_count=0,new_answer_count=0,
        scope=protocol['status'])
    write(dest/'prediction_lock.json',result);runner.data.commit()
    return result


@app.function(image=runner.image,cpu=4,memory=16384,timeout=1800,volumes=runner.volumes,
              max_containers=1,scaledown_window=2,retries=0)
def evaluate():
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from core import read,write,sha,score_metrics,primary_error,paired_interval
    root,dest,protocol=context()
    if (dest/'results.json').exists():
        return read(dest/'results.json')
    lock=read(dest/'prediction_lock.json')
    assert lock['predictions_sha256']==sha(dest/'predictions.npz')
    assert lock['original_outcomes_sha256']==sha(root/'outcomes.npz')
    assert lock['original_results_sha256']==sha(root/'results.json')
    assert lock['original_fit_sha256']==sha(root/'fit.json')
    meta=read(root/'query_metadata.json')
    suites=np.array([r['suite'] for r in meta]);groups=np.array([r['group'] for r in meta])
    y=np.load(root/'outcomes.npz')['y']
    aligned=dict(np.load(dest/'predictions.npz'));original=dict(np.load(root/'predictions.npz'))
    all_metrics={};summaries={};comparisons={}
    primary=['mmlu_near','gpqa_diamond']
    for mode,values in [('original',original),('aligned',aligned)]:
        all_metrics[mode]={}
        for key,p in values.items():
            all_metrics[mode][key]={}
            for suite in sorted(set(suites)):
                mask=suites==suite
                metrics=score_metrics(y[mask],p[mask],groups[mask])
                metrics.update(auroc=float(roc_auc_score(y[mask],p[mask])),prediction_sd=float(p[mask].std()))
                all_metrics[mode][key][suite]=metrics
    for budget in ['128','2183']:
        summaries[budget]={};arrays={};comparisons[budget]={}
        for mode,values in [('original',original),('aligned',aligned)]:
            summaries[budget][mode]={};arrays[mode]={}
            for method in ['logistic_score','logistic_nll','mlp_score','mlp_nll','source_rate','source_subject_rate']:
                if method.startswith('source'):
                    keys=[budget+'__'+method]
                else:
                    head,rule=method.split('_')
                    keys=[f'{budget}__{head}__{rule}__s{s}' for s in [467,468,469]]
                pp=[values[k] for k in keys];arrays[mode][method]=pp
                summaries[budget][mode][method]=dict(
                    primary_mae_pp=primary_error(y,pp,suites,primary),
                    primary_by_seed=[primary_error(y,[p],suites,primary) for p in pp],
                    suites={s:{metric:float(np.mean([all_metrics[mode][k][s][metric] for k in keys]))
                               for metric in ['actual','predicted','bias_pp','score_error_pp','subject_mae_pp','nll','brier','auroc','prediction_sd']}
                            for s in sorted(set(suites))})
        for method in ['logistic_score','logistic_nll','mlp_score','mlp_nll']:
            comparisons[budget]['aligned_minus_original/'+method]={scope:paired_interval(y,arrays['aligned'][method],arrays['original'][method],suites,groups,use)
                for scope,use in [('primary',primary),('gpqa',['gpqa_diamond'])]}
        for first,second in [('mlp_score','logistic_score'),('logistic_score','source_rate'),('mlp_score','source_rate')]:
            comparisons[budget]['aligned/'+first+'__minus__'+second]=paired_interval(y,arrays['aligned'][first],arrays['aligned'][second],suites,groups,primary)
    mmlu=suites!='gpqa_diamond'
    checks=dict(original_official_outcomes_unchanged=sha(root/'outcomes.npz')==lock['original_outcomes_sha256'],
        original_predictions_unchanged=sha(root/'predictions.npz')==lock['original_predictions_sha256'],
        original_results_unchanged=sha(root/'results.json')==lock['original_results_sha256'],
        original_heads_and_selection_unchanged=sha(root/'fit.json')==lock['original_fit_sha256'],
        all_28_prediction_vectors_present=len(aligned)==28,
        all_439_mmlu_predictions_exactly_unchanged=all(np.array_equal(p[mmlu],original[k][mmlu]) for k,p in aligned.items()),
        normalized_source_prompts_unchanged=lock['source_prompts_exactly_unchanged'],
        gpqa_full_198=int((suites=='gpqa_diamond').sum())==198,
        all_637_official_outcomes_binary=bool(np.isin(y,[0,1]).all()))
    assert all(checks.values())
    result=dict(completed_unix=time.time(),scope=protocol['status'],checks=checks,
        summaries=summaries,comparisons=comparisons,all_metrics=all_metrics,
        official_scores=read(root/'results.json')['official_scores'],cost=lock,
        reused_training=read(root/'fit.json')['selections'],
        original_protocol_unchanged=True,hashes=dict(predictions=sha(dest/'predictions.npz'),outcomes=sha(root/'outcomes.npz')))
    write(dest/'results.json',result);runner.data.commit()
    return result


@app.local_entrypoint()
def main(stage:str='pipeline'):
    for name in (['predict','evaluate'] if stage=='pipeline' else [stage]):
        result={'predict':predict,'evaluate':evaluate}[name].remote()
        target='alignment_lock' if name=='predict' else 'alignment_results'
        (HERE/f'{target}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(stage=name,complete=True,checks=result.get('checks'))),flush=True)
