"""User-requested diagnosis. All interventions are separate from official evaluation."""
import json
from pathlib import Path
import sys
import time

import modal
if not modal.is_local():
    sys.path.insert(0, '/root/score_confirmation')
import runner

HERE = runner.HERE
app = modal.App('cs467-score-overestimation-debug')


def context():
    import study
    from core import read, sha
    runner.data.reload()
    study.check_lock()
    root = study.R / 'overestimation_debug'
    root.mkdir(exist_ok=True)
    protocol = read(HERE/'debug_protocol.json')
    hashes = {n: sha(HERE/n) for n in ['debug_protocol.json', 'debug_overestimation.py']}
    registered = root/'registration.json'
    if registered.exists():
        assert read(registered)['sha256'] == hashes
    else:
        from core import write
        write(registered, dict(registered_unix=time.time(), sha256=hashes, protocol=protocol))
        runner.data.commit()
    return study.R, root, protocol


def heads(root, budget):
    import joblib
    import numpy as np
    import torch
    from core import read
    from fitting import mlp
    fit = read(root/'fit.json')
    folder = root/'weights'/budget
    scaler = joblib.load(folder/'scaler.joblib')
    models = {}
    for method, rules in fit['selections'][budget].items():
        for rule, choice in rules.items():
            models[method+'_'+rule] = []
            for seed in [467,468,469]:
                if method == 'logistic':
                    head = joblib.load(folder/f"logistic_{choice['config_value']}.joblib")
                else:
                    head = mlp(2051)
                    head.load_state_dict(torch.load(folder/f"mlp_{choice['config_value']}_e{choice['epoch']}_s{seed}.pt", map_location='cpu',weights_only=True))
                    head.eval()
                models[method+'_'+rule].append(head)
    return scaler, models


def forecasts(z, models):
    import numpy as np
    import torch
    x = np.column_stack([z, np.tile([0.,11/13,0.],(len(z),1))]).astype(np.float32)
    out = {}
    with torch.inference_mode():
        for key, models_ in models.items():
            out[key] = [m.predict_proba(x)[:,1] if key.startswith('logistic') else
                        m(torch.from_numpy(x)).squeeze(-1).sigmoid().numpy().astype(float)
                        for m in models_]
    return out


def distribution(values):
    import numpy as np
    a = np.asarray(values)
    return dict(mean=float(a.mean()),sd=float(a.std()),
                p05=float(np.quantile(a,.05)),median=float(np.median(a)),p95=float(np.quantile(a,.95)),
                min=float(a.min()),max=float(a.max()))


@app.function(image=runner.image,cpu=4,memory=16384,timeout=1200,volumes=runner.volumes,
              max_containers=1,scaledown_window=2,retries=0)
def geometry():
    import numpy as np
    import re
    import torch
    from sklearn.metrics import pairwise_distances,roc_auc_score
    from core import read, write, sha
    from official_gpqa.common import ANSWER_PATTERN_MULTICHOICE
    torch.set_num_threads(4)
    root, dest, protocol = context()
    if (dest/'geometry.json').exists():
        return read(dest/'geometry.json')
    source = np.load(root/'source_arrays.npz')
    query = np.load(root/'query_features.npy')
    metadata = read(root/'query_metadata.json')
    suites = np.array([r['suite'] for r in metadata])
    yq = np.load(root/'outcomes.npz')['y']
    saved = dict(np.load(root/'predictions.npz'))
    results = {}
    for budget in protocol['budgets']:
        split = np.load(root/'weights'/budget/'split.npz')
        train,dev = split['train'],split['dev']
        raw_train = source['features'][train]
        yy = source['labels'][train]
        scaler, models = heads(root,budget)
        ztrain = scaler.transform(raw_train).astype(np.float32)
        groups = {'source_train':(raw_train,yy),'source_dev':(source['features'][dev],source['labels'][dev])}
        groups.update({s:(query[suites==s],yq[suites==s]) for s in sorted(set(suites))})
        result = {}
        for name,(raw,y) in groups.items():
            z = scaler.transform(raw).astype(np.float32)
            predicted = forecasts(z,models)
            item = dict(n=len(y),actual=float(y.mean()),centroid_rms=float(np.sqrt(np.mean(z.mean(0)**2))),
                        predictions={},neighborhoods={},logistic_decomposition={})
            for method, arrays in predicted.items():
                item['predictions'][method] = [dict(
                    **distribution(p),mean_on_success=float(p[y==1].mean()) if (y==1).any() else None,
                    mean_on_failure=float(p[y==0].mean()) if (y==0).any() else None,
                    auroc=float(roc_auc_score(y,p)) if len(set(y))==2 else None,
                    fraction_gt95=float((p>.95).mean())) for p in arrays]
                if name in set(suites):
                    method_,rule = method.split('_')
                    assert all(np.allclose(p,saved[f'{budget}__{method_}__{rule}__s{seed}'][suites==name],atol=2e-6)
                               for p,seed in zip(arrays,[467,468,469]))
            if name != 'source_train':
                for metric in ['raw_cosine','standardized_euclidean']:
                    a,b,dist = (raw,raw_train,'cosine') if metric=='raw_cosine' else (z,ztrain,'euclidean')
                    distances = pairwise_distances(a,b,metric=dist)
                    order = np.argsort(distances,axis=1)[:,:20]
                    closest_positive = distances[:,yy==1].min(1)
                    closest_negative = distances[:,yy==0].min(1)
                    if metric == 'standardized_euclidean':
                        distances = distances/np.sqrt(2048)
                        closest_positive /= np.sqrt(2048)
                        closest_negative /= np.sqrt(2048)
                    item['neighborhoods'][metric] = dict(
                        closest_distance=distribution(np.take_along_axis(distances,order[:,:1],axis=1).ravel()),
                        nearest20_success_rate=distribution(yy[order].mean(1)),
                        closest_case_success_rate=float(yy[order[:,0]].mean()),
                        positive_class_closer_fraction=float((closest_positive<closest_negative).mean()),
                        closest_positive_distance=distribution(closest_positive),
                        closest_negative_distance=distribution(closest_negative),
                        source_train_success_rate=float(yy.mean()))
                centered = z-z.mean(0,keepdims=True)
                item['mean_shift_removed_predictions'] = {k:[float(p.mean()) for p in v]
                                                         for k,v in forecasts(centered,models).items()}
            for rule in ['score','nll']:
                head = models['logistic_'+rule][0]
                w = head.coef_[0,:2048]
                mean = z.mean(0).astype(float)
                contribution = mean*w
                base = float(head.intercept_[0]+head.coef_[0,2049]*(11/13))
                scale_order = np.argsort(scaler.scale_)
                quartiles = np.array_split(scale_order,4)
                high_shift = np.argsort(np.abs(mean))[-205:]
                zpos,zneg = ztrain[yy==1].mean(0),ztrain[yy==0].mean(0)
                direction = zpos-zneg
                item['logistic_decomposition'][rule] = dict(
                    source_mean_logit=base,mean_feature_contribution=float(contribution.sum()),
                    target_mean_logit=float(base+contribution.sum()),weight_norm=float(np.linalg.norm(w)),
                    contribution_by_source_scale_quartile_low_to_high=[float(contribution[q].sum()) for q in quartiles],
                    absolute_largest_shift10percent_contribution=float(contribution[high_shift].sum()),
                    source_scale_quantiles=np.quantile(scaler.scale_,[0,.25,.5,.75,1]).tolist(),
                    displacement_cosine_success_minus_failure=float(np.dot(mean,direction)/(np.linalg.norm(mean)*np.linalg.norm(direction)+1e-15)),
                    distance_to_success_centroid_rms=float(np.sqrt(np.mean((mean-zpos)**2))),
                    distance_to_failure_centroid_rms=float(np.sqrt(np.mean((mean-zneg)**2))))
            result[name]=item
        results[budget]=result
    answers=read(root/'gpqa_answers.json')
    gpqa={}
    for key,mask in {
        'parsed':[re.search(ANSWER_PATTERN_MULTICHOICE,a['text']) is not None for a in answers],
        'unparsed':[re.search(ANSWER_PATTERN_MULTICHOICE,a['text']) is None for a in answers],
        'length_limit':[a['finish_reason']=='length' for a in answers],
        'normal_stop':[a['finish_reason']=='stop' for a in answers]
    }.items():
        ii=np.array(mask,dtype=bool)
        gpqa[key]=dict(n=int(ii.sum()),correct=int(yq[suites=='gpqa_diamond'][ii].sum()),
                       mean_tokens=float(np.mean([a['generated_tokens'] for a,k in zip(answers,mask) if k])) if ii.any() else None)
    out=dict(budgets=results,gpqa_original_parse_status=gpqa,
             original_hashes={n:sha(root/f'{n}.npz') for n in ['predictions','outcomes']},
             all_saved_predictions_recomputed=True,scope=protocol['status'])
    write(dest/'geometry.json',out);runner.data.commit()
    return out


@app.function(image=runner.image,cpu=8,memory=49152,gpu='A100-80GB',timeout=1800,
              volumes=runner.volumes,max_containers=1,scaledown_window=2,retries=0)
def format_probe():
    import numpy as np
    import torch
    from transformers import AutoModel,AutoTokenizer
    from core import read,rows,sha,write
    import study
    torch.set_num_threads(4)
    root,dest,protocol=context()
    if (dest/'format_probe.json').exists():
        return read(dest/'format_probe.json')
    started=time.monotonic()
    tok=AutoTokenizer.from_pretrained(study.P['solver']['model'],revision=study.P['solver']['revision'])
    source=np.load(root/'source_arrays.npz')
    train=np.load(root/'weights/128/split.npz')['train']
    source_records=rows(study.S/'records.jsonl')
    original_indices=source['original_indices'][train]
    source_text=[source_records[i]['payload']['task']['text'] for i in original_indices]
    gpqa=read(root/'gpqa_questions.json')
    query_prompts=rows(root/'prompts.jsonl')
    meta=read(root/'query_metadata.json')
    gpqa_indices=[i for i,r in enumerate(meta) if r['suite']=='gpqa_diamond']
    def chat(text):
        return tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,
                                       add_generation_prompt=True,enable_thinking=False)
    gpqa_text=[q['messages'][0]['content'] for q in gpqa]
    prefix=protocol['answer_prefix']
    variants={
        'gpqa_original_chat':[p['text'] for i,p in enumerate(query_prompts) if i in gpqa_indices],
        'gpqa_raw_user_text':gpqa_text,
        'gpqa_raw_plus_answer_prefix':[t+prefix for t in gpqa_text],
        'gpqa_chat_plus_answer_prefix':[chat(t)+prefix for t in gpqa_text],
        'source_original_raw':source_text,
        'source_chat_wrapped':[chat(t) for t in source_text],
        'source_chat_plus_answer_prefix':[chat(t)+prefix for t in source_text]
    }
    assert variants['gpqa_original_chat']==[chat(t) for t in gpqa_text]
    assert all(t.endswith("Answer: Let's think step by step.") for t in source_text)
    tokens={k:[tok(t)['input_ids'] for t in v] for k,v in variants.items()}
    assert max(len(t) for v in tokens.values() for t in v)<=8192
    model=AutoModel.from_pretrained(study.P['solver']['model'],revision=study.P['solver']['revision'],
                                   torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    features={};times={};checks={}
    with torch.inference_mode():
        for key,sequences in tokens.items():
            order=sorted(range(len(sequences)),key=lambda i:len(sequences[i]))
            values=np.empty((len(order),2048),np.float32)
            torch.cuda.synchronize();start=time.perf_counter()
            for offset in range(0,len(order),8):
                ii=order[offset:offset+8];width=max(len(sequences[i]) for i in ii)
                ids=torch.full((len(ii),width),tok.pad_token_id,device='cuda',dtype=torch.long)
                mask=torch.zeros_like(ids)
                for j,i in enumerate(ii):
                    ids[j,-len(sequences[i]):]=torch.tensor(sequences[i],device='cuda');mask[j,-len(sequences[i]):]=1
                out=model(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False)
                values[ii]=out.last_hidden_state[:,-1].float().cpu().numpy()
            torch.cuda.synchronize();times[key]=time.perf_counter()-start;features[key]=values
            print(json.dumps(dict(variant=key,n=len(order),seconds=times[key])),flush=True)
    for key,reference in [('source_original_raw',source['features'][train]),
                          ('gpqa_original_chat',np.load(root/'query_features.npy')[gpqa_indices])]:
        got=features[key]
        cosine=(got*reference).sum(1)/np.sqrt((got**2).sum(1)*(reference**2).sum(1))
        checks[key]=dict(min_cosine=float(cosine.min()),mean_cosine=float(cosine.mean()))
        assert cosine.min()>.995 and cosine.mean()>.999
    del model;torch.cuda.empty_cache()
    np.savez(dest/'format_features.npz',**features)
    output={}
    for budget in protocol['budgets']:
        scaler,models=heads(root,budget)
        output[budget]={}
        basepred={}
        for key,raw in features.items():
            z=scaler.transform(raw).astype(np.float32)
            pp=forecasts(z,models);basepred[key]=pp
            output[budget][key]=dict(n=len(raw),centroid_rms=float(np.sqrt(np.mean(z.mean(0)**2))),
                methods={k:dict(mean_by_seed=[float(v.mean()) for v in values],
                                fraction_gt95_by_seed=[float((v>.95).mean()) for v in values]) for k,values in pp.items()})
        for key in features:
            baseline='gpqa_original_chat' if key.startswith('gpqa') else 'source_original_raw'
            output[budget][key]['paired_delta_pp']={
                method:[distribution(100*(a-b)) for a,b in zip(pp,basepred[baseline][method])]
                for method,pp in basepred[key].items()}
    out=dict(variants=output,times=times,seconds=time.monotonic()-started,anchor_checks=checks,
             features_sha256=sha(dest/'format_features.npz'),
             final_tokens={key:dict(token_ids=sorted({t[-1] for t in value}),
                                   token_count_range=[min(map(len,value)),max(map(len,value))]) for key,value in tokens.items()},
             no_generated_tokens=True,no_new_fit=True,
             original_hashes={n:sha(root/f'{n}.npz') for n in ['predictions','outcomes']},
             scope=protocol['counterfactual_scope'])
    study.check_lock();write(dest/'format_probe.json',out);runner.data.commit()
    return out


@app.local_entrypoint()
def main(stage:str='all'):
    for name in (['geometry','format_probe'] if stage=='all' else [stage]):
        result={'geometry':geometry,'format_probe':format_probe}[name].remote()
        (HERE/f'debug_{name}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(stage=name,complete=True)),flush=True)
