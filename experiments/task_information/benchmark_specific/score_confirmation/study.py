"""Prospective fixed-checkpoint score transfer; raw examples remain on Modal."""
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np

from core import canonical, paired_interval, primary_error, read, rows, score_metrics, sha, write

CODE=Path(__file__).resolve().parent
P=read(CODE/'protocol.json')
R=Path(P['run'])
S=Path(P['source'])


def code_hashes():
    files=['runner.py','study.py','fitting.py','core.py','protocol.json','official_io.py',
           'official_sources.json','gpqa_sources.json']
    files += [str(p.relative_to(CODE)) for folder in ['official','official_gpqa']
              for p in sorted((CODE/folder).rglob('*')) if p.is_file() and '__pycache__' not in str(p)]
    return {name:sha(CODE/name) for name in files}


def check():
    m=read(R/'manifest.json')
    assert m['code_sha256']==code_hashes(), 'Registered code changed'
    assert all(sha(Path(path))==digest for path,digest in m['source_sha256'].items())
    assert all(sha(R/path)==digest for path,digest in m['artifacts_sha256'].items())
    return m


def gpqa_evaluator():
    from official_gpqa.gpqa_eval import GPQAEval
    from urllib.request import urlopen
    raw=urlopen(read(CODE/'gpqa_sources.json')['dataset_url'],timeout=90).read()
    assert hashlib.sha256(raw).hexdigest()==P['gpqa']['csv_sha256']
    result=GPQAEval(n_repeats=1,variant='diamond',num_examples=None)
    assert len(result.examples)==198
    return result


def prepare(commit):
    from transformers import AutoTokenizer
    from official_gpqa.common import format_multichoice_question
    import official_io as io

    if (R/'manifest.json').exists():
        return check()
    pre=read(R/'preflight.json')
    assert pre['gpqa']['exact_historical_overlap']==pre['gpqa']['lexical_ge_080']==0
    assert sha(R/'eligible_pool.jsonl')==P['mmlu']['eligible_pool_sha256']
    assert sha(R/'gpqa_diamond.csv')==P['gpqa']['csv_sha256']
    for name, spec in read(CODE/'gpqa_sources.json')['files'].items():
        assert sha(CODE/'official_gpqa'/name)==spec['sha256']
    io.CODE=CODE
    module=io.official()
    tok=AutoTokenizer.from_pretrained(P['solver']['model'],revision=P['solver']['revision'])
    examples=read(Path(P['official_source_run'])/'validation.json')
    pool=rows(R/'eligible_pool.jsonl')
    selected,metadata,prompts=[],[],[]
    for suite, counts in P['mmlu']['suites'].items():
        for category,count in counts.items():
            candidates=sorted([r for r in pool if r['category']==category],key=lambda r:r['question_id'])
            random.Random(str(P['mmlu']['selection_seed'])+'/'+category).shuffle(candidates)
            assert len(candidates)>=count
            for row in candidates[:count]:
                row=module.preprocess([copy.deepcopy(row)])[0]
                local=len(selected)
                selected.append(dict(index=local,role='fresh',official=row))
                text=row['question']
                metadata.append(dict(index=len(metadata),suite=suite,group=category,
                                     task_id=hashlib.sha256(canonical(text).encode()).hexdigest()))
                prompts.append(io.fit_prompt(module,tok,examples,row))
    mmlu_count=len(selected)
    assert mmlu_count==439
    F=R/'mmlu'
    (F/'qwen17').mkdir(parents=True,exist_ok=True)
    (F/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
    write(F/'validation.json',examples)
    (F/'qwen17/prompts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in prompts))
    evaluator=gpqa_evaluator()
    gpqa_questions=[]
    for row in evaluator.examples:
        choices=[row['Correct Answer'],row['Incorrect Answer 1'],row['Incorrect Answer 2'],row['Incorrect Answer 3']]
        choices=[choices[i] for i in row['permutation']]
        message=format_multichoice_question(dict(zip('ABCD',choices))|{'Question':row['Question']})
        messages=[dict(role='user',content=message)]
        text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        tokens=tok(text)['input_ids']
        assert len(tokens)+2048<=8192, 'No input truncation permitted'
        gpqa_questions.append(dict(index=len(gpqa_questions),messages=messages,
                                   correct='ABCD'[choices.index(row['Correct Answer'])],
                                   record_id=str(row['Record ID'])))
        metadata.append(dict(index=len(metadata),suite='gpqa_diamond',group=str(row['High-level domain']).lower(),
                             task_id=hashlib.sha256(canonical(row['Question']).encode()).hexdigest()))
        prompts.append(dict(text=text,tokens=tokens))
    assert len(metadata)==637 and len({r['task_id'] for r in metadata})==637
    assert len(prompts)==len(metadata)
    assert all(set(p)<= {'text','tokens','demonstrations'} for p in prompts)
    write(R/'gpqa_questions.json',gpqa_questions)
    write(R/'query_metadata.json',metadata)
    (R/'prompts.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in prompts))
    # These reservations become visible to future project runs before any fitting.
    reserve=[{'stem':r['official']['question']} for r in selected]
    reserve += [{'stem':r['Question']} for r in evaluator.examples]
    (R/'reserve.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in reserve))
    records=rows(S/'records.jsonl')
    indices=np.array([r['index'] for r in records if r['role'] in ['train','dev']])
    source_rows=[records[i] for i in indices]
    features=np.load(S/'solver.npy',mmap_mode='r')[indices].astype(np.float32)
    labels=np.load(S/'fit_labels.npy')[indices]
    assert np.isin(labels,[0,1]).all() and len(indices)==2183
    assert np.isfinite(features).all() and features.shape==(2183,2048)
    np.savez(R/'source_arrays.npz',features=features,labels=labels,
             groups=np.array([r['group'] for r in source_rows]),roles=np.array([r['role'] for r in source_rows]),
             original_indices=indices)
    # Verify live prefill extraction matches the cached training representation.
    anchors=[]
    for group in ['chemistry','engineering','math']:
        position=next(i for i,r in enumerate(source_rows) if r['group']==group and r['role']=='train')
        anchors.append(dict(position=position,tokens=tok(source_rows[position]['payload']['task']['text'])['input_ids']))
    write(R/'anchors.json',anchors)
    source_files=[S/name for name in ['records.jsonl','fit_labels.npy','solver.npy']]
    source_files += [Path(P['official_source_run'])/'validation.json']
    artifacts=['source_arrays.npz','query_metadata.json','prompts.jsonl','reserve.jsonl','anchors.json',
               'gpqa_questions.json','mmlu/records.jsonl','mmlu/validation.json','mmlu/qwen17/prompts.jsonl']
    manifest=dict(registered_unix=time.time(),code_sha256=code_hashes(),
                  source_sha256={str(path):sha(path) for path in source_files},
                  artifacts_sha256={path:sha(R/path) for path in artifacts},
                  preflight_sha256=sha(R/'preflight.json'),
                  query_counts=dict(Counter(r['suite'] for r in metadata)),
                  query_subject_counts={s:dict(Counter(r['group'] for r in metadata if r['suite']==s)) for s in sorted({r['suite'] for r in metadata})},
                  prompt_token_ranges={s:[min(len(p['tokens']) for p,r in zip(prompts,metadata) if r['suite']==s),max(len(p['tokens']) for p,r in zip(prompts,metadata) if r['suite']==s)] for s in sorted({r['suite'] for r in metadata})},
                  query_outcomes_exist=False,full_prompt_input_checked=True)
    for name in code_hashes():
        target=R/'code'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((CODE/name).read_bytes())
    write(R/'manifest.json',manifest)
    commit()
    return manifest


def fit(commit):
    check()
    from fitting import fit_all
    return fit_all(R,P,commit)


def extract(commit):
    import torch
    from transformers import AutoModel,AutoTokenizer
    check()
    if (R/'extract.json').exists():
        return read(R/'extract.json')
    started=time.monotonic()
    prompts=rows(R/'prompts.jsonl')
    metadata=read(R/'query_metadata.json')
    tok=AutoTokenizer.from_pretrained(P['solver']['model'],revision=P['solver']['revision'])
    model=AutoModel.from_pretrained(P['solver']['model'],revision=P['solver']['revision'],
                                   torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    assert model.config.hidden_size==2048
    def batch(sequences):
        width=max(map(len,sequences))
        ids=torch.full((len(sequences),width),tok.pad_token_id,device='cuda',dtype=torch.long)
        mask=torch.zeros_like(ids)
        for j,sequence in enumerate(sequences):
            ids[j,-len(sequence):]=torch.tensor(sequence,device='cuda')
            mask[j,-len(sequence):]=1
        return model(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False).last_hidden_state[:,-1].float()
    raw=np.empty((len(prompts),2048),np.float32)
    times={}
    with torch.inference_mode():
        anchor=read(R/'anchors.json')
        observed=batch([a['tokens'] for a in anchor]).cpu().numpy()
        reference=np.load(R/'source_arrays.npz')['features'][[a['position'] for a in anchor]]
        cosine=np.sum(observed*reference,axis=1)/np.sqrt(np.sum(observed**2,axis=1)*np.sum(reference**2,axis=1))
        assert cosine.min()>.995 and cosine.mean()>.999
        for suite in sorted({r['suite'] for r in metadata}):
            indices=[i for i,r in enumerate(metadata) if r['suite']==suite]
            indices.sort(key=lambda i:len(prompts[i]['tokens']))
            torch.cuda.synchronize()
            start=time.perf_counter()
            for offset in range(0,len(indices),8):
                ii=indices[offset:offset+8]
                raw[ii]=batch([prompts[i]['tokens'] for i in ii]).cpu().numpy()
            torch.cuda.synchronize()
            times[suite]=dict(seconds=time.perf_counter()-start,n=len(indices),
                              prompt_tokens=sum(len(prompts[i]['tokens']) for i in indices))
    assert np.isfinite(raw).all()
    np.save(R/'query_features.npy',raw)
    result=dict(completed_unix=time.time(),seconds=time.monotonic()-started,by_suite=times,
                anchor_cosines=cosine.tolist(),features_sha256=sha(R/'query_features.npy'),
                gpu=torch.cuda.get_device_name(),peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
                generated_query_tokens=0,scope='Measured HF prefill batch8 extraction incl. feature export; separate implementation from vLLM full generation.')
    write(R/'extract.json',result)
    commit()
    return result


def predict(commit):
    check()
    assert sha(R/'query_features.npy')==read(R/'extract.json')['features_sha256']
    from fitting import predict_all
    return predict_all(R,P,commit)


def check_lock():
    check()
    lock=read(R/'prediction_lock.json')
    assert sha(R/'predictions.npz')==lock['predictions_sha256']
    assert sha(R/'fit.json')==lock['fit_sha256']
    return lock


def generate_mmlu(commit):
    import torch
    from huggingface_hub import snapshot_download
    import official_io as io
    check_lock()
    if (R/'generate_mmlu.json').exists():
        return read(R/'generate_mmlu.json')
    io.CODE=CODE
    io.ROOT=R/'mmlu'
    module=io.official()
    weights=snapshot_download(P['solver']['model'],revision=P['solver']['revision'],allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken','merges.txt'])
    module.args.model=weights
    original=module.LLM
    module.LLM=lambda **kw:original(**kw,max_num_seqs=64,max_num_batched_tokens=8192)
    random.seed(P['mmlu']['rng_seed'])
    model,tok=module.load_model()
    assert model[1].temperature==0 and model[1].max_tokens==2048 and model[1].stop==['Question:']
    started=time.time()
    summaries={}
    for counts in P['mmlu']['suites'].values():
        for category in counts:
            summaries[category]=io.run_category('qwen17',category,module,model,tok,commit)
    result=dict(started_unix=started,completed_unix=time.time(),categories=summaries,
                full_answers=sum(v['questions'] for v in summaries.values()),gpu=torch.cuda.get_device_name())
    write(R/'generate_mmlu.json',result)
    commit()
    return result


def generate_gpqa(commit):
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    from huggingface_hub import snapshot_download
    from official_gpqa.types import SamplerResponse
    from official_gpqa.common import ANSWER_PATTERN_MULTICHOICE
    import re
    check_lock()
    if (R/'generate_gpqa.json').exists():
        return read(R/'generate_gpqa.json')
    metadata=read(R/'query_metadata.json')
    indices=[i for i,r in enumerate(metadata) if r['suite']=='gpqa_diamond']
    prompts=rows(R/'prompts.jsonl')
    questions=read(R/'gpqa_questions.json')
    weights=snapshot_download(P['solver']['model'],revision=P['solver']['revision'],allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken','merges.txt'])
    tok=AutoTokenizer.from_pretrained(weights)
    model=LLM(model=weights,dtype='bfloat16',max_model_len=8192,gpu_memory_utilization=.8,
              max_num_seqs=64,max_num_batched_tokens=8192,enable_prefix_caching=False)
    sampling=SamplingParams(temperature=0,max_tokens=2048,seed=4671128)
    started=time.time()
    output=model.generate([prompts[i]['text'] for i in indices],sampling)
    elapsed=time.time()-started
    assert all(list(out.prompt_token_ids)==prompts[i]['tokens'] for out,i in zip(output,indices))
    answers=[]
    labels=[]
    for q,out in zip(questions,output):
        response=out.outputs[0].text
        match=re.search(ANSWER_PATTERN_MULTICHOICE,response)
        label=int(match is not None and match.group(1)==q['correct'])
        labels.append(label)
        answers.append(dict(index=q['index'],text=response,score=label,
                            generated_tokens=len(out.outputs[0].token_ids),finish_reason=out.outputs[0].finish_reason))
    write(R/'gpqa_answers.json',answers)
    cache={q['messages'][0]['content']:a['text'] for q,a in zip(questions,answers)}
    assert len(cache)==198
    class CachedSampler:
        def _pack_message(self,content,role):
            return dict(role=role,content=content)
        def __call__(self,messages):
            text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            content=messages[0]['content']
            index=next(q['index'] for q in questions if q['messages'][0]['content']==content)
            assert text==prompts[indices[index]]['text']
            return SamplerResponse(cache[content],messages,{})
    grading_start=time.monotonic()
    official=gpqa_evaluator()(CachedSampler())
    assert abs(official.score-float(np.mean(labels)))<1e-12
    np.save(R/'gpqa_labels.npy',np.array(labels))
    result=dict(started_unix=started,completed_unix=time.time(),seconds=elapsed,
                grading_seconds=time.monotonic()-grading_start,n=198,official_score=official.score,
                generated_tokens=sum(a['generated_tokens'] for a in answers),
                finish_reasons=dict(Counter(a['finish_reason'] for a in answers)),
                labels_sha256=sha(R/'gpqa_labels.npy'),answers_sha256=sha(R/'gpqa_answers.json'),
                official_eval_replay_matches=True,n_repeats=1,greedy=True,
                gpu=torch.cuda.get_device_name())
    write(R/'generate_gpqa.json',result)
    commit()
    return result


def evaluate(commit):
    lock=check_lock()
    if (R/'results.json').exists():
        return read(R/'results.json')
    metadata=read(R/'query_metadata.json')
    suites=np.array([r['suite'] for r in metadata])
    groups=np.array([r['group'] for r in metadata])
    y=np.full(len(metadata),np.nan)
    generation=read(R/'generate_mmlu.json')
    for category in generation['categories']:
        values=read(R/'mmlu/qwen17/labels'/f'{category}.json')
        y[values['indices']]=values['labels']
    y[suites=='gpqa_diamond']=np.load(R/'gpqa_labels.npy')
    assert np.isin(y,[0,1]).all()
    np.savez(R/'outcomes.npz',y=y)
    predictions=dict(np.load(R/'predictions.npz'))
    all_metrics={key:{suite:score_metrics(y[suites==suite],p[suites==suite],groups[suites==suite])
                      for suite in sorted(set(suites))} for key,p in predictions.items()}
    summaries={}
    primary=P['evaluation']['primary_suites']
    comparisons={}
    for budget in P['budgets']:
        summaries[budget]={}
        arrays={}
        for method in ['logistic','mlp']:
            for rule in ['score','nll']:
                name=f'{method}_{rule}'
                keys=[f'{budget}__{method}__{rule}__s{seed}' for seed in P['seeds']]
                arrays[name]=[predictions[key] for key in keys]
                summaries[budget][name]=dict(primary_mae_pp=primary_error(y,arrays[name],suites,primary),
                    primary_mae_by_seed=[primary_error(y,[p],suites,primary) for p in arrays[name]],
                    suites={suite:{metric:float(np.mean([all_metrics[key][suite][metric] for key in keys]))
                                   for metric in ['score_error_pp','subject_mae_pp','nll','brier','predicted','actual']}
                            for suite in sorted(set(suites))})
        for name in ['source_rate','source_subject_rate']:
            arrays[name]=[predictions[f'{budget}__{name}']]
            summaries[budget][name]=dict(primary_mae_pp=primary_error(y,arrays[name],suites,primary),
                                         suites=all_metrics[f'{budget}__{name}'])
        comparisons[budget]={}
        for first,second in [('mlp_score','logistic_score'),('mlp_score','mlp_nll'),
                             ('logistic_score','logistic_nll'),('mlp_score','source_rate'),('logistic_score','source_rate')]:
            comparisons[budget][first+'__minus__'+second]=paired_interval(y,arrays[first],arrays[second],suites,groups,primary)
    # Direct target sampling is a separate labeling strategy, not free target calibration.
    sampling={}
    rng=np.random.default_rng(467112803)
    for suite in sorted(set(suites)):
        yy=y[suites==suite]
        sampling[suite]={}
        for n in P['evaluation']['target_sampling_controls']['budgets']:
            if n>len(yy):
                continue
            errors=np.array([yy[rng.choice(len(yy),n,replace=False)].mean()-yy.mean() for _ in range(5000)])
            sampling[suite][str(n)]=dict(mae_pp=float(100*np.abs(errors).mean()),rmse_pp=float(100*np.sqrt(np.mean(errors**2))),
                                         target_labels=n,source_labels=0)
    checks=dict(predictions_locked_before_mmlu=lock['locked_unix']<generation['started_unix'],
                predictions_locked_before_gpqa=lock['locked_unix']<read(R/'generate_gpqa.json')['started_unix'],
                all_queries_binary=bool(np.isin(y,[0,1]).all()),fresh_membership_unchanged=len(y)==637,
                gpqa_full_membership=int((suites=='gpqa_diamond').sum())==198,
                original_sources_unchanged=True,registered_code_unchanged=True,
                gpqa_official_replay=read(R/'generate_gpqa.json')['official_eval_replay_matches'])
    import official_io as io
    for category, summary in generation['categories'].items():
        state=read(R/'mmlu/qwen17/rng'/f'{category}.json')
        labels,after=io.replay_author_labels(read(R/'mmlu/qwen17/answers'/f'{category}.json'),state['before'])
        expected=read(R/'mmlu/qwen17/labels'/f'{category}.json')['labels']
        checks['mmlu_official_replay/'+category]=labels==expected and after==state['after']
    assert all(checks.values())
    result=dict(completed_unix=time.time(),summaries=summaries,comparisons=comparisons,
                all_metrics=all_metrics,target_sampling=sampling,checks=checks,
                official_scores={suite:dict(n=int((suites==suite).sum()),score=float(y[suites==suite].mean())) for suite in sorted(set(suites))},
                source_fit=read(R/'fit.json'),cost=dict(prefill=read(R/'extract.json'),prediction=lock,
                  mmlu_generation=generation,gpqa_generation=read(R/'generate_gpqa.json')),
                hashes=dict(outcomes=sha(R/'outcomes.npz'),predictions=sha(R/'predictions.npz'),manifest=sha(R/'manifest.json')),
                scope='Fresh fixed-checkpoint transfer; MMLU slices are subset scores, GPQA is full Diamond one-repeat greedy reference-protocol score. Not checkpoint-ranking validation.')
    write(R/'results.json',result)
    commit()
    return result
