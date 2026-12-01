"""Fresh questions, frozen predictors, and unchanged official answer policies."""
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
from core import canonical,read,rows,sha,write

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
P=read(HERE/'protocol.json')
R=Path(P['run']);PARENT=Path(P['parent'])


def code_hashes():
    own=['confirm.py','execution.py','forecasting.py','evaluation.py','protocol.json','audit_protocol.json','preflight.py']
    base=['core.py','fitting.py','alignment_core.py','reader_core.py','debug_overestimation.py','runner.py','study.py',
          'official_io.py','official_sources.json','gpqa_sources.json','protocol.json']
    result={str(HERE/n):sha(HERE/n) for n in own}
    result.update({str(BASE/n):sha(BASE/n) for n in base})
    for directory in ['official','official_gpqa']:
        for path in (BASE/directory).rglob('*'):
            if path.is_file() and '__pycache__' not in str(path): result[str(path)]=sha(path)
    return result


def check():
    m=read(R/'manifest.json')
    assert m['code_sha256']==code_hashes(),'Frozen confirmation code changed'
    assert all(sha(Path(path))==digest for path,digest in m['frozen_files_sha256'].items()),'Frozen predictor artifact changed'
    assert all(sha(R/path)==digest for path,digest in m['artifacts_sha256'].items()),'Frozen input artifact changed'
    return m


def gpqa_evaluator(selected=None):
    from unittest.mock import patch
    import official_gpqa.gpqa_eval as module
    assert sha(R/'gpqa_main.csv')==P['gpqa']['csv_sha256']
    original_read=module.pandas.read_csv
    def loader(url,*args,**kwargs):
        assert url=='https://openaipublic.blob.core.windows.net/simple-evals/gpqa_main.csv'
        return original_read(R/'gpqa_main.csv',*args,**kwargs)
    with patch.object(module.pandas,'read_csv',side_effect=loader):
        evaluator=module.GPQAEval(n_repeats=1,variant='main',num_examples=None)
    assert len(evaluator.examples)==P['gpqa']['full_main_n']
    if selected is not None:
        assert selected==sorted(set(selected))
        evaluator.examples=[evaluator.examples[i] for i in selected]
    return evaluator


def prepare(commit):
    import study
    import forecasting
    from transformers import AutoTokenizer
    from official_gpqa.common import format_multichoice_question
    from alignment_core import predictor_text
    import official_io as io
    study.check_lock()
    if (R/'manifest.json').exists(): return check()
    pre=read(R/'preflight.json')
    assert pre['audit_protocol_sha256']==sha(HERE/'audit_protocol.json')
    assert pre['audit_source_sha256']==sha(HERE/'preflight.py')
    assert sha(R/'eligible.jsonl')==P['eligible_sha256']==pre['eligible_sha256']
    assert pre['eligible_counts']==P['query_counts'] and pre['eligible_groups']==P['query_groups']
    assert all(sha(Path(path))==digest for path,digest in pre['source_sha256'].items())
    frozen=forecasting.fingerprints(PARENT)
    for path in [PARENT/'results.json',PARENT/'outcomes.npz',PARENT/'aligned_readout/predictions.npz',
                 PARENT/'aligned_readout/query_features.npy',PARENT/'predictor_protocol/predictions.npz']:
        frozen[str(path)]=sha(path)
    selected=rows(R/'eligible.jsonl');assert len(selected)==sum(P['query_counts'].values())==396
    ids=[r['task_id'] for r in selected]
    old_ids={r['task_id'] for r in read(PARENT/'query_metadata.json')}
    protected=set(read('/root/protected_history_hashes.json')['stem_sha256'])
    assert len(ids)==len(set(ids)) and not set(ids)&(old_ids|protected)
    tok=AutoTokenizer.from_pretrained(P['solver']['model'],revision=P['solver']['revision'])
    io.CODE=BASE;module=io.official()
    examples=read(Path(study.P['official_source_run'])/'validation.json')
    records=[];metadata=[];solver_prompts=[];reader_prompts=[]
    for suite in ['mmlu_near_fresh','mmlu_broad_fresh']:
        use=sorted([r for r in selected if r['suite']==suite],key=lambda r:(r['group'],r['index']))
        for r in use:
            row=module.preprocess([copy.deepcopy(r['official'])])[0]
            prompt=io.fit_prompt(module,tok,examples,row)
            assert row['question'] in prompt['text'] and all(o in prompt['text'] for o in row['options'])
            text=predictor_text(text=prompt['text']);assert text==prompt['text']
            idx=len(metadata)
            records.append(dict(index=idx,role='fresh',official=row))
            metadata.append(dict(index=idx,suite=suite,group=r['group'],task_id=r['task_id']))
            solver_prompts.append(prompt);reader_prompts.append(dict(text=text,tokens=tok(text)['input_ids']))
    mmlu_n=len(records);assert mmlu_n==147
    folder=R/'mmlu';(folder/'qwen17').mkdir(parents=True,exist_ok=True)
    (folder/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    write(folder/'validation.json',examples)
    (folder/'qwen17/prompts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in solver_prompts))
    gpqa_rows=sorted([r for r in selected if r['dataset']=='gpqa_main'],key=lambda r:r['index'])
    selected_indices=[r['index'] for r in gpqa_rows]
    evaluator=gpqa_evaluator(selected_indices);questions=[]
    for saved,row in zip(gpqa_rows,evaluator.examples):
        assert saved['task_id']==hashlib.sha256(canonical(row['Question']).encode()).hexdigest()
        assert saved['record_id']==str(row['Record ID'])
        choices=[row['Correct Answer'],row['Incorrect Answer 1'],row['Incorrect Answer 2'],row['Incorrect Answer 3']]
        choices=[choices[i] for i in row['permutation']]
        body=format_multichoice_question(dict(zip('ABCD',choices))|{'Question':row['Question']})
        assert row['Question'] in body and all(c in body for c in choices)
        messages=[dict(role='user',content=body)]
        text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        tokens=tok(text)['input_ids'];assert len(tokens)+2048<=8192
        canonical_text=predictor_text(messages=messages)
        assert canonical_text==body+"\nAnswer: Let's think step by step."
        reader_tokens=tok(canonical_text)['input_ids'];assert len(reader_tokens)<=8192
        questions.append(dict(index=len(questions),main_index=saved['index'],messages=messages,
                              record_id=saved['record_id'],correct='ABCD'[choices.index(row['Correct Answer'])],
                              permutation=row['permutation']))
        idx=len(metadata);metadata.append(dict(index=idx,suite='gpqa_main_fresh',group=saved['group'],task_id=saved['task_id']))
        solver_prompts.append(dict(text=text,tokens=tokens))
        reader_prompts.append(dict(text=canonical_text,tokens=reader_tokens))
    assert len(questions)==249 and len(solver_prompts)==len(metadata)==len(reader_prompts)==396
    assert all(p['tokens'][-1]==13 for p in reader_prompts)
    assert all(set(p)=={'text','tokens'} for p in reader_prompts)
    assert {r['task_id'] for r in metadata}==set(ids)
    for name,values in [('solver_prompts.jsonl',solver_prompts),('reader_prompts.jsonl',reader_prompts),
                        ('reserve.jsonl',[dict(stem=r['stem']) for r in selected])]:
        (R/name).write_text(''.join(json.dumps(r)+'\n' for r in values))
    write(R/'query_metadata.json',metadata);write(R/'gpqa_questions.json',questions)
    original_fit=read(PARENT/'fit.json');moe=read(PARENT/'predictor_protocol/heads.json')
    artifacts=['eligible.jsonl','preflight.json','gpqa_main.csv','solver_prompts.jsonl','reader_prompts.jsonl',
               'query_metadata.json','gpqa_questions.json','reserve.jsonl','mmlu/records.jsonl',
               'mmlu/validation.json','mmlu/qwen17/prompts.jsonl']
    manifest=dict(registered_unix=time.time(),code_sha256=code_hashes(),frozen_files_sha256=frozen,
        artifacts_sha256={n:sha(R/n) for n in artifacts},query_counts=dict(Counter(r['suite'] for r in metadata)),
        query_groups=P['query_groups'],source_budgets=original_fit['budgets'],
        selections=dict(baselines=original_fit['selections'],experts={b:moe['selection'][b+'__aligned_existing'] for b in ['128','2183']}),
        prompt_tokens={s:dict(solver=[min(len(p['tokens']) for p,m in zip(solver_prompts,metadata) if m['suite']==s),
                                     max(len(p['tokens']) for p,m in zip(solver_prompts,metadata) if m['suite']==s)],
                             reader=[min(len(p['tokens']) for p,m in zip(reader_prompts,metadata) if m['suite']==s),
                                     max(len(p['tokens']) for p,m in zip(reader_prompts,metadata) if m['suite']==s)]) for s in P['query_counts']},
        no_overlap_with_old_query_or_protected_hashes=True,official_prompt_content_preserved=True,
        gpqa_full_list_permuted_before_subset=True,all_reader_endpoint_ids=13,new_fit_count=0,new_outcomes_exist=False)
    for absolute in code_hashes():
        path=Path(absolute);target=R/'code'/path.relative_to(BASE);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes())
    write(R/'manifest.json',manifest);commit();return manifest


def extract(commit):
    import torch
    from transformers import AutoModel,AutoTokenizer
    check()
    if (R/'extract.json').exists(): return read(R/'extract.json')
    started=time.monotonic();prompts=rows(R/'reader_prompts.jsonl');metadata=read(R/'query_metadata.json')
    tok=AutoTokenizer.from_pretrained(P['solver']['model'],revision=P['solver']['revision'])
    model=AutoModel.from_pretrained(P['solver']['model'],revision=P['solver']['revision'],
                                    torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
    def batch(sequences):
        width=max(map(len,sequences));ids=torch.full((len(sequences),width),tok.pad_token_id,device='cuda',dtype=torch.long)
        mask=torch.zeros_like(ids)
        for j,seq in enumerate(sequences): ids[j,-len(seq):]=torch.tensor(seq,device='cuda');mask[j,-len(seq):]=1
        return model(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False).last_hidden_state[:,-1].float()
    raw=np.empty((396,2048),np.float32);times={}
    with torch.inference_mode():
        anchors=read(PARENT/'anchors.json');observed=batch([a['tokens'] for a in anchors]).cpu().numpy()
        reference=np.load(PARENT/'source_arrays.npz')['features'][[a['position'] for a in anchors]]
        cosine=np.sum(observed*reference,axis=1)/np.sqrt(np.sum(observed**2,axis=1)*np.sum(reference**2,axis=1))
        assert cosine.min()>.995 and cosine.mean()>.999
        for suite in P['query_counts']:
            ii=sorted([i for i,m in enumerate(metadata) if m['suite']==suite],key=lambda i:len(prompts[i]['tokens']))
            torch.cuda.synchronize();start=time.perf_counter()
            for off in range(0,len(ii),8):
                use=ii[off:off+8];raw[use]=batch([prompts[i]['tokens'] for i in use]).cpu().numpy()
            torch.cuda.synchronize();times[suite]=dict(seconds=time.perf_counter()-start,n=len(ii),prompt_tokens=sum(len(prompts[i]['tokens']) for i in ii))
    assert np.isfinite(raw).all() and all(not p.requires_grad and p.grad is None for p in model.parameters())
    np.save(R/'query_features.npy',raw)
    result=dict(completed_unix=time.time(),seconds=time.monotonic()-started,by_suite=times,
                anchor_cosines=cosine.tolist(),features_sha256=sha(R/'query_features.npy'),backbone_frozen=True,
                gpu=torch.cuda.get_device_name(),new_generated_tokens=0)
    write(R/'extract.json',result);commit();return result


def predict(commit):
    import forecasting
    check()
    if (R/'prediction_lock.json').exists(): return read(R/'prediction_lock.json')
    assert sha(R/'query_features.npy')==read(R/'extract.json')['features_sha256']
    started=time.monotonic();replay=forecasting.verify_parent_replay(PARENT)
    metadata=read(R/'query_metadata.json');raw=np.load(R/'query_features.npy')
    groups=np.array([m['group'] for m in metadata]);suites=np.array([m['suite'] for m in metadata])
    p,diagnostics=forecasting.predict(PARENT,raw,groups,suites)
    np.savez(R/'predictions.npz',**p)
    assert not any((R/n).exists() for n in ['generate_mmlu.json','generate_gpqa.json','outcomes.npz'])
    assert not list((R/'mmlu/qwen17/answers').glob('*.json')) and not (R/'gpqa_answers.json').exists()
    result=dict(locked_unix=time.time(),seconds=time.monotonic()-started,prediction_count=len(p),
        predictions_sha256=sha(R/'predictions.npz'),features_sha256=sha(R/'query_features.npy'),
        manifest_sha256=sha(R/'manifest.json'),parent_replay=replay,diagnostics=diagnostics,
        new_outcomes_exist=False,new_fit_count=0)
    write(R/'prediction_lock.json',result);commit();return result


def check_lock():
    check();lock=read(R/'prediction_lock.json')
    assert sha(R/'predictions.npz')==lock['predictions_sha256']
    assert sha(R/'query_features.npy')==lock['features_sha256']
    assert sha(R/'manifest.json')==lock['manifest_sha256']
    return lock


def generate_mmlu(commit):
    import torch
    from huggingface_hub import snapshot_download
    import official_io as io
    check_lock()
    if (R/'generate_mmlu.json').exists(): return read(R/'generate_mmlu.json')
    io.CODE=BASE;io.ROOT=R/'mmlu';module=io.official()
    weights=snapshot_download(P['solver']['model'],revision=P['solver']['revision'],
        allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken','merges.txt'])
    module.args.model=weights
    original=module.LLM;module.LLM=lambda **kw:original(**kw,max_num_seqs=64,max_num_batched_tokens=8192)
    random.seed(P['mmlu']['rng_seed']);model,tok=module.load_model()
    assert model[1].temperature==0 and model[1].max_tokens==2048 and model[1].stop==['Question:']
    started=time.time();summaries={}
    for suite in ['mmlu_near_fresh','mmlu_broad_fresh']:
        for category in sorted(P['query_groups'][suite]):
            summaries[category]=io.run_category('qwen17',category,module,model,tok,commit)
    result=dict(started_unix=started,completed_unix=time.time(),seconds=sum(v['seconds'] for v in summaries.values()),
                categories=summaries,full_answers=sum(v['questions'] for v in summaries.values()),gpu=torch.cuda.get_device_name())
    assert result['full_answers']==147
    write(R/'generate_mmlu.json',result);commit();return result


def generate_gpqa(commit):
    import re
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    from huggingface_hub import snapshot_download
    from official_gpqa.types import SamplerResponse
    from official_gpqa.common import ANSWER_PATTERN_MULTICHOICE
    check_lock()
    if (R/'generate_gpqa.json').exists(): return read(R/'generate_gpqa.json')
    metadata=read(R/'query_metadata.json');prompts=rows(R/'solver_prompts.jsonl');questions=read(R/'gpqa_questions.json')
    indices=[i for i,m in enumerate(metadata) if m['suite']=='gpqa_main_fresh']
    weights=snapshot_download(P['solver']['model'],revision=P['solver']['revision'],
        allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken','merges.txt'])
    tok=AutoTokenizer.from_pretrained(weights)
    model=LLM(model=weights,dtype='bfloat16',max_model_len=8192,gpu_memory_utilization=.8,
              max_num_seqs=64,max_num_batched_tokens=8192,enable_prefix_caching=False)
    sampling=SamplingParams(temperature=0,max_tokens=2048,seed=4671129)
    started=time.time();output=model.generate([prompts[i]['text'] for i in indices],sampling);elapsed=time.time()-started
    assert all(list(out.prompt_token_ids)==prompts[i]['tokens'] for out,i in zip(output,indices))
    answers=[];labels=[]
    for q,out in zip(questions,output):
        response=out.outputs[0].text;match=re.search(ANSWER_PATTERN_MULTICHOICE,response)
        label=int(match is not None and match.group(1)==q['correct']);labels.append(label)
        answers.append(dict(index=q['index'],text=response,score=label,generated_tokens=len(out.outputs[0].token_ids),
                            finish_reason=out.outputs[0].finish_reason,parsed=match is not None))
    write(R/'gpqa_answers.json',answers)
    cache={q['messages'][0]['content']:(q,a) for q,a in zip(questions,answers)};assert len(cache)==249
    class CachedSampler:
        def _pack_message(self,content,role): return dict(role=role,content=content)
        def __call__(self,messages):
            q,a=cache[messages[0]['content']]
            text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            assert text==prompts[indices[q['index']]]['text']
            return SamplerResponse(a['text'],messages,{})
    start=time.monotonic()
    official=gpqa_evaluator([q['main_index'] for q in questions])(CachedSampler())
    assert abs(official.score-float(np.mean(labels)))<1e-12
    np.save(R/'gpqa_labels.npy',np.array(labels))
    result=dict(started_unix=started,completed_unix=time.time(),seconds=elapsed,grading_seconds=time.monotonic()-start,
                n=249,official_score=official.score,official_replay=True,answers_sha256=sha(R/'gpqa_answers.json'),
                labels_sha256=sha(R/'gpqa_labels.npy'),generated_tokens=sum(a['generated_tokens'] for a in answers),
                unparsed=sum(not a['parsed'] for a in answers),gpu=torch.cuda.get_device_name())
    write(R/'generate_gpqa.json',result);commit();return result


def evaluate(commit):
    from evaluation import run
    return run(commit)
