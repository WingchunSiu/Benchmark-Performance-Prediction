"""Independent final-option consistency audit; never rewrites training labels."""
import json
from pathlib import Path
import modal
from remote_audit import image,cache,data,SOURCES

app=modal.App('cs467-public-label-audit-20261023')
LOCAL=Path(__file__).resolve().parent
eval_image=image.pip_install('scikit-learn==1.6.1','scipy==1.15.2').add_local_file(LOCAL/'remote_audit.py','/root/remote_audit.py')
image=image.add_local_file(LOCAL/'remote_audit.py','/root/remote_audit.py')

@app.function(image=image,cpu=2,memory=4096,timeout=600,volumes={'/cache':cache,'/runs':data})
def audit_labels():
    import re,unicodedata,hashlib
    from collections import Counter,defaultdict
    from datetime import datetime,timezone
    from huggingface_hub import hf_hub_download
    domain='mmlu'; source=SOURCES[domain]
    path=Path(hf_hub_download(source['id'],'graded_dataset_generations.jsonl',repo_type='dataset',revision=source['revision'],cache_dir='/runs/gcm-audit-v1/raw_cache'))
    norm=lambda s:re.sub(r'\s+',' ',unicodedata.normalize('NFKC',s)).strip().casefold()
    counts=defaultdict(Counter); parsed={}; examples=[]
    with path.open() as f:
        for i,line in enumerate(f):
            r=json.loads(line); count=counts[r['split']]; count['rows']+=1
            opts=dict(re.findall(r'^([A-D])\.\s*(.*?)(?=\n[A-D]\.\s|\nAnswer:|\Z)',r['input_prompt'],re.M|re.S))
            gold=[a for a,v in opts.items() if len(r['correct_answer'])==1 and norm(v)==norm(r['correct_answer'][0])]
            if len(gold)!=1:continue
            count['gold_option_mapped']+=1
            t=re.sub(r'[*_`]', '', r['cleaned_model_completion'])
            matches=list(re.finditer(r'(?:final\s+answer|correct\s+answer|answer|correct\s+option)\s*(?:is\s*|:\s*|=\s*)(?:option\s*)?\(?([A-D])\)?(?=[.\s:]|$)',t,re.I))
            if not matches:continue
            m=matches[-1]
            if len(t)-m.start()>600:continue
            following=t[m.end():]
            # Reject obvious multi-option answers such as "A and B" or "A, B".
            if re.match(r'\s*(?:,|/|and\b|or\b)',following,re.I):continue
            letter=m.group(1).upper(); y=int(letter==gold[0]); pub=int(r['is_correct']=='yes')
            count['final_option_parsed']+=1; count['agreement' if y==pub else 'disagreement']+=1
            if y!=pub:count['published_yes_parser_no' if pub else 'published_no_parser_yes']+=1
            parsed[f'mmlu:{i}']={'label':y,'gold_option':gold[0],'predicted_option':letter,'published_label':pub}
            if y!=pub and r['split']=='train' and len(examples)<5:
                examples.append({'source_row':i,'published_label':pub,'reference_option':gold[0],'parsed_option':letter,'reference':r['correct_answer'],'response_tail':t[-800:]})
    root=Path('/runs/gcm-audit-v1'); dest=root/'independent_mmlu_final_options.json'
    dest.write_text(json.dumps(parsed))
    result={'utc':datetime.now(timezone.utc).isoformat(),'counts':{k:dict(v) for k,v in counts.items()},
        'parsed_file_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'train_disagreement_examples':examples,
        'interpretation':'Final-option consistency check on a parsable subset, not a population label-error estimate. Explicit final options can themselves conflict with verbal answers. No original labels were overwritten.',
        'supplemental_plan':'After primary models are fixed, report published-label and independent-final-option metrics on the same parsable MMLU test slice, including coverage. No selection or retraining on test labels.'}
    (root/'final_option_audit.json').write_text(json.dumps(result,indent=2)); data.commit(); return result

@app.function(image=eval_image,cpu=2,memory=4096,timeout=21600,volumes={'/runs':data})
def follow_evaluation():
    import time,hashlib
    import numpy as np
    from sklearn.metrics import roc_auc_score
    root=Path('/runs/cs467-public-outcomes-qwen3-20261023-v1'); audit_root=Path('/runs/gcm-audit-v1')
    # This is a finite dependency in the experiment workflow, not a recurring monitor.
    start=time.monotonic()
    while time.monotonic()-start<21000:
        data.reload()
        if (root/'metrics.json').exists() and (audit_root/'final_option_audit.json').exists():break
        status=root/'status.json'
        if status.exists() and json.loads(status.read_text()).get('state')=='failed':
            return {'state':'stopped','reason':'primary experiment failed/cancelled','primary_status':json.loads(status.read_text())}
        time.sleep(45)
    else:raise RuntimeError('Primary metrics or label audit not available before deadline')
    audit=json.loads((audit_root/'final_option_audit.json').read_text())
    label_path=audit_root/'independent_mmlu_final_options.json'
    assert hashlib.sha256(label_path.read_bytes()).hexdigest()==audit['parsed_file_sha256']
    independent=json.loads(label_path.read_text())
    with (root/'records.jsonl').open() as f: records={r['index']:r for line in f if (r:=json.loads(line))}
    with np.load(root/'test_predictions.npz') as f: arrays={k:f[k].copy() for k in f.files}
    ids=arrays.pop('ids'); select=np.array([records[int(i)]['source_index'] in independent for i in ids])
    selected=ids[select]; labels=[independent[records[int(i)]['source_index']] for i in selected]
    yy=np.array([r['label'] for r in labels]); published=np.array([r['published_label'] for r in labels])
    def score(p,y):
        p=np.clip(p,1e-7,1-1e-7)
        return {'nll':float(np.mean(-y*np.log(p)-(1-y)*np.log1p(-p))),'brier':float(np.mean((p-y)**2)),
            'auroc':float(roc_auc_score(y,p)),'mean_prediction':float(p.mean()),'success':float(y.mean())}
    methods={name:{'published_labels':score(p[select],published),'independent_final_option':score(p[select],yy)} for name,p in arrays.items()}
    rng=np.random.default_rng(4671023); comparisons={}
    for baseline in ['frozen','tfidf','constant','subject_prior']:
        a=np.clip(arrays['lora'][select],1e-7,1-1e-7);b=np.clip(arrays[baseline][select],1e-7,1-1e-7)
        diff=(-yy*np.log(a)-(1-yy)*np.log1p(-a))-(-yy*np.log(b)-(1-yy)*np.log1p(-b))
        boot=[float(diff[rng.integers(0,len(yy),len(yy))].mean()) for _ in range(2000)]
        comparisons['lora_minus_'+baseline]={'nll_difference':float(diff.mean()),'paired_question_ci95':np.percentile(boot,[2.5,97.5]).tolist()}
    mmlu_total=sum(records[int(i)]['domain']=='mmlu' for i in ids)
    out={'questions':len(selected),'total_mmlu_test':mmlu_total,'coverage':len(selected)/mmlu_total,
        'label_disagreements':int(np.sum(yy!=published)),'methods':methods,'comparisons':comparisons,
        'scope':'Supplemental parsable-final-option MMLU test slice only; selection depends on output form. Not a full-population error-rate estimate. No retraining or model selection using these test labels.',
        'audit_sha256':hashlib.sha256((audit_root/'final_option_audit.json').read_bytes()).hexdigest()}
    (root/'label_sensitivity.json').write_text(json.dumps(out,indent=2))
    lines=['# Final-option label sensitivity','',f'Parsable MMLU test coverage: {len(selected)}/{mmlu_total}. Label disagreements: {int(np.sum(yy!=published))}.','',
        '| Predictor | Published NLL on this slice | Independent option NLL | Independent option AUROC |','|---|---:|---:|---:|']
    for name,m in methods.items():lines.append(f"| {name} | {m['published_labels']['nll']:.5f} | {m['independent_final_option']['nll']:.5f} | {m['independent_final_option']['auroc']:.4f} |")
    lines+=['',out['scope']]; (root/'LABEL_SENSITIVITY.md').write_text('\n'.join(lines)+'\n'); data.commit();return out

@app.local_entrypoint()
def main(stage:str='audit'):
    if stage=='audit':result=audit_labels.remote()
    elif stage=='follow':result=follow_evaluation.remote()
    else:raise ValueError(stage)
    (LOCAL/f'label_{stage}_metadata.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
