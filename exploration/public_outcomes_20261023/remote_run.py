"""Public outcomes -> question-only probes and LoRA, entirely on Modal."""
import json
from pathlib import Path
import modal

LOCAL=Path(__file__).resolve().parent
app=modal.App('cs467-public-value-20261023')
cache=modal.Volume.from_name('cs467-self-success-cache')
data=modal.Volume.from_name('cs467-public-outcomes-20261023')
base=(modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.6.0','transformers==4.51.3','numpy==2.2.6','safetensors==0.5.3','accelerate==1.6.0','huggingface-hub==0.30.2')
    .env({'HF_HOME':'/cache/hf','HF_HUB_DISABLE_XET':'1','TOKENIZERS_PARALLELISM':'false','PYTHONPATH':'/root/experiment',
          'OMP_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'6','MKL_NUM_THREADS':'6'}))
cpu_base=base.pip_install('pandas==2.2.3','pyarrow==19.0.1','scikit-learn==1.6.1','scipy==1.15.2','joblib==1.4.2')
ignore=['*.log','*.pyc','__pycache__','*.partial']
cpu_image=cpu_base.add_local_dir(LOCAL,'/root/experiment',ignore=ignore)
gpu_image=cpu_base.pip_install('peft==0.15.2').add_local_dir(LOCAL,'/root/experiment',ignore=ignore)
mounts={'/cache':cache,'/runs':data}

def config(): return json.loads(Path('/root/experiment/protocol.json').read_text())
def root_for(p): return Path('/runs')/p['run_id']

@app.function(image=cpu_image,cpu=6,memory=16384,timeout=3600,retries=0,volumes=mounts)
def cpu_stage(stage):
    from scale_core import fit_baselines,read_jsonl,scores,sha,utc,write_json
    from public_core import prepare,fit_priors,prior_predictions,evaluate
    import numpy as np
    p=config(); data.reload(); root=root_for(p)
    if stage=='prepare':
        result=prepare(root,p)
        code=root/'code'; code.mkdir(exist_ok=True)
        for name in ['remote_run.py','public_core.py','scale_core.py','value_training.py','DESIGN.md']:
            (code/name).write_bytes((Path('/root/experiment')/name).read_bytes())
        write_json(root/'code_manifest.json',{f.name:sha(f) for f in code.iterdir() if f.is_file()})
    elif stage=='baseline':
        fit_priors(root,p); result=fit_baselines(root,p)
        records=[r for r in read_jsonl(root/'records.jsonl') if r['split']=='validation']
        with np.load(root/'validation_baselines.npz') as f: dev={k:f[k].copy() for k in f.files}
        assert np.array_equal(dev['ids'],np.array([r['index'] for r in records]))
        dev.update(prior_predictions(records,json.loads((root/'priors.json').read_text())))
        domains=np.array([r['domain'] for r in records])
        result['validation_per_domain']={}
        for d in ['all',*sorted(set(domains))]:
            mask=np.ones(len(records),dtype=bool) if d=='all' else domains==d
            result['validation_per_domain'][d]={k:scores(v[mask],dev['q'][mask]) for k,v in dev.items() if k not in ['ids','q']}
        write_json(root/'baselines.json',result)
    elif stage=='lock':
        paths=['protocol.json','manifest.json','records.jsonl','frozen_head.npz','text_baseline.joblib','priors.json',
               'training/best/state.pt','training/best/adapter/adapter_model.safetensors']
        result={'created_utc':utc(),'sha256':{name:sha(root/name) for name in paths},'selection':'validation NLL only'}
        lock=root/'MODEL_LOCK.json'
        if lock.exists():
            old=json.loads(lock.read_text()); assert old['sha256']==result['sha256']; result=old
        else: write_json(lock,result)
    elif stage=='evaluate': result=evaluate(root,p)
    else: raise ValueError(stage)
    data.commit(); cache.commit(); return result

@app.function(image=gpu_image,gpu='H100',cpu=8,memory=49152,timeout=10800,retries=0,
              max_containers=1,scaledown_window=5,volumes=mounts)
def gpu_stage(stage):
    from value_training import train,extract,predict_test
    p=config(); data.reload(); root=root_for(p)
    if stage=='smoke': result=train(root,p,data,smoke=True)
    elif stage=='features': result=extract(root,p,['train','validation'])
    elif stage=='train': result=train(root,p,data)
    elif stage=='predict': result=predict_test(root,p,data)
    else: raise ValueError(stage)
    data.commit(); cache.commit(); return result

@app.function(image=cpu_image,cpu=1,memory=2048,timeout=21600,retries=0,volumes=mounts)
def orchestrate():
    import traceback
    from scale_core import utc,write_json
    p=config(); root=root_for(p)
    def mark(phase,state='running',**kw):
        data.reload(); root.mkdir(parents=True,exist_ok=True)
        row={'utc':utc(),'phase':phase,'state':state,**kw}; write_json(root/'status.json',row); data.commit(); print(json.dumps(row),flush=True)
    try:
        mark('prepare'); manifest=cpu_stage.remote('prepare')
        data.reload()
        if (root/'metrics.json').exists(): mark('complete','completed'); return json.loads((root/'metrics.json').read_text())
        mark('gpu_smoke'); smoke=gpu_stage.remote('smoke')
        assert smoke['max_observed_lora_gradient_norm']>0 and smoke['checkpoint_prediction_roundtrip_error']<1e-5
        mark('features'); gpu_stage.remote('features')
        mark('baselines'); cpu_stage.remote('baseline')
        mark('lora_training'); training=gpu_stage.remote('train')
        mark('model_lock'); cpu_stage.remote('lock')
        mark('test_prediction'); gpu_stage.remote('predict')
        mark('test_evaluation'); metrics=cpu_stage.remote('evaluate')
        mark('complete','completed',train_steps=training['steps'],best_step=training['best_step'],new_generations=0)
        return {'manifest':manifest,'training':{k:v for k,v in training.items() if k!='history'},'metrics':metrics}
    except BaseException as e:
        mark('failed','failed',error=str(e),traceback=traceback.format_exc()); raise

@app.function(image=cpu_image,cpu=1,memory=2048,timeout=120,volumes={'/runs':data})
def inspect_run():
    p=config(); root=root_for(p); data.reload(); result={'cloud_root':str(root)}
    for name in ['status.json','manifest.json','smoke/result.json','features_fit.json','baselines.json','training/progress.json','training/result.json','metrics.json']:
        f=root/name
        if f.exists(): result[name]=json.loads(f.read_text())
    if (root/'REPORT.md').exists(): result['REPORT.md']=(root/'REPORT.md').read_text()
    return result

@app.function(image=cpu_image,cpu=1,memory=2048,timeout=3600,retries=0,volumes=mounts)
def finish_evaluation():
    """Resume selected-model inference/evaluation only; preserve all training artifacts."""
    from scale_core import sha,utc,write_json
    p=config(); root=root_for(p); data.reload()
    training=json.loads((root/'training/result.json').read_text())
    assert training['steps']==1182
    lock=json.loads((root/'MODEL_LOCK.json').read_text())
    for name,expected in lock['sha256'].items(): assert sha(root/name)==expected
    write_json(root/'test_resume.json',{'utc':utc(),'previous_status':json.loads((root/'status.json').read_text()),
        'training_result_sha256':sha(root/'training/result.json'),'model_lock_sha256':sha(root/'MODEL_LOCK.json'),
        'reason':'Finish test prediction and evaluation after cancellation; no retraining or model selection.'})
    def mark(phase,state='running',**kw):
        data.reload();write_json(root/'status.json',{'utc':utc(),'phase':phase,'state':state,**kw});data.commit()
    try:
        mark('test_prediction_resumed');gpu_stage.remote('predict')
        mark('test_evaluation_resumed');result=cpu_stage.remote('evaluate')
        mark('complete','completed',train_steps=training['steps'],best_step=training['best_step'],new_generations=0)
        return result
    except BaseException as e:
        mark('failed','failed',error=str(e));raise

@app.local_entrypoint()
def main(stage:str='status'):
    if stage=='run': result=orchestrate.remote()
    elif stage=='prepare': result=cpu_stage.remote('prepare')
    elif stage=='status': result=inspect_run.remote()
    elif stage=='finish': result=finish_evaluation.remote()
    else: raise ValueError(stage)
    (LOCAL/f'{stage}_metadata.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
