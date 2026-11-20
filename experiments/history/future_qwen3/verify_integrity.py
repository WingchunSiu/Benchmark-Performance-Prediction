"""Verify splits, cached outputs, cross-fitting, and the pre-grading locks."""
import hashlib,json,re
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    p=json.loads((ROOT/'protocol.json').read_text());manifest=json.loads((ROOT/'manifest.json').read_text());records=list(map(json.loads,(ROOT/'records.jsonl').read_text().splitlines()));byid={r['index']:r for r in records}
    prompts={r['index']:r for r in map(json.loads,(ROOT/'prompts.jsonl').read_text().splitlines())}
    tokenizer=AutoTokenizer.from_pretrained(p['model']['id'],revision=p['model']['revision'])
    assert len(byid)==len(records)==sum(s['questions'] for s in p['splits'].values())
    normalize=lambda text:re.sub(r'\s+',' ',text).strip().lower()
    assert len({normalize(r['raw_question']) for r in records})==len(records)
    for name,digest in manifest['sha256'].items():assert sha(ROOT/name)==digest
    teacher_folds=json.loads((ROOT/'fit_results.json').read_text())['question_folds'];seen=[]
    for fold in teacher_folds:
        assert not set(fold['fit_questions'])&set(fold['held_questions']);assert len(fold['fit_questions'])+len(fold['held_questions'])==p['splits']['train']['questions'];seen+=fold['held_questions']
    assert set(seen)=={r['index'] for r in records if r['split']=='train'} and len(seen)==len(set(seen))
    ledger=[];runtimes=[]
    for split in ['train','validation','test']:
        seen=set();labels={r['index']:r for r in json.loads((ROOT/f'labels_{split}.json').read_text())['rows']}
        for path in sorted((ROOT/'rollouts').glob(split+'_*.json')):
            meta=json.loads(path.read_text());data=path.with_suffix('.jsonl');assert sha(data)==meta['sha256'];assert meta['model']==p['model'] and meta['sampling']==p['sampling'];assert meta['reference_answers_received'] is False
            runtimes.append(meta['runtime']);ledger.append({'key':meta['key'],'samples':meta['samples'],'tokens':meta['output_tokens'],'seconds':meta['generation_seconds']})
            rawrows=list(map(json.loads,data.read_text().splitlines()))
            expected=hashlib.sha256(json.dumps({'rows':[prompts[r['index']] for r in rawrows],'sampling':p['sampling'],'seed':p['seed']},sort_keys=True).encode()).hexdigest()
            assert meta['fingerprint']==expected
            for row in rawrows:
                i=row['index'];assert i not in seen and byid[i]['split']==split;seen.add(i)
                assert len(row['samples'])==p['splits'][split]['samples']
                assert len(row['prompt_token_ids'])==byid[i]['input_tokens']
                assert row['prompt_token_ids']==tokenizer.encode(byid[i]['prompt'],add_special_tokens=False)
                for sample,graded in zip(row['samples'],labels[i]['samples']):
                    assert len(sample['token_ids'])==sample['output_tokens']==graded['output_tokens']
                    if sample['finish_reason']=='length':assert graded['label']==0
        assert seen=={r['index'] for r in records if r['split']==split}
    assert all(runtime==runtimes[0] for runtime in runtimes)
    lock=json.loads((ROOT/'LOCK.json').read_text())
    for name,digest in lock['sha256'].items():assert sha(ROOT/name)==digest
    test_lock=json.loads((ROOT/'TEST_PREDICTIONS_LOCK.json').read_text());assert test_lock['test_labels_exist'] is False;assert sha(ROOT/'test_predictions.npz')==test_lock['prediction_sha256']
    assert (ROOT/'LOCK.json').stat().st_mtime<min(f.stat().st_mtime for f in (ROOT/'rollouts').glob('test_*.json'))
    assert (ROOT/'TEST_PREDICTIONS_LOCK.json').stat().st_mtime<(ROOT/'labels_test.json').stat().st_mtime
    predictions=np.load(ROOT/'test_predictions.npz')
    for name in predictions.files:
        if name not in ['ids','post_ids']:assert np.isfinite(predictions[name]).all() and np.all((predictions[name]>=0)&(predictions[name]<=1))
    for path in sorted((ROOT/'rollouts').glob('scout_*.json')):
        m=json.loads(path.read_text());ledger.append({'key':m['key'],'samples':m['samples'],'tokens':m['output_tokens'],'seconds':m['generation_seconds']})
    feature_work=[json.loads((ROOT/f'features_{stage}.json').read_text()) for stage in ['fit','test']]
    for stage,meta in zip(['fit','test'],feature_work):
        splits=['train','validation'] if stage=='fit' else ['test']
        expected_hashes={path.stem:sha(path.with_suffix('.jsonl')) for split in splits for path in (ROOT/'rollouts').glob(split+'_*.json')}
        assert meta['source_hashes']==expected_hashes
        cached=np.load(ROOT/f'features_{stage}.npz')
        assert set(cached['pre_ids'].tolist())=={r['index'] for r in records if r['split'] in splits}
        assert len(set(cached['pre_ids'].tolist()))==len(cached['pre_ids'])
        expected_posts={(r['index'],j) for r in records if r['split'] in splits for j in range(r['samples'])}
        assert set(map(tuple,cached['post_ids']))==expected_posts and len(cached['post_ids'])==len(expected_posts)
        for layer in p['feature_layers']:
            assert cached[f'pre_{layer}'].shape==(len(cached['pre_ids']),4096)
            assert cached[f'post_{layer}'].shape==(len(cached['post_ids']),4096)
            assert np.isfinite(cached[f'pre_{layer}']).all() and np.isfinite(cached[f'post_{layer}']).all()
    out={'passed':True,'unique_questions':len(records),'cross_fit_question_overlap':0,'formal_runtime_identical':True,'test_predictions_before_grading':True,'prediction_lock_before_test_generation':True,'generation_attempts_including_scout':sum(r['samples'] for r in ledger),'output_tokens_including_scout':sum(r['tokens'] for r in ledger),'recorded_generation_seconds':sum(r['seconds'] for r in ledger),'recorded_feature_job_seconds':sum(r['seconds'] for r in feature_work),'ledger':ledger,'code_sha256':{path.name:sha(path) for path in ROOT.glob('*.py')}}
    out.update({'generation_input_fingerprints_verified':True,'prompt_token_ids_verified':True,'feature_alignment_verified':True})
    (ROOT/'integrity_checks.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k not in ['ledger','code_sha256']},indent=2))

if __name__=='__main__':main()
