"""Question-group cross-fitting and controlled, actual neural-head training."""
import argparse,copy,hashlib,json,os,time
from pathlib import Path

for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ.setdefault(name,'4')
import joblib
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit,logit
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from torch import nn
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
threadpool_limits(4);torch.set_num_threads(4)

def score(p,q):
    p=np.clip(np.asarray(p),1e-6,1-1e-6);q=np.asarray(q)
    return {'brier':float(np.mean(q*(1-p)**2+(1-q)*p**2)),'rate_mse':float(np.mean((p-q)**2)),'nll':float(np.mean(-q*np.log(p)-(1-q)*np.log1p(-p))),'auroc':float(roc_auc_score(np.r_[np.ones(len(q)),np.zeros(len(q))],np.r_[p,p],sample_weight=np.r_[q,1-q])) if 0<q.mean()<1 else None,'mean_prediction':float(p.mean()),'actual_success_rate':float(q.mean())}

def softlogistic(X,q,C=.1):
    from scipy import sparse
    doubled=sparse.vstack([X,X]) if sparse.issparse(X) else np.concatenate([X,X])
    model=LogisticRegression(C=C,solver='lbfgs',max_iter=1000)
    model.fit(doubled,np.r_[np.ones(len(q)),np.zeros(len(q))],sample_weight=np.r_[q,1-q]);return model

def projection(X,width):
    scaler=StandardScaler().fit(X);pca=PCA(n_components=min(width,len(X)-1),whiten=True,svd_solver='randomized',random_state=4673021).fit(scaler.transform(X))
    return scaler,pca

def project(bundle,X):return bundle[1].transform(bundle[0].transform(X)).astype(np.float32)

class Head(nn.Module):
    def __init__(self,width):
        super().__init__();self.net=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,1))
    def forward(self,x):return self.net(x).squeeze(-1)

def fit_head(X,q,V,vq,target,kind,strength,seed,lr):
    torch.manual_seed(seed);head=Head(X.shape[1]);optimizer=torch.optim.AdamW(head.parameters(),lr=lr,weight_decay=.01)
    X=torch.tensor(X);q=torch.tensor(q,dtype=torch.float32);target=torch.tensor(target,dtype=torch.float32);V=torch.tensor(V)
    best=float('inf');state=None;patience=0;history=[]
    for epoch in range(200):
        head.train();order=torch.randperm(len(X));losses=[]
        for ids in order.split(64):
            logits=head(X[ids]);loss=nn.functional.binary_cross_entropy_with_logits(logits,target[ids] if kind=='smoothing' else q[ids])
            if kind=='future':loss=loss+strength*nn.functional.mse_loss(logits.sigmoid(),target[ids])
            if kind=='teacher_only':loss=nn.functional.binary_cross_entropy_with_logits(logits,target[ids])
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();losses.append(float(loss.detach()))
        head.eval()
        with torch.inference_mode():pred=head(V).sigmoid().numpy()
        value=float(np.mean((pred-vq)**2));history.append({'epoch':epoch+1,'train_loss':float(np.mean(losses)),'validation_rate_mse':value})
        if value<best-1e-6:best=value;state=copy.deepcopy(head.state_dict());patience=0
        else:patience+=1
        if patience>=20:break
    head.load_state_dict(state);head.eval()
    with torch.inference_mode():pred=head(V).sigmoid().numpy()
    return {'state':state,'width':X.shape[1],'seed':seed,'lr':lr,'best_epoch':int(np.argmin([r['validation_rate_mse'] for r in history]))+1,'history':history},pred

def head_predict(bundle,X):
    model=Head(bundle['width']);model.load_state_dict(bundle['state']);model.eval()
    with torch.inference_mode():return model(torch.tensor(X)).sigmoid().numpy()

def calibrate(p,q):
    z=logit(np.clip(p,1e-5,1-1e-5))
    def objective(v):
        out=expit(v[0]*z+v[1]);return -np.mean(q*np.log(out+1e-12)+(1-q)*np.log(1-out+1e-12))
    fit=minimize(objective,[1.,0.],bounds=[(.1,5.),(-5.,5.)],method='L-BFGS-B')
    return fit.x.tolist()

def apply_calibration(p,params):return expit(params[0]*logit(np.clip(p,1e-5,1-1e-5))+params[1])

def load_labels(split):return json.loads((ROOT/f'labels_{split}.json').read_text())['rows']

def fit():
    start=time.monotonic();p=json.loads((ROOT/'protocol.json').read_text());records=list(map(json.loads,(ROOT/'records.jsonl').read_text().splitlines()))
    features=np.load(ROOT/'features_fit.npz');pre_ids=features['pre_ids'];post_ids=features['post_ids'];layer=p['primary_layer']
    labels={r['index']:r for split in ['train','validation'] for r in load_labels(split)}
    assert all(records[int(i)]['split']!='test' for i in pre_ids)
    train=np.array([records[int(i)]['split']=='train' for i in pre_ids]);dev=~train
    q=np.array([labels[int(i)]['rate'] for i in pre_ids]);Qtrain=q[train];Qdev=q[dev]
    post_y=np.array([labels[int(i)]['samples'][int(j)]['label'] for i,j in post_ids]);post_train=np.array([records[int(i)]['split']=='train' for i,j in post_ids]);post_dev=~post_train
    rawpre=features[f'pre_{layer}'].astype(np.float32);rawpost=features[f'post_{layer}'].astype(np.float32)
    pre_project=projection(rawpre[train],128);X=project(pre_project,rawpre[train]);V=project(pre_project,rawpre[dev])
    post_project=projection(rawpost[post_train],128);PX=project(post_project,rawpost[post_train]);PV=project(post_project,rawpost[post_dev])
    teacher_trials=[];teacher_best=None
    for C in [.001,.01,.1,1.]:
        model=softlogistic(PX,post_y[post_train],C);pred=model.predict_proba(PV)[:,1];value=score(pred,post_y[post_dev])
        teacher_trials.append({'C':C,'metrics':value})
        if teacher_best is None or value['brier']<teacher_best[0]:teacher_best=(value['brier'],C,model,pred)
    teacher_C=teacher_best[1];teacher_oof=np.full(post_train.sum(),np.nan);train_post_ids=post_ids[post_train]
    question_ids=pre_ids[train];fold_metadata=[]
    for fold,(fit_indices,held_indices) in enumerate(KFold(n_splits=5,shuffle=True,random_state=p['seed']).split(question_ids)):
        fit_questions=set(question_ids[fit_indices].tolist());held_questions=set(question_ids[held_indices].tolist());assert not fit_questions&held_questions
        fit_rows=np.array([int(i) in fit_questions for i,j in train_post_ids]);held_rows=~fit_rows
        transform=projection(rawpost[post_train][fit_rows],128)
        model=softlogistic(project(transform,rawpost[post_train][fit_rows]),post_y[post_train][fit_rows],teacher_C)
        teacher_oof[held_rows]=model.predict_proba(project(transform,rawpost[post_train][held_rows]))[:,1]
        fold_metadata.append({'fold':fold,'fit_questions':sorted(map(int,fit_questions)),'held_questions':sorted(map(int,held_questions)),'zero_question_overlap':True})
    assert np.isfinite(teacher_oof).all()
    target=np.array([teacher_oof[train_post_ids[:,0]==i].mean() for i in question_ids])
    validation_teacher=np.array([teacher_best[3][post_ids[post_dev][:,0]==i].mean() for i in pre_ids[dev]])
    candidate_specs=[('outcome','outcome',0.),('smooth_0.1','smoothing',.1),('smooth_0.3','smoothing',.3),('smooth_0.5','smoothing',.5),('future_0.25','future',.25),('future_1.0','future',1.),('future_4.0','future',4.),('teacher_only','teacher_only',1.)]
    candidates={};bundles={};predictions={};head_log=[]
    for name,kind,strength in candidate_specs:
        targets=(1-strength)*Qtrain+strength*Qtrain.mean() if kind=='smoothing' else target
        best=None
        for lr in [.001,.0003]:
            models=[];dev_predictions=[]
            for seed in p['training_seeds']:
                state,pred=fit_head(X,Qtrain,V,Qdev,targets,kind,strength,seed,lr);models.append(state);dev_predictions.append(pred)
            pred=np.mean(dev_predictions,axis=0);metrics=score(pred,Qdev)
            if best is None or metrics['brier']<best[0]:best=(metrics['brier'],models,pred,lr)
            head_log.append({'name':name,'lr':lr,'metrics':metrics,'best_epochs':[m['best_epoch'] for m in models]})
        bundles[name]=best[1];predictions[name]=best[2];candidates[name]={'kind':kind,'strength':strength,'selected_lr':best[3],'validation':score(best[2],Qdev)}
        print(json.dumps({'head':name,'validation':candidates[name]['validation'],'lr':best[3]}),flush=True)
    chosen={'outcome':'outcome','smoothing':min([n for n in candidates if n.startswith('smooth')],key=lambda n:candidates[n]['validation']['brier']),'future':min([n for n in candidates if n.startswith('future')],key=lambda n:candidates[n]['validation']['brier']),'teacher_only':'teacher_only'}
    baselines={};baseline_predictions={'constant':np.full(len(Qdev),Qtrain.mean())}
    for name,xx,vv in [('linear',X,V)]:
        best=None
        for C in [.001,.01,.1,1.]:
            model=softlogistic(xx,Qtrain,C);pred=model.predict_proba(vv)[:,1];value=score(pred,Qdev)['brier']
            if best is None or value<best[0]:best=(value,model,pred,C)
        baselines[name]=best[1];baseline_predictions[name]=best[2]
    texts=[records[int(i)]['problem'] for i in pre_ids]
    vector=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=12000,sublinear_tf=True).fit(np.array(texts)[train])
    TX=vector.transform(np.array(texts)[train]);TV=vector.transform(np.array(texts)[dev]);best=None
    for C in [.01,.1,1.,10.]:
        model=softlogistic(TX,Qtrain,C);pred=model.predict_proba(TV)[:,1];value=score(pred,Qdev)['brier']
        if best is None or value<best[0]:best=(value,model,pred)
    baselines['tfidf']=best[1];baseline_predictions['tfidf']=best[2]
    chosen_predictions={group:predictions[name] for group,name in chosen.items()};chosen_predictions.update(baseline_predictions)
    calibrations={name:calibrate(pred,Qdev) for name,pred in chosen_predictions.items()}
    validation={name:{'raw':score(pred,Qdev),'calibrated':score(apply_calibration(pred,calibrations[name]),Qdev)} for name,pred in chosen_predictions.items()}
    artifact={'pre_project':pre_project,'post_project':post_project,'teacher':teacher_best[2],'head_bundles':{group:bundles[name] for group,name in chosen.items()},'baselines':baselines,'tfidf_vectorizer':vector,'prior':float(Qtrain.mean()),'calibrations':calibrations,'primary_layer':layer}
    joblib.dump(artifact,ROOT/'predictors.joblib')
    result={'teacher_trials':teacher_trials,'selected_teacher_C':teacher_C,'teacher_oof_metrics':score(teacher_oof,post_y[post_train]),'teacher_validation_rate_metrics':score(validation_teacher,Qdev),'question_folds':fold_metadata,'candidates':candidates,'head_trials':head_log,'selected':chosen,'validation':validation,'train_success':float(Qtrain.mean()),'validation_success':float(Qdev.mean()),'train_questions':int(train.sum()),'validation_questions':int(dev.sum()),'training_seconds':time.monotonic()-start,'head_parameters_per_seed':sum(v.numel() for v in Head(X.shape[1]).parameters()),'training_seeds':p['training_seeds'],'future_targets_mean':float(target.mean()),'future_target_vs_empirical_rate_mse':float(np.mean((target-Qtrain)**2))}
    (ROOT/'fit_results.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(ROOT/'teacher_training_targets.npz',question_ids=question_ids,empirical_rate=Qtrain,teacher_rate=target,post_ids=train_post_ids,teacher_oof=teacher_oof)
    lock={'timing':'Saved after fitting and validation, before any formal test rollout generation or grading.','selected':chosen,'primary_layer':layer,'sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['protocol.json','predictors.joblib','fit_results.json']}}
    (ROOT/'LOCK.json').write_text(json.dumps(lock,indent=2));print(json.dumps({'locked':True,'validation':validation,'seconds':result['training_seconds']},indent=2))

def predict_test():
    lock=json.loads((ROOT/'LOCK.json').read_text())
    for name,digest in lock['sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    artifact=joblib.load(ROOT/'predictors.joblib');features=np.load(ROOT/'features_test.npz');ids=features['pre_ids'];layer=artifact['primary_layer']
    records={r['index']:r for r in map(json.loads,(ROOT/'records.jsonl').read_text().splitlines())};X=project(artifact['pre_project'],features[f'pre_{layer}'].astype(np.float32));probs={}
    for group,models in artifact['head_bundles'].items():probs[group]=np.mean([head_predict(m,X) for m in models],axis=0)
    probs['constant']=np.full(len(ids),artifact['prior']);probs['linear']=artifact['baselines']['linear'].predict_proba(X)[:,1]
    probs['tfidf']=artifact['baselines']['tfidf'].predict_proba(artifact['tfidf_vectorizer'].transform([records[int(i)]['problem'] for i in ids]))[:,1]
    for name in list(probs):probs[name+'_calibrated']=apply_calibration(probs[name],artifact['calibrations'][name])
    post=artifact['teacher'].predict_proba(project(artifact['post_project'],features[f'post_{layer}'].astype(np.float32)))[:,1]
    np.savez_compressed(ROOT/'test_predictions.npz',ids=ids,**probs,post_ids=features['post_ids'],post_teacher=post)
    (ROOT/'TEST_PREDICTIONS_LOCK.json').write_text(json.dumps({'prediction_sha256':hashlib.sha256((ROOT/'test_predictions.npz').read_bytes()).hexdigest(),'test_labels_exist':(ROOT/'labels_test.json').exists()},indent=2))
    print(json.dumps({'predictions_saved':len(ids),'test_labels_read':False}))

def evaluate():
    saved=np.load(ROOT/'test_predictions.npz');lock=json.loads((ROOT/'TEST_PREDICTIONS_LOCK.json').read_text());assert hashlib.sha256((ROOT/'test_predictions.npz').read_bytes()).hexdigest()==lock['prediction_sha256']
    labels={r['index']:r for r in load_labels('test')};q=np.array([labels[int(i)]['rate'] for i in saved['ids']]);post_y=np.array([labels[int(i)]['samples'][int(j)]['label'] for i,j in saved['post_ids']])
    methods={name:score(saved[name],q) for name in saved.files if name not in ['ids','post_ids','post_teacher']}
    rng=np.random.default_rng(4673021);comparisons={}
    def brier_items(pred):return q*(1-pred)**2+(1-q)*pred**2
    pairs=[('future','outcome'),('smoothing','outcome'),('teacher_only','outcome'),
           ('future_calibrated','outcome_calibrated'),('smoothing_calibrated','outcome_calibrated'),
           ('future','smoothing'),('future_calibrated','smoothing_calibrated'),
           ('outcome','constant'),('outcome','tfidf'),('future','tfidf')]
    for candidate,baseline in pairs:
        delta=brier_items(saved[candidate])-brier_items(saved[baseline]);boots=[np.mean(delta[rng.integers(0,len(q),len(q))]) for _ in range(2000)]
        comparisons[candidate+'_minus_'+baseline]={'difference':float(delta.mean()),'question_bootstrap_ci95':np.percentile(boots,[2.5,97.5]).tolist()}
    categories={}
    for category in sorted({r['subject'] for r in labels.values()}):
        mask=np.array([labels[int(i)]['subject']==category for i in saved['ids']])
        categories[category]={'questions':int(mask.sum()),'success_rate':float(q[mask].mean()),'methods':{name:score(saved[name][mask],q[mask]) for name in ['constant','tfidf','outcome','smoothing','future']}}
    complete=np.array([all(s['finish_reason']!='length' for s in labels[int(i)]['samples']) for i in saved['ids']])
    completion={'all_four_completed_questions':int(complete.sum()),'methods':{name:score(saved[name][complete],q[complete]) for name in ['constant','tfidf','outcome','smoothing','future']} if complete.any() else {}}
    post_completed=np.array([labels[int(i)]['samples'][int(j)]['finish_reason']!='length' for i,j in saved['post_ids']])
    completion['post_teacher_on_completed_answers']=score(saved['post_teacher'][post_completed],post_y[post_completed]) if post_completed.any() else None
    counts=np.array([len(labels[int(i)]['samples']) for i in saved['ids']]);successes=q*counts
    # E[S(K-S)/(K(K-1)) | x] = p(x)(1-p(x)). This is a population
    # noise-floor estimate, not an oracle per-question probability label.
    floor_items=successes*(counts-successes)/(counts*(counts-1))
    floor=float(floor_items.mean());floor_rng=np.random.default_rng(4673029)
    floor_boot=[floor_items[floor_rng.integers(0,len(q),len(q))].mean() for _ in range(2000)]
    noise={'estimated_irreducible_rollout_brier':floor,'question_bootstrap_ci95':np.percentile(floor_boot,[2.5,97.5]).tolist(),'estimated_success_rate_mse_by_method':{name:value['brier']-floor for name,value in methods.items()},'assumption':'Independent samples from the same fixed solver policy. An unbiased aggregate diagnostic; not a demonstrated cheaply attainable floor. Finite-sample excess-MSE estimates can be negative.'}
    result={'questions':len(q),'attempts':len(post_y),'success_rate':float(post_y.mean()),'methods':methods,'comparisons':comparisons,'post_teacher_after_generation':score(saved['post_teacher'],post_y),'categories':categories,'completed_only_diagnostic':completion,'noise_floor_diagnostic':noise,'scope':'Exploratory held-out fixed-policy probability forecast; no claim of self-knowledge, algorithmic novelty, or RL improvement.'}
    (ROOT/'test_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['fit','predict','evaluate'],default='fit');args=ap.parse_args()
    {'fit':fit,'predict':predict_test,'evaluate':evaluate}[args.stage]()
