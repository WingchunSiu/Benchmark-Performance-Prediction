"""Train-only baseline fits, validation-only locks, then final prediction/utility tests."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for name in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"]:os.environ.setdefault(name,"2")
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"self_success_20261020"))
from analyze import bootstrap_difference,fit_soft,metrics,surface


def mixed_probability(p,group_size=4):return 1-np.power(p,group_size)-np.power(1-p,group_size)


def ordered_indices(score,seed,exploration=.1):
    rng=np.random.default_rng(seed);tie=rng.random(len(score));rank=np.lexsort((tie,-np.asarray(score)))
    random_order=rng.permutation(len(score));used=set();result=[];a=b=0
    for j in range(len(score)):
        if (j+1)%round(1/exploration)==0:
            while random_order[b] in used:b+=1
            idx=int(random_order[b]);b+=1
        else:
            while rank[a] in used:a+=1
            idx=int(rank[a]);a+=1
        used.add(idx);result.append(idx)
    return np.array(result)


def utility(p,cost_est,labels,mode,overhead_seconds,tokens_per_second,seed=4672020,group_size=4):
    n=len(labels);sizes=len(labels[0]["mixed_groups"])
    score=np.ones(n) if mode=="uniform" else (1/cost_est if mode=="cost_only" else (p if mode.startswith("direct") else mixed_probability(p,group_size))/(cost_est if mode in ["cost_aware","direct_cost"] else 1))
    rows=[]
    for rep in range(sizes):
        order=np.random.default_rng(seed+rep).permutation(n) if mode=="uniform" else ordered_indices(score,seed+rep)
        costs=np.array([sum(s["output_tokens"] for s in r["samples"][group_size*rep:group_size*rep+group_size]) for r in labels],dtype=float)
        useful=np.array([r["mixed_groups"][rep] for r in labels],dtype=float)
        costs=np.maximum(costs,1)
        cumulative_cost=overhead_seconds*tokens_per_second+np.cumsum(costs[order]);cumulative_useful=np.cumsum(useful[order])
        entry={"group_replica":rep,"all_groups":n,"all_mixed_groups":int(useful.sum()),"all_output_tokens":float(costs.sum()),"prediction_seconds":overhead_seconds}
        for fraction in [.25,.5,.75]:
            budget=costs.sum()*fraction
            # Linear interpolation of the one boundary group, for replay curves only.
            value=float(np.interp(budget,np.r_[overhead_seconds*tokens_per_second,cumulative_cost],np.r_[0,cumulative_useful],left=0))
            entry[f"useful_at_{fraction}"]=value
            completed=order[cumulative_cost<=budget]
            entry[f"completed_questions_at_{fraction}"]=[int(labels[i]["index"]) for i in completed]
        rows.append(entry)
    return {"useful_at_half_budget":float(np.mean([r["useful_at_0.5"] for r in rows])),"useful_at_quarter_budget":float(np.mean([r["useful_at_0.25"] for r in rows])),"useful_at_threequarter_budget":float(np.mean([r["useful_at_0.75"] for r in rows])),"replicas":rows}


def load_rows(split):return json.loads((ROOT/f"labels_{split}.json").read_text())["rows"]


def fit():
    p=json.loads((ROOT/"protocol.json").read_text());rows=[json.loads(l) for l in (ROOT/"records.jsonl").read_text().splitlines()]
    labels={r["index"]:r for split in ["train","validation"] for r in load_rows(split)}
    tr=np.array([r["split"]=="train" for r in rows]);dv=np.array([r["split"]=="validation" for r in rows]);te=np.array([r["split"]=="test" for r in rows]);q=np.array([labels[r["index"]]["rate"] if r["index"] in labels else np.nan for r in rows])
    texts=[r["problem"] for r in rows];counts=np.array([surface(t) for t in texts]);scaler=StandardScaler().fit(counts[tr]);counts=scaler.transform(counts)
    enc=OneHotEncoder(handle_unknown="ignore").fit(np.array([[r["level"],r["type"]] for r in rows])[tr]);meta=enc.transform(np.array([[r["level"],r["type"]] for r in rows]))
    vectors=[];parts=[]
    for kwargs in [dict(analyzer="word",ngram_range=(1,2),min_df=2,max_features=12000),dict(analyzer="char",ngram_range=(3,5),min_df=3,max_features=12000)]:
        v=TfidfVectorizer(sublinear_tf=True,**kwargs).fit([t for t,keep in zip(texts,tr) if keep]);vectors.append(v);parts.append(v.transform(texts))
    tfidf=sparse.hstack(parts).tocsr();matrices={"surface":counts,"tfidf":tfidf,"tfidf_human":sparse.hstack([tfidf,meta]).tocsr()}
    features=np.load(ROOT/"student/features.npz");assert np.array_equal(features["indices"],np.arange(len(rows)))
    projections={}
    for key in ["math","generic"]:
        raw=features[key].astype(np.float32);pca=PCA(128,whiten=True,svd_solver="randomized",random_state=p["seed"]).fit(raw[tr]);matrices[f"{key}_linear"]=pca.transform(raw).astype(np.float64);projections[key]=pca
    probabilities={"constant":np.full(len(rows),q[tr].mean())};tuning={};fitted={}
    for name,X in matrices.items():
        best=None;trials=[]
        for C in [.001,.01,.1,1.,10.]:
            clf=fit_soft(X[tr],q[tr],C);pred=clf.predict_proba(X[dv])[:,1];score=float(np.mean((pred-q[dv])**2));trials.append({"C":C,"validation_rate_mse":score})
            if best is None or score<best[0]:best=(score,clf,C)
        probabilities[name]=best[1].predict_proba(X)[:,1];tuning[name]={"trials":trials,"selected_C":best[2]};fitted[name]=best[1]
    mixed_target=np.array([np.mean(labels[r["index"]]["mixed_groups"]) if r["index"] in labels else np.nan for r in rows])
    for source_name in ["math_linear","tfidf","tfidf_human"]:
        X=matrices[source_name];best=None;trials=[];name=f"direct_mixed_{source_name}"
        for C in [.001,.01,.1,1.,10.]:
            clf=fit_soft(X[tr],mixed_target[tr],C);pred=clf.predict_proba(X[dv])[:,1];score=float(np.mean((pred-mixed_target[dv])**2));trials.append({"C":C,"validation_mixed_rate_mse":score})
            if best is None or score<best[0]:best=(score,clf,C)
        probabilities[name]=best[1].predict_proba(X)[:,1];tuning[name]={"trials":trials,"selected_C":best[2]};fitted[name]=best[1]
    neural=np.load(ROOT/"student/neural_predictions.npz");assert np.array_equal(neural["indices"],np.arange(len(rows)))
    for name in ["frozen_mlp","lora_selected"]:probabilities[name]=neural[name]
    # A negative control for label/feature alignment; never selected for deployment.
    shuffled=np.random.default_rng(p["seed"]+55).permutation(q[tr]);clf=fit_soft(matrices["math_linear"][tr],shuffled,tuning["math_linear"]["selected_C"]);probabilities["shuffle_math"]=clf.predict_proba(matrices["math_linear"])[:,1]
    ycost=np.array([np.log(labels[r["index"]]["mean_output_tokens"]) if r["index"] in labels else np.nan for r in rows]);cost_X=sparse.hstack([tfidf,sparse.csr_matrix(counts)]).tocsr();best=None;cost_trials=[]
    for alpha in [1.,10.,100.]:
        reg=Ridge(alpha=alpha).fit(cost_X[tr],ycost[tr]);score=float(np.mean((reg.predict(cost_X[dv])-ycost[dv])**2));cost_trials.append({"alpha":alpha,"validation_log_length_mse":score})
        if best is None or score<best[0]:best=(score,reg,alpha)
    cost_est=np.exp(best[1].predict(cost_X)).clip(32,3000)*4
    training_meta=json.loads((ROOT/"student/training_metadata.json").read_text());bench=training_meta["benchmarks"]
    # Measure CPU text-feature work on the final-pool prompts without reading labels.
    times=[]
    for _ in range(5):
        t=time.perf_counter();sparse.hstack([v.transform([rows[i]["problem"] for i in np.where(te)[0]]) for v in vectors]).tocsr();times.append(time.perf_counter()-t)
    cpu_text_seconds=float(np.median(times));overheads={name:0. for name in probabilities}
    for name in ["tfidf","tfidf_human"]:overheads[name]=cpu_text_seconds
    for name in ["math_linear","frozen_mlp"]:overheads[name]=bench["math_frozen_prefill"]["median_seconds"]
    overheads["generic_linear"]=bench["generic_frozen_prefill"]["median_seconds"]
    overheads["lora_selected"]=bench[training_meta["lora_selected"]]["median_seconds"]
    overheads["direct_mixed_math_linear"]=overheads["math_linear"]
    for name in ["direct_mixed_tfidf","direct_mixed_tfidf_human"]:overheads[name]=cpu_text_seconds
    generation_meta=[json.loads(f.read_text()) for f in (ROOT/"rollouts").glob("*.json") if f.name.startswith(("train_","validation_"))]
    tps=sum(m["output_tokens"] for m in generation_meta)/sum(m["generation_seconds"] for m in generation_meta)
    validation=load_rows("validation");out={"validation_metrics":{},"validation_mixed_metrics":{},"validation_utility":{},"tuning":tuning,"cost_trials":cost_trials,"selected_cost_alpha":best[2],"overhead_seconds_400_questions":overheads,"cpu_text_seconds_400_questions":cpu_text_seconds,"replay_tokens_per_second":tps,"overhead_scope":"Neural GPU warm runtime measured on H100; CPU text transforms measured locally. No loading/network time. Token replay is an additive proxy; confirm with fresh live-generation timing."}
    for name,probs in probabilities.items():
        if name.startswith("direct_"):out["validation_mixed_metrics"][name]=metrics(probs[dv],mixed_target[dv])
        else:out["validation_metrics"][name]=metrics(probs[dv],q[dv])
        if name.startswith("shuffle"):continue
        for mode in (["uniform"] if name=="constant" else ["direct","direct_cost"] if name.startswith("direct_") else ["rate","cost_aware"]):
            overhead=overheads[name]*(dv.sum()/te.sum())+(cpu_text_seconds*dv.sum()/te.sum() if mode in ["cost_aware","direct_cost"] and "tfidf" not in name else 0)
            key=f"{name}/{mode}";out["validation_utility"][key]=utility(probs[dv],cost_est[dv],validation,mode,overhead,tps)
    out["validation_utility"]["cost_only/cost_only"]=utility(probabilities["constant"][dv],cost_est[dv],validation,"cost_only",cpu_text_seconds*dv.sum()/te.sum(),tps)
    cheap=[k for k in out["validation_utility"] if k.split('/')[0] in ["constant","surface","tfidf","tfidf_human","cost_only","direct_mixed_tfidf","direct_mixed_tfidf_human"]]
    neural_names=["math_linear","generic_linear","frozen_mlp","lora_selected","direct_mixed_math_linear"]
    neural_keys=[k for k in out["validation_utility"] if k.split('/')[0] in neural_names]
    pick=lambda keys:max(keys,key=lambda k:out["validation_utility"][k]["useful_at_half_budget"])
    lock={"timing":"All methods, checkpoints, ranking rules and benchmark policies locked before new test generation or grading.","chosen_cheap":pick(cheap),"chosen_neural":pick(neural_keys),"lora_checkpoint":training_meta["lora_selected"],"protocol_sha256":hashlib.sha256((ROOT/"protocol.json").read_bytes()).hexdigest(),"prediction_sha256":None,"predictor_overheads_seconds":overheads,"cpu_text_seconds":cpu_text_seconds,"replay_tps":tps}
    frame=[]
    for name,probs in probabilities.items():
        for r,prob,cost in zip(rows,probs,cost_est):frame.append({"index":r["index"],"split":r["split"],"method":name,"prediction_target":"mixed_group" if name.startswith("direct_") else "success","probability":float(prob),"predicted_group_output_tokens":float(cost)})
    pd.DataFrame(frame).to_parquet(ROOT/"predictions_all.parquet",index=False)
    lock["prediction_sha256"]=hashlib.sha256((ROOT/"predictions_all.parquet").read_bytes()).hexdigest()
    (ROOT/"fit_results.json").write_text(json.dumps(out,indent=2));(ROOT/"LOCK.json").write_text(json.dumps(lock,indent=2))
    joblib.dump({"classifiers":fitted,"vectors":vectors,"metadata_encoder":enc,"surface_scaler":scaler,"pca":projections,"cost_regressor":best[1]},ROOT/"baseline_models.joblib")
    print(json.dumps({"validation_metrics":out["validation_metrics"],"lock":lock},indent=2))


def test():
    lock=json.loads((ROOT/"LOCK.json").read_text());assert hashlib.sha256((ROOT/"predictions_all.parquet").read_bytes()).hexdigest()==lock["prediction_sha256"]
    labels=load_rows("test");df=pd.read_parquet(ROOT/"predictions_all.parquet");df=df[df.split=="test"]
    ids=[r["index"] for r in labels];q=np.array([r["rate"] for r in labels]);mixed_q=np.array([np.mean(r["mixed_groups"]) for r in labels]);methods={};mixed_methods={};probabilities={};utilities={};costs=None
    for name,part in df.groupby("method"):
        part=part.set_index("index").loc[ids];probs=part.probability.to_numpy();probabilities[name]=probs;costs=part.predicted_group_output_tokens.to_numpy()
        if name.startswith("direct_"):mixed_methods[name]=metrics(probs,mixed_q)
        else:methods[name]=metrics(probs,q)
        if name.startswith("shuffle"):continue
        for mode in (["uniform"] if name=="constant" else ["direct","direct_cost"] if name.startswith("direct_") else ["rate","cost_aware"]):
            overhead=lock["predictor_overheads_seconds"][name]+(lock["cpu_text_seconds"] if mode in ["cost_aware","direct_cost"] and "tfidf" not in name else 0)
            utilities[f"{name}/{mode}"]=utility(probs,costs,labels,mode,overhead,lock["replay_tps"])
    utilities["cost_only/cost_only"]=utility(probabilities["constant"],costs,labels,"cost_only",lock["cpu_text_seconds"],lock["replay_tps"])
    comparisons={}
    for a,b in [("lora_selected","frozen_mlp"),("lora_selected","math_linear"),("lora_selected","generic_linear"),("lora_selected","tfidf_human")]:comparisons[f"{a}_minus_{b}"]=bootstrap_difference(probabilities[a],probabilities[b],q)
    output={"questions":len(labels),"success_rate":float(q.mean()),"mixed_group_rate":float(np.mean([g for r in labels for g in r["mixed_groups"]])),"methods":methods,"direct_mixed_metrics":mixed_methods,"paired_brier":comparisons,"replay":utilities,"locked_policies":{k:lock[k] for k in ["chosen_cheap","chosen_neural"]}}
    selected=["constant/uniform",lock["chosen_cheap"],lock["chosen_neural"]];boot={k:[] for k in selected};rng=np.random.default_rng(4672027)
    for rep in range(500):
        take=rng.integers(len(labels),size=len(labels));ls=[labels[i] for i in take]
        for key in selected:
            name,mode=key.split('/');probs=probabilities.get(name,probabilities["constant"])[take]
            overhead=lock["predictor_overheads_seconds"].get(name,0)+(lock["cpu_text_seconds"] if (mode in ["cost_aware","direct_cost"] and "tfidf" not in name) or mode=="cost_only" else 0)
            boot[key].append(utility(probs,costs[take],ls,mode,overhead,lock["replay_tps"],seed=4672020+rep)["useful_at_half_budget"])
    output["replay_bootstrap"]={"replicates":500,"scope":"Paired resampling of questions, holding trained predictions fixed; one-group boundary interpolation; includes sampled ordering/exploration variability."}
    for key in selected[1:]:
        delta=np.array(boot[key])-np.array(boot[selected[0]])
        output["replay_bootstrap"][f"{key}_minus_uniform"]={"delta":utilities[key]["useful_at_half_budget"]-utilities[selected[0]]["useful_at_half_budget"],"ci95":np.quantile(delta,[.025,.975]).tolist()}
    labels8=[{**r,"mixed_groups":[int(0<sum(s["label"] for s in r["samples"])<8)]} for r in labels]
    output["group8_sensitivity"]={"mixed_group_rate":float(np.mean([r["mixed_groups"][0] for r in labels8])),"policies":{},"scope":"Pre-grading secondary diagnostic; no policy reselection. Direct G4 predictors keep their ranking score, not probability interpretation."}
    for key in selected:
        name,mode=key.split('/');overhead=lock["predictor_overheads_seconds"].get(name,0)+(lock["cpu_text_seconds"] if (mode in ["cost_aware","direct_cost"] and "tfidf" not in name) or mode=="cost_only" else 0)
        output["group8_sensitivity"]["policies"][key]=utility(probabilities.get(name,probabilities["constant"]),costs*2,labels8,mode,overhead,lock["replay_tps"],group_size=8)
    (ROOT/"test_results.json").write_text(json.dumps(output,indent=2))
    print(json.dumps({"questions":len(labels),"success_rate":output["success_rate"],"mixed_group_rate":output["mixed_group_rate"],"methods":methods,"paired_brier":comparisons,"selected_replay":{k:utilities[k]["useful_at_half_budget"] for k in selected},"replay_bootstrap":output["replay_bootstrap"]},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--stage",choices=["fit","test"],required=True);args=parser.parse_args()
    with threadpool_limits(limits=2):fit() if args.stage=="fit" else test()
