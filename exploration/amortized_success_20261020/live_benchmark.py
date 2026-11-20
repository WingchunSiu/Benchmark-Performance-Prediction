"""Fresh adaptive collection benchmark with validation-locked prompt orders."""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent


def run(teacher,cache,p,extra_cost=False):
    from evaluate import mixed_probability,ordered_indices
    lock=json.loads((ROOT/"LOCK.json").read_text())
    assert hashlib.sha256((ROOT/"predictions_all.parquet").read_bytes()).hexdigest()==lock["prediction_sha256"]
    rows=[r for r in map(json.loads,(ROOT/"prompts.jsonl").read_text().splitlines()) if r["split"]=="test"]
    specs=p["live_benchmark"];df=pd.read_parquet(ROOT/"predictions_all.parquet");df=df[df.split=="test"]
    ids=[r["index"] for r in rows];policies={"uniform":"constant/uniform","cheap":lock["chosen_cheap"],"neural":lock["chosen_neural"]}
    if extra_cost:policies["cost_control"]="cost_only/cost_only"
    orders={};overhead={}
    for label,key in policies.items():
        name,mode=key.split('/');part=df[df.method==(name if name!="cost_only" else "constant")].set_index("index").loc[ids]
        probs=part.probability.to_numpy();cost=part.predicted_group_output_tokens.to_numpy()
        score=np.ones(len(rows)) if mode=="uniform" else 1/cost if mode=="cost_only" else (probs if mode.startswith("direct") else mixed_probability(probs))/(cost if mode in ["cost_aware","direct_cost"] else 1)
        orders[label]={seed:(np.random.default_rng(seed).permutation(len(rows)) if mode=="uniform" else ordered_indices(score,seed)) for seed in specs["replicate_seeds"]}
        overhead[label]=lock["predictor_overheads_seconds"].get(name,0)+(lock["cpu_text_seconds"] if (mode in ["cost_aware","direct_cost"] and "tfidf" not in name) or mode=="cost_only" else 0)
    output_dir=ROOT/"benchmark";output_dir.mkdir(exist_ok=True)
    grader_log=(output_dir/"grader_stderr.log").open("a")
    process=subprocess.Popen([str(ROOT.parent/"self_success_20261020/.venv/bin/python"),str(ROOT/"grade.py"),"--server"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=grader_log,text=True,bufsize=1)
    # Initialize the grading process outside the warm per-policy measurement.
    process.stdin.write("[]\n");process.stdin.flush();assert "rows" in json.loads(process.stdout.readline())
    runs=[]
    try:
        for rep,seed in enumerate(specs["replicate_seeds"]):
            method_order=np.random.default_rng(seed+1).permutation(list(policies))
            for label in method_order:
                dest=output_dir/f"{rep}_{label}.json"
                if dest.exists():
                    r=json.loads(dest.read_text());runs.append(r);print("Reusing completed live policy",rep,label,flush=True);continue
                order=orders[label][seed];selected=[];useful=0;tokens=0;generation=grading=rpc=0.;batches=[]
                for off in range(0,min(specs["max_questions"],len(order)),specs["batch_questions"]):
                    inds=order[off:off+specs["batch_questions"]]
                    batch=[{**rows[i],"samples":4} for i in inds]
                    key=f"live_{rep}_{label}_{off:04d}";local_meta=output_dir/(key+".meta.json");local_output=output_dir/(key+".jsonl")
                    if local_meta.exists() and local_output.exists():
                        meta=json.loads(local_meta.read_text());outputs=[json.loads(l) for l in local_output.read_text().splitlines()];call_seconds=meta.get("observed_rpc_seconds",0.)
                    else:
                        t=time.monotonic();meta=teacher.generate.remote(batch,p["run_id"],key,p["sampling"],seed);call_seconds=time.monotonic()-t
                        meta["observed_rpc_seconds"]=call_seconds
                        data=b"".join(cache.read_file(f"results/{p['run_id']}/{key}.jsonl"));local_output.write_bytes(data);local_meta.write_text(json.dumps(meta,indent=2));outputs=list(map(json.loads,data.decode().splitlines()))
                    t=time.perf_counter();process.stdin.write(json.dumps(outputs)+"\n");process.stdin.flush();graded=json.loads(process.stdout.readline());grading_elapsed=time.perf_counter()-t
                    if "error" in graded:raise RuntimeError(graded["error"])
                    good=sum(r["mixed_groups"][0] for r in graded["rows"])
                    useful+=good;generation+=meta["generation_seconds"];grading+=grading_elapsed;rpc+=call_seconds;tokens+=meta["output_tokens"];selected.extend(r["index"] for r in outputs)
                    batches.append({"offset":off,"questions":len(batch),"mixed_groups":good,"generation_seconds":meta["generation_seconds"],"grading_seconds":grading_elapsed,"output_tokens":meta["output_tokens"],"indices":[r["index"] for r in outputs]})
                    print(json.dumps({"live_replica":rep,"policy":label,"questions":len(selected),"mixed_groups":useful,"generation_seconds":round(generation,2)}),flush=True)
                    if useful>=specs["target_mixed_groups"]:break
                result={"replica":rep,"seed":seed,"policy":label,"locked_method":policies[label],"questions_generated":len(selected),"mixed_groups":useful,"output_tokens":tokens,"generation_seconds":generation,"grading_seconds":grading,"prediction_seconds_full400_pool":overhead[label],"warm_charged_seconds":generation+grading+overhead[label],"rpc_wall_seconds_including_any_cold_start":rpc,"target_reached":useful>=specs["target_mixed_groups"],"useful_groups_per_charged_second":useful/(generation+grading+overhead[label]),"batches":batches,"scope":"Warm solver generation plus local grading plus separately measured same-H100 predictor time. Loading/network/artifact persistence excluded from charged warm compute; RPC time separately recorded. Every completed batch is fully charged and all its mixed groups counted."}
                dest.write_text(json.dumps(result,indent=2));runs.append(result)
        summary={"policies":policies,"runs":runs,"aggregates":{}}
        for label in policies:
            rs=[r for r in runs if r["policy"]==label]
            summary["aggregates"][label]={"replicates":len(rs),"total_mixed_groups":sum(r["mixed_groups"] for r in rs),"total_questions":sum(r["questions_generated"] for r in rs),"total_output_tokens":sum(r["output_tokens"] for r in rs),"total_charged_seconds":sum(r["warm_charged_seconds"] for r in rs),"mixed_groups_per_second":sum(r["mixed_groups"] for r in rs)/sum(r["warm_charged_seconds"] for r in rs),"replica_groups_per_second":[r["useful_groups_per_charged_second"] for r in rs]}
        for label in ["cheap","neural"]+(["cost_control"] if extra_cost else []):
            summary["aggregates"][label]["throughput_relative_uniform"]=summary["aggregates"][label]["mixed_groups_per_second"]/summary["aggregates"]["uniform"]["mixed_groups_per_second"]
        (ROOT/("posthoc_cost_control_results.json" if extra_cost else "live_benchmark_results.json")).write_text(json.dumps(summary,indent=2));print(json.dumps({"live_aggregates":summary["aggregates"]},indent=2))
    finally:
        process.stdin.close();process.wait(timeout=30);grader_log.close()
