"""Artifact identity, question isolation and target alignment checks."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent


def main():
    manifest=json.loads((ROOT/"manifest.json").read_text())
    for name,h in manifest["sha256"].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    rows=[json.loads(l) for l in (ROOT/"records.jsonl").read_text().splitlines()];prompts=[json.loads(l) for l in (ROOT/"prompts.jsonl").read_text().splitlines()]
    assert [r["index"] for r in rows]==list(range(1600))
    norm=lambda t:" ".join(t.split())
    assert len({norm(r["problem"]) for r in rows})==1600
    old=[json.loads(l) for l in (ROOT.parent/"self_success_20261020/records.jsonl").read_text().splitlines()]
    assert not {norm(r["problem"]) for r in old if r["split"]=="test"}&{norm(r["problem"]) for r in rows if r["split"]=="test"}
    assert all("gold" not in r and "q" not in r and "labels" not in r for r in prompts)
    p=json.loads((ROOT/"protocol.json").read_text());checked=0
    for file in sorted((ROOT/"rollouts").glob("*.jsonl")):
        meta=json.loads(file.with_suffix(".json").read_text());assert hashlib.sha256(file.read_bytes()).hexdigest()==meta["artifact_sha256"]
        assert meta["model"]==p["teacher"] and meta["sampling"]==p["sampling"]
        data=list(map(json.loads,file.read_text().splitlines()))
        assert meta["output_tokens"]==sum(s["output_tokens"] for r in data for s in r["samples"])
        for r in data:
            assert r["input_tokens"]==rows[r["index"]]["input_tokens"]
            assert len(r["samples"])==p["splits"][rows[r["index"]]["split"]]["samples"]
        checked+=len(data)
    if (ROOT/"LOCK.json").exists():
        lock=json.loads((ROOT/"LOCK.json").read_text());assert hashlib.sha256((ROOT/"predictions_all.parquet").read_bytes()).hexdigest()==lock["prediction_sha256"]
        df=pd.read_parquet(ROOT/"predictions_all.parquet")
        for method,g in df.groupby("method"):
            assert len(g)==1600 and len(set(g["index"]))==1600 and g.probability.between(0,1).all()
        for split in ["train","validation","test"]:
            f=ROOT/f"labels_{split}.json"
            if not f.exists():continue
            for r in json.loads(f.read_text())["rows"]:
                assert r["split"]==split
                assert r["rate"]==np.mean([s["label"] for s in r["samples"]])
                assert len(r["samples"])==p["splits"][split]["samples"]
    benchmark_batches=0
    if (ROOT/"benchmark").exists():
        for f in (ROOT/"benchmark").glob("*.jsonl"):
            meta=json.loads(f.with_suffix(".meta.json").read_text());assert hashlib.sha256(f.read_bytes()).hexdigest()==meta["artifact_sha256"]
            data=list(map(json.loads,f.read_text().splitlines()))
            assert meta["output_tokens"]==sum(s["output_tokens"] for r in data for s in r["samples"])
            assert meta["model"]==p["teacher"] and meta["sampling"]==p["sampling"]
            assert all(rows[r["index"]]["split"]=="test" and len(r["samples"])==4 for r in data)
            benchmark_batches+=1
        for name in ["live_benchmark_results.json","posthoc_cost_control_results.json"]:
            f=ROOT/name
            if not f.exists():continue
            result=json.loads(f.read_text())
            for r in result["runs"]:
                assert r["questions_generated"]==sum(b["questions"] for b in r["batches"])
                assert r["mixed_groups"]==sum(b["mixed_groups"] for b in r["batches"])
                assert abs(r["generation_seconds"]-sum(b["generation_seconds"] for b in r["batches"]))<1e-8
                assert abs(r["warm_charged_seconds"]-r["generation_seconds"]-r["grading_seconds"]-r["prediction_seconds_full400_pool"])<1e-8
                for b in r["batches"]:
                    key=f"live_{r['replica']}_{r['policy']}_{b['offset']:04d}"
                    m=json.loads((ROOT/"benchmark"/(key+".meta.json")).read_text())
                    assert m["seed"]==r["seed"] and m["output_tokens"]==b["output_tokens"]
                    assert m["generation_seconds"]==b["generation_seconds"]
    provenance=json.loads((ROOT/"grading_provenance.json").read_text())
    for name,h in provenance["policy_source_sha256"].items():assert hashlib.sha256((ROOT.parent/"self_success_20261020"/name).read_bytes()).hexdigest()==h
    out={"status":"passed","unique_questions":1600,"prior_test_overlap":0,"raw_generation_questions_checked":checked,"benchmark_batches_checked":benchmark_batches,"test_outcomes_present":(ROOT/"labels_test.json").exists(),"prediction_lock_present":(ROOT/"LOCK.json").exists()}
    (ROOT/"integrity_checks.json").write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))


if __name__=="__main__":main()
