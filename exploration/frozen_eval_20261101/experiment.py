"""Fresh evaluation of frozen predictors; no training-data expansion."""
import hashlib
import json
import math
import time
from pathlib import Path

ROOT = Path("/runs/cs467-frozen-eval-20261101-v1")
CODE = Path("/root/experiment")


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(): return [json.loads(line) for line in (ROOT / "records.jsonl").open()]
def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + ".tmp"); t.write_text(json.dumps(v, indent=2, allow_nan=False)+"\n"); t.replace(p)


def prepare(commit):
    from collections import Counter
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / "manifest.json").exists(): return read(ROOT / "manifest.json")
    source = Path("/runs/cs467-predictor-scale-20261101-v1")
    assert sha(source / "records.jsonl") == read(source / "manifest.json")["records_sha256"]
    selected = [dict(r, source_scale_index=r["index"], index=i,
                     sample_seed=4671108+1009*i) for i, r in enumerate(
                         r for r in map(json.loads, (source / "records.jsonl").open()) if r["role"] == "fresh_test")]
    assert len(selected) == 500 and len({r["question_hash"] for r in selected}) == 500
    assert dict(Counter(r["group"] for r in selected)) == read(CODE / "protocol.json")["groups"]
    (ROOT / "records.jsonl").write_text("".join(json.dumps(r)+"\n" for r in selected))
    write(ROOT / "protocol.json", read(CODE / "protocol.json"))
    result = {"questions": 500, "answers": 2000, "groups": dict(Counter(r["group"] for r in selected)),
              "records_sha256": sha(ROOT / "records.jsonl"), "new_training_examples": 0,
              "note": "Fresh questions previously reserved before outcomes; frozen evaluation only."}
    write(ROOT / "manifest.json", result); commit(); return result


def helper():
    import style_engine
    style_engine.ROOT = ROOT; style_engine.CODE = CODE
    return style_engine


def extract(commit): return helper().extract(commit)


def predict(commit):
    result = helper().predict(commit)
    source = ROOT / "code"; source.mkdir(exist_ok=True)
    for path in [CODE / "experiment.py", Path("/root/style_engine.py"), Path("/root/scale_engine.py")]:
        (source / path.name).write_bytes(path.read_bytes())
    result["source_sha256"] = {p.name: sha(p) for p in source.iterdir()}
    write(ROOT / "prediction_lock.json", result); commit(); return result


def generate(commit):
    from vllm import LLM, SamplingParams
    cfg = read(CODE / "protocol.json"); dest = ROOT / "shard_0"; dest.mkdir(exist_ok=True)
    if (dest / "complete.json").exists(): return read(dest / "complete.json")
    assert (ROOT / "prediction_lock.json").exists()
    done = {r["index"] for p in dest.glob("batch_*.jsonl") for r in map(json.loads, p.open())}
    pending = [r for r in rows() if r["index"] not in done]
    llm = LLM(model=cfg["solver"], revision=cfg["revision"], tokenizer_revision=cfg["revision"], dtype="bfloat16",
              max_model_len=10240, gpu_memory_utilization=.85, max_num_seqs=48, max_num_batched_tokens=8192,
              enable_chunked_prefill=True, enforce_eager=True, seed=cfg["seed"], generation_config="vllm", enable_prefix_caching=False)
    tokenizer = llm.get_tokenizer(); start = time.monotonic()
    for offset in range(0, len(pending), 64):
        batch = pending[offset:offset+64]
        responses = llm.generate([{"prompt_token_ids": tokenizer.encode(r["prompt"], add_special_tokens=False)} for r in batch],
                                 [SamplingParams(n=4, seed=r["sample_seed"], **cfg["sampling"]) for r in batch], use_tqdm=False)
        output = [{"index": r["index"], "samples": [{"text": s.text, "tokens": len(s.token_ids), "finish_reason": s.finish_reason} for s in answer.outputs]} for r, answer in zip(batch, responses)]
        path = dest / f"batch_{batch[0]['index']:05d}.jsonl"; assert not path.exists()
        path.write_text("".join(json.dumps(r)+"\n" for r in output)); commit()
        print(json.dumps({"eval_questions_done": len(done)+offset+len(batch), "total": 500}), flush=True)
    result = {"questions": 500, "answers": 2000, "seconds": time.monotonic()-start}
    write(dest / "complete.json", result); commit(); return result


def grade(commit):
    import scale_engine
    scale_engine.ROOT = ROOT
    return scale_engine.grade(commit, fresh=True)


def quality_summary(commit):
    """Audit completion and grading flags without exporting raw examples."""
    import re
    from collections import Counter
    from scale_engine import boxed
    rr = rows()
    grades = {g["index"]: g for g in read(ROOT / "fresh_grades.json")}
    answers = {a["index"]: a for path in (ROOT / "shard_0").glob("batch_*.jsonl")
               for a in map(json.loads, path.open())}
    assert set(grades) == set(answers) == set(range(500))
    groups = {}
    for row in rr:
        stats = groups.setdefault(row["group"], Counter())
        stats["questions"] += 1
        samples = answers[row["index"]]["samples"]
        scored = grades[row["index"]]["samples"]
        assert len(samples) == len(scored) == 4
        for sample, grade_item in zip(samples, scored):
            stats["answers"] += 1
            stats["successes"] += int(grade_item["correct"])
            for flag in ["missing_box", "truncated", "percent_unit_fixed"]:
                stats[flag] += int(grade_item[flag])
            stats["unparsed"] += int(not grade_item["parsed"])
            if row["group"] == "arc_challenge":
                final = boxed(sample["text"])
                match = re.fullmatch(r"\\boxed\{\s*([A-D])\s*\}", final)
                gold = row["gold"].strip()
                gold_match = re.fullmatch(r"\\boxed\{\s*([A-D])\s*\}", gold)
                gold = gold_match[1] if gold_match else gold
                assert gold in "ABCD" and len(gold) == 1
                stats["arc_canonical_answers"] += int(match is not None)
                if match:
                    stats["arc_grading_disagreements"] += int((match[1] == gold) != grade_item["correct"])
    result = {"groups": groups, "generation_complete": (ROOT / "shard_0/complete.json").exists(),
              "questions": 500, "answers": 2000}
    write(ROOT / "quality_summary.json", result); commit(); return result


def evaluate(commit):
    import sys
    sys.path.insert(0, "/root")
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from predictor.model import score
    rr = rows(); lock = read(ROOT / "prediction_lock.json")
    for name, key in [("records.jsonl", "records_sha256"), ("predictions.npz", "predictions_sha256"), ("logits.npz", "logits_sha256")]: assert sha(ROOT / name) == lock[key]
    grades = {g["index"]: g for g in read(ROOT / "fresh_grades.json")}
    assert len(grades) == 500 and all(g["n"] == 4 for g in grades.values())
    forecasts = dict(np.load(ROOT / "predictions.npz")); logits = dict(np.load(ROOT / "logits.npz"))
    constant = 4399/4792; forecasts["training_constant"] = np.full(500, constant); logits["training_constant"] = np.full(500, np.log(constant/(1-constant)))
    groups = np.array([r["group"] for r in rr]); c = np.array([grades[i]["successes"] for i in range(500)]); n = np.full(500, 4)
    result = {"manifest": read(ROOT / "manifest.json"), "metrics": {}, "new_training_examples": 0,
              "scope": "Frozen-head evaluation. All groups are new question holdouts; math question families and source familiarity differ. No test-based fitting or calibration."}
    for head, prediction in forecasts.items():
        metric = score(c, n, np.clip(prediction, .005, .995), groups)
        metric["equal_group_brier"] = float(np.mean([g["brier"] for g in metric["groups"].values()]))
        for group, row in metric["groups"].items():
            mask = groups == group; y = c[mask]/4; p = prediction[mask]
            row["mean_raw_prediction"] = float(p.mean()); row["forecast_error"] = float(np.mean(p-y))
            row["outcome_auroc"] = float(roc_auc_score(np.r_[np.ones(len(y)), np.zeros(len(y))],
                np.r_[logits[head][mask], logits[head][mask]], sample_weight=np.r_[y,1-y])) if 0<y.mean()<1 else None
            row["pass_at_k"] = {str(k): {"predicted": float(np.mean(1-(1-p)**k)),
                "observed": float(np.mean([1-math.comb(4-int(v), k)/math.comb(4,k) if 4-int(v)>=k else 1 for v in c[mask]]))} for k in [1,2,4]}
            rng = np.random.default_rng(4671109); draw = rng.integers(0,len(y),size=(2000,len(y)))
            row["forecast_error_ci95"] = np.quantile((p-y)[draw].mean(axis=1), [.025,.975]).tolist()
        result["metrics"][head] = metric
    result["prediction_lock_sha256"] = sha(ROOT / "prediction_lock.json")
    write(ROOT / "evaluate.json", result); commit(); return result


def historical_audit(commit):
    import sys
    sys.path.insert(0, "/root")
    import joblib
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from predictor.model import SuccessPredictor, score
    broad = Path("/runs/cs467-generalization-eval-20261028-v1")
    old = Path("/runs/cs467-data-quality-20261028-v1")
    spec = read("/root/predictor/baseline.json")
    assert sha(old / "fits/all_data_final/model.joblib") == spec["source_model_sha256"]
    obj = joblib.load(old / "fits/all_data_final/model.joblib")
    model = SuccessPredictor.from_sklearn(obj["transform"], obj["head"])
    raw = model.predict(np.load(broad / "features.npy", mmap_mode="r")[:,1], bounds=None)
    records = [json.loads(line) for line in (broad / "records.jsonl").open()]
    grades = {g["index"]: g for g in read(broad / "grades.json")}
    keep = read(broad / "evaluate.json")["eligibility"]["eligible_indices"]
    result = {"head": "Original2396 final-layer logistic, frozen", "panels": {},
              "scope": "Previously studied historical tests; diagnostic only. Bootstrap resamples whole questions, keeping all four outcomes together."}
    for group in sorted({records[i]["panel"] for i in keep}):
        indices = [i for i in keep if records[i]["panel"] == group]
        c = np.array([grades[i]["successes"] for i in indices]); n = np.array([grades[i]["n"] for i in indices]); y = c/n; p = raw[indices]
        row = score(c,n,np.clip(p,.005,.995))
        def auc(yy, pp):
            return float(roc_auc_score(np.r_[np.ones(len(yy)),np.zeros(len(yy))], np.r_[pp,pp], sample_weight=np.r_[yy,1-yy]))
        row["auroc"] = auc(y,p)
        row["forecast_error"] = float(np.mean(p-y))
        observed4 = (c>0).astype(float); predicted4 = 1-(1-p)**4
        row["pass4"] = {"predicted": float(predicted4.mean()), "observed": float(observed4.mean()), "error": float(np.mean(predicted4-observed4))}
        rng = np.random.default_rng(4671110); draws = rng.integers(0,len(p),size=(2000,len(p)))
        row["forecast_error_ci95"] = np.quantile((p-y)[draws].mean(axis=1),[.025,.975]).tolist()
        row["pass4"]["error_ci95"] = np.quantile((predicted4-observed4)[draws].mean(axis=1),[.025,.975]).tolist()
        if group in {"aime", "arc_challenge"}:
            values = [auc(y[draw],p[draw]) for draw in draws if 0<y[draw].mean()<1]
            row["auroc_ci95"] = np.quantile(values,[.025,.975]).tolist()
        risk = np.argsort(p)[:max(1,len(p)//5)]
        row["overall_failure_rate"] = float(1-y.mean())
        row["lowest_predicted_fifth_failure_rate"] = float(1-y[risk].mean())
        row["training_constant_nll"] = score(c,n,np.full(len(p),4399/4792))["nll"]
        result["panels"][group] = row
    write(ROOT / "historical_audit.json", result); commit(); return result
