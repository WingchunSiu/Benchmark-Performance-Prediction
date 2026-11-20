"""Fixed-policy 8B data scaling. Raw artifacts stay on the remote volume."""
import hashlib
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/runs/cs467-predictor-scale-20261101-v1")
OLD = Path("/runs/cs467-data-quality-20261028-v1")
BROAD = Path("/runs/cs467-generalization-eval-20261028-v1")
CODE = Path("/root/experiment")


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canon(s): return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s)).casefold()
def rows(): return [json.loads(line) for line in (ROOT / "records.jsonl").open()]
def policy(): return read(CODE / "protocol.json")


def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def boxed(text):
    for match in reversed(list(re.finditer(r"\\boxed\{", text))):
        depth, end = 1, match.end()
        while end < len(text) and depth:
            depth += (text[end] == "{") - (text[end] == "}")
            end += 1
        if depth == 0: return text[match.start():end]
    return ""


def cohort(row):
    return "gsm8k" if row["source"] == "gsm8k" else ("easy_math" if row["level"] <= 2 else "harder_math")


def prepare(commit):
    import numpy as np
    import pandas as pd
    from math_verify import parse, verify
    from transformers import AutoTokenizer

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = policy()
    if (ROOT / "manifest.json").exists():
        assert read(ROOT / "protocol.json") == cfg
        return read(ROOT / "manifest.json")
    old = [json.loads(line) for line in (OLD / "records.jsonl").open()]
    old_manifest = read(OLD / "manifest.json")
    assert sha(OLD / "records.jsonl") == old_manifest["records_sha256"]
    assert (old_manifest["model"], old_manifest["revision"], old_manifest["sampling"]) == (
        cfg["solver"], cfg["revision"], cfg["sampling"])
    train_old = set(np.load(OLD / "fits/all_data_final/train_indices.npy").tolist())
    assert len(train_old) == 2396
    selected = []
    for row in old:
        if row["role"] == "train" and row["index"] not in train_old: continue
        copied = dict(row, old_index=row["index"], index=len(selected), n_samples=0,
                      reused=True, question_hash=hashlib.sha256(canon(row["problem"]).encode()).hexdigest())
        selected.append(copied)
    assert len(selected) == 3156
    seen = {canon(row["problem"]) for row in old}
    for path in [Path("/runs/cs467-balanced-math-20261027-v2/records.jsonl"),
                 BROAD / "records.jsonl", Path("/runs/cs467-math-swe-idbd-20261030-v1/records.jsonl")]:
        if path.exists(): seen.update(canon(json.loads(line)["problem"]) for line in path.open())
    tok = AutoTokenizer.from_pretrained(cfg["solver"], revision=cfg["revision"])
    rejected = Counter()
    rng = np.random.default_rng(cfg["seed"])

    def cached(dataset, revision, part, official, broad=False):
        base = BROAD if broad else OLD
        path = base / "source_cache" / ("datasets--" + dataset.replace("/", "--")) / "snapshots" / revision / part / (official + "-00000-of-00001.parquet")
        assert path.exists(), str(path)
        return pd.read_parquet(path)

    def candidates(official, topics):
        out = []
        gsm = cached("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main", official)
        for i, row in gsm.iterrows():
            out.append(dict(source="gsm8k", topic="word_problem", level=0, official_split=official,
                            source_row=int(i), problem=row["question"],
                            gold="$" + row["answer"].split("####")[-1].strip() + "$"))
        for topic in topics:
            df = cached("EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3", topic, official)
            for i, row in df.iterrows():
                if row["level"] not in ["Level " + str(k) for k in range(1, 6)]: continue
                out.append(dict(source="math", topic=topic, level=int(row["level"][-1]), official_split=official,
                                source_row=int(i), problem=row["problem"], gold=boxed(row["solution"])))
        return out

    def accept(row, role, group, samples):
        key = canon(row["problem"])
        if key in seen: rejected["prior_or_duplicate"] += 1; return False
        gold = parse(row["gold"])
        if not gold or not verify(gold, gold): rejected["reference_parse"] += 1; return False
        suffix = "\n\nSolve the problem. Put your final answer in \\boxed{...}."
        if group == "arc_challenge": suffix = "\n\nAnswer the question. Put only the option letter in \\boxed{...}."
        prompt = tok.apply_chat_template([{"role": "user", "content": row["problem"] + suffix}],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
        length = len(tok.encode(prompt, add_special_tokens=False))
        if length > 2048: rejected["prompt_length"] += 1; return False
        row.update(index=len(selected), role=role, group=group, n_samples=samples,
                   prompt=prompt, prompt_tokens=length, reused=False,
                   question_hash=hashlib.sha256(key.encode()).hexdigest())
        selected.append(row); seen.add(key); return True

    def ordered(pool, stratified=True):
        groups = defaultdict(list)
        for row in pool: groups[(row["topic"], row["level"]) if stratified else "all"].append(row)
        for group in groups.values(): rng.shuffle(group)
        while any(groups.values()):
            keys = list(groups); rng.shuffle(keys)
            for key in keys:
                if groups[key]: yield groups[key].pop()

    pool = candidates("train", cfg["math_training_topics"])
    old_count = Counter(cohort(r) for r in selected if r["role"] == "train")
    for kind, target in cfg["training_cohorts"].items():
        needed, got = target - old_count[kind], 0
        for row in ordered([r for r in pool if cohort(r) == kind], kind != "gsm8k"):
            if accept(row, "train_new", "gsm8k" if kind == "gsm8k" else "math:" + row["topic"], 1): got += 1
            if got == needed: break
        assert got == needed, (kind, needed, got)
        print(json.dumps({"prepared_training_cohort": kind, "new_questions": got}), flush=True)
    test_pool = candidates("test", cfg["math_training_topics"] + ["geometry", "counting_and_probability"])
    for group, count in cfg["fresh_evaluation"].items():
        if group == "arc_challenge":
            df = cached("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "ARC-Challenge", "test", True)
            available = []
            for i, row in df.iterrows():
                labels, texts = list(row["choices"]["label"]), list(row["choices"]["text"])
                answer = chr(65 + labels.index(str(row["answerKey"])))
                available.append(dict(source="arc", topic="science", level=0, official_split="test", source_row=int(i),
                                      problem=row["question"] + "\n" + "\n".join(f"{chr(65+j)}. {text}" for j, text in enumerate(texts)),
                                      gold="\\boxed{" + answer + "}"))
        else:
            wanted = cfg["math_training_topics"] if group == "math_familiar" else [
                "geometry" if group == "math_geometry" else "counting_and_probability"]
            available = [r for r in test_pool if (r["source"] == "gsm8k" if group == "gsm8k" else r["source"] == "math" and r["topic"] in wanted)]
        got = 0
        for row in ordered(available, group not in {"gsm8k", "arc_challenge"}):
            if accept(row, "fresh_test", group, 4): got += 1
            if got == count: break
        assert got == count, (group, count, got)
    assert len(selected) == 9260 and len({r["question_hash"] for r in selected}) == 9260
    training = [r for r in selected if r["role"] in {"train", "train_new"}]
    assert len(training) == 8000 and all(r["source"] != "math" or r["topic"] in cfg["math_training_topics"] for r in training)
    (ROOT / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in selected))
    write(ROOT / "protocol.json", cfg)
    result = {"questions": len(selected), "training_questions": 8000, "retained_training": 2396,
              "new_training": 5604, "new_answers": sum(r["n_samples"] for r in selected),
              "fresh_test_questions": 500, "roles": dict(Counter(r["role"] for r in selected)),
              "training_cohorts": dict(Counter(cohort(r) for r in training)), "rejected": dict(rejected),
              "records_sha256": sha(ROOT / "records.jsonl"), "source_records_sha256": sha(OLD / "records.jsonl"),
              "source_grades_sha256": sha(OLD / "grades.json"), "protocol_sha256": sha(ROOT / "protocol.json")}
    write(ROOT / "manifest.json", result); commit(); return result


def generate(shard, commit):
    from vllm import LLM, SamplingParams
    cfg = policy(); dest = ROOT / f"shard_{shard}"; dest.mkdir(exist_ok=True)
    if (dest / "complete.json").exists(): return read(dest / "complete.json")
    available = [r for r in rows() if r["n_samples"] and r["index"] % 2 == shard]
    done = {json.loads(line)["index"] for path in dest.glob("batch_*.jsonl") for line in path.open()}
    pending = [r for r in available if r["index"] not in done]
    start = time.monotonic()
    llm = LLM(model=cfg["solver"], revision=cfg["revision"], tokenizer_revision=cfg["revision"], dtype="bfloat16",
              max_model_len=10240, gpu_memory_utilization=.85, max_num_seqs=48, max_num_batched_tokens=8192,
              enable_chunked_prefill=True, enforce_eager=True, seed=cfg["seed"], generation_config="vllm", enable_prefix_caching=False)
    tokenizer = llm.get_tokenizer(); tokens = 0
    for offset in range(0, len(pending), 128):
        batch = pending[offset:offset+128]
        answers = llm.generate([{"prompt_token_ids": tokenizer.encode(r["prompt"], add_special_tokens=False)} for r in batch],
                               [SamplingParams(n=r["n_samples"], seed=cfg["seed"] + 1009*r["index"], **cfg["sampling"]) for r in batch], use_tqdm=False)
        output = [{"index": r["index"], "samples": [{"text": s.text, "tokens": len(s.token_ids), "finish_reason": s.finish_reason} for s in a.outputs]} for r, a in zip(batch, answers)]
        path = dest / f"batch_{batch[0]['index']:05d}.jsonl"; assert not path.exists()
        path.write_text("".join(json.dumps(r) + "\n" for r in output)); tokens += sum(s["tokens"] for r in output for s in r["samples"])
        commit(); print(json.dumps({"shard": shard, "done": len(done)+offset+len(batch), "total": len(available), "seconds": round(time.monotonic()-start)}), flush=True)
    result = {"shard": shard, "questions": len(available), "new_tokens": tokens, "seconds": time.monotonic()-start}
    write(dest / "complete.json", result); commit(); return result


def extract(commit):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    if (ROOT / "extract.json").exists(): return read(ROOT / "extract.json")
    cfg = policy(); rr = rows()
    x = np.empty((len(rr), 4096), dtype=np.float16)
    old_x = np.load(OLD / "features.npy", mmap_mode="r")[:, 1]
    for row in rr:
        if row["reused"]: x[row["index"]] = old_x[row["old_index"]]
    tokenizer = AutoTokenizer.from_pretrained(cfg["solver"], revision=cfg["revision"])
    pending = [r["index"] for r in rr if not r["reused"]]
    tokens = {i: tokenizer.encode(rr[i]["prompt"], add_special_tokens=False) for i in pending}
    order = sorted(pending, key=lambda i: len(tokens[i])); captured = {}
    model = AutoModel.from_pretrained(cfg["solver"], revision=cfg["revision"], torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    assert len(model.layers) == 36
    hook = model.norm.register_forward_hook(lambda mod, args, output: captured.update(final=output[:, -1].float().cpu().numpy()))
    start = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(order), 16):
            ii = order[offset:offset+16]; width = max(len(tokens[i]) for i in ii)
            ids = torch.full((len(ii), width), tokenizer.pad_token_id, device="cuda", dtype=torch.long); mask = torch.zeros_like(ids)
            for j, i in enumerate(ii): ids[j, -len(tokens[i]):] = torch.tensor(tokens[i], device="cuda"); mask[j, -len(tokens[i]):] = 1
            model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1)-1).clamp_min(0), use_cache=False)
            x[ii] = captured["final"]
    hook.remove(); assert np.isfinite(x).all(); np.save(ROOT / "features.npy", x)
    result = {"shape": list(x.shape), "reused_rows": len(rr)-len(pending), "new_rows": len(pending), "seconds": time.monotonic()-start, "sha256": sha(ROOT / "features.npy")}
    write(ROOT / "extract.json", result); commit(); return result


def grade(commit, fresh=False):
    from math_verify import parse, verify
    rr = rows(); old_grades = {r["index"]: r for r in read(OLD / "grades.json")}
    output = {json.loads(line)["index"]: json.loads(line) for shard in range(2)
              for path in (ROOT / f"shard_{shard}").glob("batch_*.jsonl") for line in path.open()}
    if fresh: assert (ROOT / "prediction_lock.json").exists()
    grades, flags = [], []
    for row in rr:
        if (row["role"] == "fresh_test") != fresh: continue
        if row["reused"]:
            item = dict(old_grades[row["old_index"]], index=row["index"])
            grades.append(item); continue
        answer = output[row["index"]]; assert len(answer["samples"]) == row["n_samples"]
        gold = parse(row["gold"]); samples = []
        for j, sample in enumerate(answer["samples"]):
            final = boxed(sample["text"]); pred = parse(final) if final else []
            raw = bool(verify(gold, pred)) if pred else False; correct = raw
            percent_question = bool(re.search(r"\b(?:what|which)\s+(?:percent|percentage)\b|\b(?:what|find|calculate|determine|compute)\s+(?:is\s+)?(?:the\s+)?(?:percent|percentage)\b|\bas\s+a\s+percent(?:age)?\b", row["problem"], re.I))
            if not correct and "%" in final and "%" not in row["gold"] and percent_question:
                unitless = parse(final.replace("\\%", "").replace("%", "")); correct = bool(verify(gold, unitless)) if unitless else False
            item = {"correct": correct, "raw_correct": raw, "percent_unit_fixed": correct and not raw,
                    "parsed": bool(pred), "missing_box": not bool(final), "truncated": sample["finish_reason"] == "length", "tokens": sample["tokens"]}
            samples.append(item)
            if not pred or item["truncated"]: flags.append({"index": row["index"], "sample": j, **item})
        grades.append({"index": row["index"], "successes": sum(s["correct"] for s in samples), "n": len(samples), "samples": samples})
    prefix = "fresh" if fresh else "training"
    write(ROOT / (prefix + "_grades.json"), grades); write(ROOT / (prefix + "_flags.json"), flags)
    groups = defaultdict(list)
    for row in grades: groups[rr[row["index"]]["role"]].append(row)
    summary = {role: {"questions": len(g), "answers": sum(r["n"] for r in g), "successes": sum(r["successes"] for r in g)} for role, g in groups.items()}
    summary["flags"] = len(flags); write(ROOT / (prefix + "_grading.json"), summary); commit(); return summary


def grade_train(commit): return grade(commit, False)
def grade_test(commit): return grade(commit, True)


def status(commit):
    result = {}
    for shard in range(2):
        files = list((ROOT / f"shard_{shard}").glob("batch_*.jsonl"))
        result[str(shard)] = {"questions": sum(1 for p in files for _ in p.open()), "complete": (ROOT / f"shard_{shard}/complete.json").exists()}
    result.update({name: (ROOT / name).exists() for name in ["extract.json", "training_grades.json", "prediction_lock.json", "evaluate.json"]})
    return result


def partial_quality(commit):
    import numpy as np
    rr = rows(); completed = []
    for shard in range(2):
        for path in (ROOT / f"shard_{shard}").glob("batch_*.jsonl"):
            for item in map(json.loads, path.open()):
                if rr[item["index"]]["role"] == "train_new":
                    assert len(item["samples"]) == 1
                    completed.append((cohort(rr[item["index"]]), item["samples"][0]))
    def summarize(items):
        return {name: {"answers": len([s for group, s in items if group == name]),
                       "mean_tokens": float(np.mean([s["tokens"] for group, s in items if group == name])),
                       "truncated_fraction": float(np.mean([s.get("truncated", s.get("finish_reason") == "length") for group, s in items if group == name]))}
                for name in sorted({group for group, _ in items})}
    old_rows = [json.loads(line) for line in (OLD / "records.jsonl").open()]
    old_grades = {g["index"]: g for g in read(OLD / "grades.json")}
    indices = np.load(OLD / "fits/all_data_final/train_indices.npy")
    old = [(cohort(old_rows[int(i)]), sample) for i in indices for sample in old_grades[int(i)]["samples"]]
    return {"finished_new_training": summarize(completed), "original_training": summarize(old),
            "note": "Partial generation only; early finished questions need not represent the entire new pool."}


def nested_order(records, indices, seed):
    """Randomize within strata and interleave proportionally; prefixes are nested."""
    import numpy as np
    rng = np.random.default_rng(seed); groups = defaultdict(list)
    for i in indices:
        row = records[int(i)]; groups[(row["source"], row["topic"], row["level"])].append(int(i))
    priorities = []
    for values in groups.values():
        values = rng.permutation(values)
        priorities.extend(((j + .5) / len(values), float(rng.random()), int(i)) for j, i in enumerate(values))
    return np.array([i for _, _, i in sorted(priorities)], dtype=np.int64)


def development(records, grades, probabilities):
    import numpy as np
    from predictor.model import score
    p = np.clip(probabilities, 1e-7, 1 - 1e-7)
    def loss(indices):
        return score([grades[i]["successes"] for i in indices], [grades[i]["n"] for i in indices], p[indices])["nll"]
    groups = sorted({r["group"] for r in records if r["role"] == "dev_id"})
    assert len(groups) == 6
    familiar = [loss([r["index"] for r in records if r["role"] == "dev_id" and r["group"] == group]) for group in groups]
    return float(.5 * (np.mean(familiar) + loss([r["index"] for r in records if r["role"] == "dev_ood"])))


def fit(commit):
    import sys
    sys.path.insert(0, "/root")
    import joblib
    import numpy as np
    from predictor.model import SuccessPredictor, fit_head
    cfg = policy(); rr = rows()
    if (ROOT / "prediction_lock.json").exists(): return read(ROOT / "fit.json")
    assert not (ROOT / "fresh_grades.json").exists()
    assert sha(ROOT / "records.jsonl") == read(ROOT / "manifest.json")["records_sha256"]
    x = np.load(ROOT / "features.npy", mmap_mode="r")
    grades = {g["index"]: g for g in read(ROOT / "training_grades.json")}
    train = np.array([r["index"] for r in rr if r["role"] in {"train", "train_new"}])
    original = np.array([r["index"] for r in rr if r["role"] == "train"])
    assert len(train) == 8000 and len(original) == 2396
    assert not set(train) & {r["index"] for r in rr if r["role"] not in {"train", "train_new"}}
    assert all(grades[int(i)]["n"] == 1 for i in train if not rr[i]["reused"])
    y = {int(i): int(grades[int(i)]["samples"][0]["correct"]) for i in train}
    old_x = np.load(OLD / "features.npy", mmap_mode="r")[:, 1]
    assert all(np.array_equal(x[r["index"]], old_x[r["old_index"]]) for r in rr if r["reused"])
    obj = joblib.load(OLD / "fits/all_data_final/model.joblib")
    spec = read("/root/predictor/baseline.json")
    assert sha(OLD / "fits/all_data_final/model.joblib") == spec["source_model_sha256"]
    baseline = SuccessPredictor.from_sklearn(obj["transform"], obj["head"])
    rr_broad = [json.loads(line) for line in (BROAD / "records.jsonl").open()]
    assert not {r["question_hash"] for r in rr if r["role"] in {"train", "train_new"}} & {hashlib.sha256(canon(r["problem"]).encode()).hexdigest() for r in rr_broad}
    rx = np.load(BROAD / "features.npy", mmap_mode="r")[:, 1]
    source_predictions, broader_predictions = {}, {}
    baseline.save(ROOT / "models/original_two.npz")
    source_predictions["original_two"] = baseline.predict(x)
    broader_predictions["original_two"] = baseline.predict(rx)
    old_raw = np.load(OLD / "fits/all_data_final/prediction.npy")
    old_indices = [r["old_index"] for r in rr if r["reused"]]
    new_indices = [r["index"] for r in rr if r["reused"]]
    replay_error = float(np.max(np.abs(baseline.predict(x[new_indices], bounds=None) - old_raw[old_indices])))
    assert replay_error < 1e-6
    baseline_dev = development(rr, grades, baseline.predict(x, bounds=None))
    assert abs(baseline_dev - .29605116122553055) < 1e-7
    conditions = {"original_one": original}
    for seed in cfg["subset_seeds"]:
        order = nested_order(rr, train, seed)
        assert len(order) == len(set(order)) == 8000 and set(order) == set(train)
        for size in cfg["learning_curve_sizes"]:
            if size == 8000 and seed != cfg["subset_seeds"][0]: continue
            conditions[f"n{size}_seed{seed}"] = order[:size]
    fitted = {}; started = time.monotonic()
    for name, indices in conditions.items():
        labels = np.array([y[int(i)] for i in indices]); attempts = np.ones(len(indices), dtype=int)
        trials = []; best = None
        for c in cfg["C_grid"]:
            model = fit_head(x[indices], labels, attempts, C=c)
            loss = development(rr, grades, model.predict(x, bounds=None))
            trials.append({"C": c, "development_nll": loss})
            if best is None or (loss, c) < best[:2]: best = (loss, c, model)
        loss, c, model = best
        model.save(ROOT / "models" / (name + ".npz"))
        np.save(ROOT / "models" / (name + "_indices.npy"), indices)
        source_predictions[name] = model.predict(x); broader_predictions[name] = model.predict(rx)
        assert np.array_equal(SuccessPredictor.load(ROOT / "models" / (name + ".npz")).predict(x), source_predictions[name])
        fitted[name] = {"questions": len(indices), "outcomes_used": len(indices), "C": c,
                        "training_success_rate": float(labels.mean()), "development_nll": loss,
                        "composition": dict(Counter(cohort(rr[int(i)]) for i in indices)),
                        "trials": trials, "indices_sha256": sha(ROOT / "models" / (name + "_indices.npy"))}
        print(json.dumps({"fit": name, "C": c, "dev_nll": loss}), flush=True)
    np.savez(ROOT / "source_predictions.npz", **source_predictions)
    np.savez(ROOT / "broader_predictions.npz", **broader_predictions)
    result = {"conditions": fitted, "baseline_development_nll": baseline_dev,
              "baseline_replay_error": replay_error, "fit_seconds": time.monotonic()-started,
              "new_training_successes": sum(y[i] for i in y if not rr[i]["reused"]),
              "new_training_questions": 5604, "total_training_questions": 8000}
    write(ROOT / "fit.json", result)
    lock = {"model_sha256": {name: sha(ROOT / "models" / (name + ".npz")) for name in source_predictions},
            "source_predictions_sha256": sha(ROOT / "source_predictions.npz"),
            "broader_predictions_sha256": sha(ROOT / "broader_predictions.npz"),
            "records_sha256": sha(ROOT / "records.jsonl"), "features_sha256": sha(ROOT / "features.npy"),
            "training_grades_sha256": sha(ROOT / "training_grades.json"),
            "fit_sha256": sha(ROOT / "fit.json"), "protocol_sha256": sha(ROOT / "protocol.json"),
            "code_sha256": sha(CODE / "experiment.py"),
            "selection": cfg["selection"], "fresh_grades_absent_at_lock": True}
    write(ROOT / "prediction_lock.json", lock); commit(); return result


def audit_train(commit):
    import numpy as np
    rr = rows(); grades = read(ROOT / "training_grades.json"); rng = np.random.default_rng(4671104)
    chosen = []
    for success in [False, True]:
        options = [g["index"] for g in grades if rr[g["index"]]["role"] == "train_new" and bool(g["successes"]) == success]
        chosen.extend(rng.choice(options, size=min(8, len(options)), replace=False).tolist())
    outputs = {r["index"]: r for shard in range(2) for path in (ROOT / f"shard_{shard}").glob("batch_*.jsonl")
               for r in map(json.loads, path.open()) if r["index"] in chosen}
    by_index = {g["index"]: g for g in grades}
    return [{"index": i, "problem": rr[i]["problem"], "reference": rr[i]["gold"],
             "answer": boxed(outputs[i]["samples"][0]["text"]),
             "response_tail": outputs[i]["samples"][0]["text"][-500:],
             "grade": by_index[i]["samples"][0]} for i in chosen]


def evaluate(commit):
    import sys
    sys.path.insert(0, "/root")
    import numpy as np
    from predictor.model import score
    rr = rows(); lock = read(ROOT / "prediction_lock.json")
    for filename, key in [("source_predictions.npz", "source_predictions_sha256"),
                          ("broader_predictions.npz", "broader_predictions_sha256"),
                          ("records.jsonl", "records_sha256"), ("features.npy", "features_sha256"),
                          ("training_grades.json", "training_grades_sha256"), ("fit.json", "fit_sha256")]:
        assert sha(ROOT / filename) == lock[key]
    for name, digest in lock["model_sha256"].items(): assert sha(ROOT / "models" / (name + ".npz")) == digest
    original_grades = {r["index"]: r for r in read(ROOT / "training_grades.json")}
    fresh_grades = {r["index"]: r for r in read(ROOT / "fresh_grades.json")}
    old_test = np.array([r["index"] for r in rr if r["role"].startswith("test")])
    fresh_test = np.array([r["index"] for r in rr if r["role"] == "fresh_test"])
    assert len(old_test) == len(fresh_test) == 500 and all(fresh_grades[int(i)]["n"] == 4 for i in fresh_test)
    broad_rows = [json.loads(line) for line in (BROAD / "records.jsonl").open()]
    broad_grades = {g["index"]: g for g in read(BROAD / "grades.json")}
    keep = np.array(read(BROAD / "evaluate.json")["eligibility"]["eligible_indices"])
    source_predictions = np.load(ROOT / "source_predictions.npz"); broad_predictions = np.load(ROOT / "broader_predictions.npz")
    sets = {"fresh_test": (fresh_test, fresh_grades, rr, source_predictions),
            "historical_first_test": (old_test, original_grades, rr, source_predictions),
            "historical_broader_test": (keep, broad_grades, broad_rows, broad_predictions)}
    metrics = {}
    for label, (indices, grades, records, predictions) in sets.items():
        groups = np.array([records[int(i)].get("panel", records[int(i)]["group"]) for i in indices])
        c, n = [grades[int(i)]["successes"] for i in indices], [grades[int(i)]["n"] for i in indices]
        metrics[label] = {name: score(c, n, predictions[name][indices], groups) for name in predictions.files}
        for m in metrics[label].values(): m["equal_group_brier"] = float(np.mean([v["brier"] for v in m["groups"].values()]))
    assert abs(metrics["historical_broader_test"]["original_two"]["equal_group_nll"]-.30526661253133325) < 1e-7
    curve = {}
    for size in policy()["learning_curve_sizes"]:
        names = [name for name in source_predictions.files if name.startswith(f"n{size}_")]
        curve[str(size)] = {label: {"individual_nll": [metrics[label][name]["equal_group_nll"] for name in names],
                                  "mean_nll": float(np.mean([metrics[label][name]["equal_group_nll"] for name in names]))}
                            for label in sets}
    groups = np.array([rr[int(i)]["group"] for i in fresh_test])
    y = np.array([fresh_grades[int(i)]["successes"] / 4 for i in fresh_test])
    def losses(name):
        p = source_predictions[name][fresh_test]
        return -y*np.log(p)-(1-y)*np.log1p(-p)
    full = next(name for name in source_predictions.files if name.startswith("n8000_"))
    small_names = [name for name in source_predictions.files if name.startswith("n2396_")]
    comparisons = {}
    for name, reference in [("full_minus_matched2396", np.mean([losses(n) for n in small_names], axis=0)),
                            ("full_minus_original_two", losses("original_two"))]:
        delta = losses(full)-reference; rng = np.random.default_rng(4671105); means = []
        for group in sorted(set(groups)):
            values = delta[groups == group]
            means.append(rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1))
        comparisons[name] = {"difference": float(np.mean([delta[groups==g].mean() for g in sorted(set(groups))])),
                             "paired_question_ci95": np.quantile(np.mean(means, axis=0), [.025,.975]).tolist()}
    result = {"metrics": metrics, "learning_curve": curve, "fresh_comparisons": comparisons,
              "fit": read(ROOT / "fit.json"), "manifest": read(ROOT / "manifest.json"),
              "prediction_lock_sha256": sha(ROOT / "prediction_lock.json"),
              "fresh_grades_sha256": sha(ROOT / "fresh_grades.json"),
              "scope": "Fresh question holdout from previously used sources; old tests are exploratory regression checks. No test-based selection among sizes or seeds."}
    write(ROOT / "evaluate.json", result); commit(); return result
