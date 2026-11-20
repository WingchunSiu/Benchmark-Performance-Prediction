"""Paired prompt interventions and matched-source domain diagnostics."""
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

ROOT = Path("/runs/cs467-prompt-domain-20261101-v1")
BROAD = Path("/runs/cs467-generalization-eval-20261028-v1")
OLD = Path("/runs/cs467-data-quality-20261028-v1")
CODE = Path("/root/experiment")


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(): return [json.loads(line) for line in (ROOT / "records.jsonl").open()]
def policy(): return read(CODE / "protocol.json")
def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp"); temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n"); temp.replace(path)


def render(stem, choices, variant):
    if choices is None:
        return stem, ("Answer the question." if variant == "wording" else "Solve the problem.") + " Put your final answer in \\boxed{...}."
    numbered = variant == "numbered"
    labels = [str(i+1) if numbered else chr(65+i) for i in range(len(choices))]
    body = stem + "\n" + "\n".join(f"{label}. {text}" for label, text in zip(labels, choices))
    prefix = "Solve the problem." if variant == "wording" else "Answer the question."
    kind = "number" if numbered else "letter"
    return body, prefix + " Put only the option " + kind + " in \\boxed{...}."


def prepare(commit):
    import numpy as np
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    cfg = policy(); ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / "manifest.json").exists(): return read(ROOT / "manifest.json")
    rng = np.random.default_rng(cfg["seed"])
    broad = [json.loads(line) for line in (BROAD / "records.jsonl").open()]
    eligible = set(read(BROAD / "evaluate.json")["eligibility"]["eligible_indices"])
    cases = []
    for panel in ["gsm8k_fresh", "math_familiar", "math_counting"]:
        candidates = [r for r in broad if r["index"] in eligible and r["panel"] == panel]
        for i in rng.choice(len(candidates), 8, replace=False):
            r = candidates[int(i)]
            cases.append({"group": "math_free_response", "stem": r["problem"], "choices": None,
                          "gold": r["gold"], "broad_index": r["index"], "source": r["source"]})
    candidates = [r for r in broad if r["index"] in eligible and r["panel"] == "arc_challenge"]
    for i in rng.choice(len(candidates), 24, replace=False):
        r = candidates[int(i)]; matches = list(re.finditer(r"(?m)^([A-D])\. ", r["problem"]))
        assert len(matches) == 4 and [m.group(1) for m in matches] == list("ABCD")
        choices = [r["problem"][m.end():matches[j+1].start()].rstrip("\n") if j < 3 else r["problem"][m.end():]
                   for j, m in enumerate(matches)]
        cases.append({"group": "arc_science", "stem": r["problem"][:matches[0].start()].rstrip("\n"),
                      "choices": choices, "gold": r["gold"], "broad_index": r["index"], "source": "arc"})
    for group, subjects in [("mmlu_math", cfg["mmlu_math_subjects"]), ("mmlu_science", cfg["mmlu_science_subjects"])]:
        for subject in subjects:
            filename = subject + "/validation-00000-of-00001.parquet"
            path = hf_hub_download("cais/mmlu", filename, repo_type="dataset", revision=cfg["mmlu_revision"], cache_dir=str(ROOT / "source_cache"))
            frame = pd.read_parquet(path)
            assert len(frame) >= 6
            for i in rng.choice(len(frame), 6, replace=False):
                row = frame.iloc[int(i)]
                cases.append({"group": group, "stem": row["question"], "choices": list(row["choices"]),
                              "gold": "\\boxed{" + chr(65+int(row["answer"])) + "}",
                              "source": "mmlu", "subject": subject, "source_row": int(i)})
    assert len(cases) == 96 and len({c["stem"] for c in cases}) == 96
    tokenizer = AutoTokenizer.from_pretrained(cfg["solver"], revision=cfg["revision"])
    selected = []
    for case_id, case in enumerate(cases):
        for variant in (["original", "wording"] if case["choices"] is None else ["original", "wording", "numbered"]):
            body, suffix = render(case["stem"], case["choices"], variant)
            prompt = tokenizer.apply_chat_template([{"role": "user", "content": body + "\n\n" + suffix}],
                                                  tokenize=False, add_generation_prompt=True, enable_thinking=False)
            assert len(tokenizer.encode(prompt, add_special_tokens=False)) <= 2048
            gold = case["gold"]
            if variant == "numbered":
                answer = re.fullmatch(r"\\boxed\{([A-D])\}", gold).group(1)
                gold = "\\boxed{" + str(ord(answer)-64) + "}"
            record = dict(case, index=len(selected), case_id=case_id, variant=variant,
                          problem=body, prompt=prompt, gold=gold, n_samples=4,
                          role="fresh_test", reused=False, level=0,
                          sample_seed=cfg["seed"]+1009*case_id)
            selected.append(record)
            if "broad_index" in case and variant == "original": assert prompt == broad[case["broad_index"]]["prompt"]
    assert len(selected) == 264
    (ROOT / "records.jsonl").write_text("".join(json.dumps(r)+"\n" for r in selected))
    write(ROOT / "protocol.json", cfg)
    result = {"base_questions": len(cases), "prompt_conditions": len(selected), "new_answers": len(selected)*4,
              "groups": dict(Counter(c["group"] for c in cases)), "records_sha256": sha(ROOT / "records.jsonl"),
              "mmlu_revision": cfg["mmlu_revision"], "model": cfg["solver"], "revision": cfg["revision"]}
    write(ROOT / "manifest.json", result); commit(); return result


def extract(commit):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    if (ROOT / "extract.json").exists(): return read(ROOT / "extract.json")
    cfg = policy(); rr = rows(); tokenizer = AutoTokenizer.from_pretrained(cfg["solver"], revision=cfg["revision"])
    tokens = [tokenizer.encode(r["prompt"], add_special_tokens=False) for r in rr]
    model = AutoModel.from_pretrained(cfg["solver"], revision=cfg["revision"], torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    assert len(model.layers) == 36
    features = np.empty((len(rr), 2, 4096), dtype=np.float16); captured = {}
    hooks = []
    for name, module in [(0, model.layers[23]), (1, model.norm)]:
        def hook(mod, args, output, name=name): captured[name] = (output[0] if isinstance(output, tuple) else output)[:, -1].float().cpu().numpy()
        hooks.append(module.register_forward_hook(hook))
    order = sorted(range(len(rr)), key=lambda i: len(tokens[i])); start = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(order), 16):
            ii = order[offset:offset+16]; width = max(len(tokens[i]) for i in ii)
            ids = torch.full((len(ii), width), tokenizer.pad_token_id, device="cuda", dtype=torch.long); mask = torch.zeros_like(ids)
            for j, i in enumerate(ii): ids[j, -len(tokens[i]):] = torch.tensor(tokens[i], device="cuda"); mask[j, -len(tokens[i]):] = 1
            model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1)-1).clamp_min(0), use_cache=False)
            for name in [0, 1]: features[ii, name] = captured[name]
    for hook in hooks: hook.remove()
    assert np.isfinite(features).all(); np.save(ROOT / "features.npy", features)
    result = {"shape": list(features.shape), "seconds": time.monotonic()-start, "sha256": sha(ROOT / "features.npy")}
    write(ROOT / "extract.json", result); commit(); return result


def predict(commit):
    import sys
    sys.path.insert(0, "/root")
    import joblib
    import numpy as np
    from scipy.special import expit
    from predictor.model import SuccessPredictor
    assert not (ROOT / "fresh_grades.json").exists()
    x = np.load(ROOT / "features.npy", mmap_mode="r"); predictions = {}; logits = {}; hashes = {}
    specifications = [("final_logistic", OLD / "fits/all_data_final/model.joblib", 1),
                      ("layer24_logistic", OLD / "fits/all_data/model.joblib", 0),
                      ("lda", Path("/runs/cs467-shrinkage-lda-20261101-v1/selected.npz"), 1)]
    for name, path, column in specifications:
        if name == "final_logistic": assert sha(path) == read("/root/predictor/baseline.json")["source_model_sha256"]
        if name == "layer24_logistic": assert sha(path) == read(BROAD / "prediction_lock.json")["frozen_models"]["all_data"]
        if name == "lda": assert sha(path) == read(path.parent / "prediction_lock.json")["selected_model_sha256"]
        if path.suffix == ".joblib":
            obj = joblib.load(path); model = SuccessPredictor.from_sklearn(obj["transform"], obj["head"])
        else: model = SuccessPredictor.load(path)
        z = np.array(x[:, column], dtype=np.float32); z -= model.mean; z /= model.scale
        logits[name] = z @ model.coef + model.intercept
        predictions[name] = expit(logits[name]); hashes[name] = sha(path)
    calibration_path = Path("/runs/cs467-shrinkage-lda-20261101-v1/probability_audit.json")
    a, b = read(calibration_path)["recipes"]["lda"]
    logits["lda_calibrated"] = a*logits["lda"]+b; predictions["lda_calibrated"] = expit(logits["lda_calibrated"])
    np.savez(ROOT / "predictions.npz", **predictions); np.savez(ROOT / "logits.npz", **logits)
    result = {"head_hashes": hashes, "calibration_sha256": sha(calibration_path), "calibration": [a,b],
              "records_sha256": sha(ROOT / "records.jsonl"), "features_sha256": sha(ROOT / "features.npy"),
              "predictions_sha256": sha(ROOT / "predictions.npz"), "logits_sha256": sha(ROOT / "logits.npz"),
              "no_predictor_training": True, "code_sha256": sha(CODE / "experiment.py")}
    write(ROOT / "prediction_lock.json", result); commit(); return result


def generate(commit):
    from vllm import LLM, SamplingParams
    cfg = policy(); dest = ROOT / "shard_0"; dest.mkdir(exist_ok=True)
    if (dest / "complete.json").exists(): return read(dest / "complete.json")
    assert (ROOT / "prediction_lock.json").exists()
    done = {json.loads(line)["index"] for path in dest.glob("batch_*.jsonl") for line in path.open()}
    pending = [r for r in rows() if r["index"] not in done]
    llm = LLM(model=cfg["solver"], revision=cfg["revision"], tokenizer_revision=cfg["revision"], dtype="bfloat16",
              max_model_len=10240, gpu_memory_utilization=.85, max_num_seqs=48, max_num_batched_tokens=8192,
              enable_chunked_prefill=True, enforce_eager=True, seed=cfg["seed"], generation_config="vllm", enable_prefix_caching=False)
    tokenizer = llm.get_tokenizer(); start = time.monotonic(); total_tokens = 0
    for offset in range(0, len(pending), 48):
        batch = pending[offset:offset+48]
        outputs = llm.generate([{"prompt_token_ids": tokenizer.encode(r["prompt"], add_special_tokens=False)} for r in batch],
                               [SamplingParams(n=4, seed=r["sample_seed"], **cfg["sampling"]) for r in batch], use_tqdm=False)
        results = [{"index": r["index"], "samples": [{"text": s.text, "tokens": len(s.token_ids), "finish_reason": s.finish_reason} for s in out.outputs]} for r, out in zip(batch, outputs)]
        path = dest / f"batch_{batch[0]['index']:05d}.jsonl"; assert not path.exists()
        path.write_text("".join(json.dumps(r)+"\n" for r in results)); total_tokens += sum(s["tokens"] for r in results for s in r["samples"])
        commit(); print(json.dumps({"prompt_conditions_done": len(done)+offset+len(batch), "total": 264}), flush=True)
    result = {"conditions": 264, "answers": 1056, "tokens_this_invocation": total_tokens, "seconds": time.monotonic()-start}
    write(dest / "complete.json", result); commit(); return result


def grade(commit):
    import scale_engine
    scale_engine.ROOT = ROOT
    return scale_engine.grade(commit, fresh=True)


def evaluate(commit):
    import sys
    sys.path.insert(0, "/root")
    import numpy as np
    from predictor.model import score
    rr = rows(); lock = read(ROOT / "prediction_lock.json")
    assert sha(ROOT / "records.jsonl") == lock["records_sha256"]
    assert sha(ROOT / "predictions.npz") == lock["predictions_sha256"]
    assert sha(ROOT / "logits.npz") == lock["logits_sha256"]
    assert sha(ROOT / "features.npy") == lock["features_sha256"]
    gg = {g["index"]: g for g in read(ROOT / "fresh_grades.json")}
    assert len(gg) == len(rr) == 264 and all(g["n"] == 4 for g in gg.values())
    forecasts = np.load(ROOT / "predictions.npz"); logits = np.load(ROOT / "logits.npz")
    groups = sorted({r["group"] for r in rr}); stats = {}; paired = {}
    def summarize(indices, pred, head):
        c, n = [gg[i]["successes"] for i in indices], [gg[i]["n"] for i in indices]
        row = score(c, n, np.clip(pred[indices], .005, .995))
        row["mean_raw_prediction"] = float(np.mean(pred[indices]))
        row["forecast_error"] = row["mean_raw_prediction"]-row["observed"]
        row["mean_logit"] = float(np.mean(logits[head][indices]))
        return row
    for group in groups:
        stats[group] = {}; paired[group] = {}
        variants = sorted({r["variant"] for r in rr if r["group"] == group})
        case_ids = sorted({r["case_id"] for r in rr if r["group"] == group})
        lookup = {(r["case_id"], r["variant"]): r["index"] for r in rr if r["group"] == group}
        for head in forecasts.files:
            stats[group][head] = {}
            for variant in variants:
                indices = [lookup[case, variant] for case in case_ids]
                stats[group][head][variant] = summarize(indices, forecasts[head], head)
            paired[group][head] = {}
            original = [lookup[case, "original"] for case in case_ids]
            for variant in variants:
                if variant == "original": continue
                indices = [lookup[case, variant] for case in case_ids]
                delta_pred = forecasts[head][indices]-forecasts[head][original]
                delta_observed = np.array([gg[i]["successes"]/4 for i in indices])-np.array([gg[i]["successes"]/4 for i in original])
                delta_error = delta_pred-delta_observed
                rng = np.random.default_rng(4671107)
                draw = rng.integers(0, len(indices), size=(2000, len(indices)))
                values = {"predicted_success_change": delta_pred, "observed_success_change": delta_observed,
                          "forecast_error_change": delta_error}
                paired[group][head][variant] = {name: {"mean": float(value.mean()),
                                                       "paired_question_ci95": np.quantile(value[draw].mean(axis=1), [.025,.975]).tolist()}
                                                for name, value in values.items()}
                paired[group][head][variant]["mean_absolute_prediction_change"] = float(np.abs(delta_pred).mean())
    # Same source, same option rendering, same output instruction; only question groups differ.
    domains = {}
    for head in forecasts.files:
        domains[head] = {}
        for variant in ["original", "wording", "numbered"]:
            math = stats["mmlu_math"][head][variant]; science = stats["mmlu_science"][head][variant]
            domains[head][variant] = {"math_forecast_error": math["forecast_error"],
                                      "science_forecast_error": science["forecast_error"],
                                      "science_minus_math_forecast_error": science["forecast_error"]-math["forecast_error"]}
    result = {"manifest": read(ROOT / "manifest.json"), "group_metrics": stats, "paired_changes": paired,
              "same_format_mmlu_domains": domains, "prediction_lock_sha256": sha(ROOT / "prediction_lock.json"),
              "grades_sha256": sha(ROOT / "fresh_grades.json"),
              "interpretation": "Frozen predictors; actual solver success remeasured for every condition. Small exploratory sample. Paired intervals resample base questions; domains are different question sets, not randomized domain assignments."}
    write(ROOT / "evaluate.json", result); commit(); return result
