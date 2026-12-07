"""Inspect selected mistakes from the locked full-budget study on Modal."""

import json
import re
import sys
from pathlib import Path

import modal

HERE = (Path(__file__).resolve().parent if modal.is_local()
        else Path("/root/score_confirmation/joint_training"))
sys.path.insert(0, str(HERE.parent))
import runner

app = modal.App("cs467-final-moe-manual-review")
work = modal.Volume.from_name("cs467-nonagentic-code-20261130")
RUNS = Path("/runs")
JOINT = Path("/work/joint_training")
CODE = Path("/work/nonagentic_code")
OLD = RUNS / "cs467-score-confirmation-20261128-v1"
ARCHIVE = RUNS / "cs467-general-task-prediction-20261119-v1" / "execution"
CONTROL = RUNS / "cs467-moe-selection-control-20261130-v1"
FAMILIES = ("chemistry", "engineering", "math", "cruxeval_output", "mbpp_plus")


@app.function(image=runner.image, volumes={"/runs": runner.data.read_only(), "/work": work.read_only(),
                                           "/cache": runner.cache}, cpu=4, memory=8192, timeout=600)
def collect():
    import hashlib

    import joblib
    import numpy as np
    import torch
    from transformers import AutoTokenizer

    sys.path.insert(0, str(HERE))
    from models import SuccessMoE
    from training import check, read, sha

    def records(path):
        return [json.loads(line) for line in path.open()]

    work.reload()
    manifest = check()
    artifact = read(JOINT / "fit.json")
    assert sha(JOINT / "predictions.npz") == artifact["predictions_sha256"]
    data, source = np.load(JOINT / "inputs.npz"), np.load(OLD / "source_arrays.npz")
    predictions = np.load(JOINT / "predictions.npz")
    split = np.load(OLD / "weights/2183/split.npz")
    choice = read(CONTROL / "select.json")["choices"]["2183"]["logistic"]["nll"]
    knowledge = OLD / "weights/2183"
    scaler = joblib.load(knowledge / "scaler.joblib")
    model = joblib.load(knowledge / f"logistic_{choice['c']}.joblib")
    code_meta = read(CODE / "metadata.json")
    code_dev = [i for i, row in enumerate(code_meta) if row["role"] == "dev"]
    code_query = data["code_query"]
    code_fit = read(CODE / "fit_code.json")
    cp = f"code_heads/pooled_{code_fit['choices']['pooled']['c']}.joblib"
    for path in (cp, "code_heads/scaler.joblib"):
        assert sha(CODE / path) == code_fit["weights_sha256"][path]
    code_scaler = joblib.load(CODE / "code_heads/scaler.joblib")
    code_model = joblib.load(CODE / cp)
    raw, cov = np.load(CODE / "features.npy"), np.load(CODE / "policy.npy")
    code_x = np.c_[code_scaler.transform(raw), cov].astype(np.float32)
    cprob = code_model.predict_proba(code_x)[:, 1]
    assert np.allclose(cprob[code_query], np.load(CODE / "code_predictions.npz")["pooled_logistic"][code_query], atol=1e-10)
    kd = split["dev"]
    assert np.array_equal(data["dev"][:len(kd)], kd)
    z = np.c_[scaler.transform(source["features"][kd]), np.tile([0, 11/13, 0], (len(kd), 1))].astype(np.float32)
    devprob = np.r_[model.predict_proba(z)[:, 1], cprob[code_dev]]

    moe = artifact["choices"]["full__moe__nll"]
    path = f"weights/full__moe__c{moe['config']['id']}__s467__e{moe['epoch']}.pt"
    assert sha(JOINT / path) == artifact["selected_weights_sha256"][path]
    torch.set_num_threads(4)
    m = SuccessMoE(data["x"].shape[1])
    m.load_state_dict(torch.load(JOINT / path, map_location="cpu", weights_only=True))
    m.eval()
    with torch.inference_mode():
        mp = m(torch.from_numpy(data["x"][data["dev"]])).numpy()
        q = m(torch.from_numpy(data["qx"])).numpy()
    assert np.allclose(q, predictions["full__moe__nll__s467"], atol=2e-5, rtol=0)

    dv = data["dev"]
    dg, dy = data["groups"][dv], data["y"][dv]
    examples = []
    devcases = []
    for group in FAMILIES:
        ii = np.flatnonzero((dg == group) & (dy == 0))
        devcases.append((ii[np.argmax(devprob[ii])], "highest predicted pass among dev failures"))
    for groups in (FAMILIES[:3], FAMILIES[3:]):
        ii = np.flatnonzero(np.isin(dg, groups) & (dy == 1))
        devcases.append((ii[np.argmin(devprob[ii])], "lowest predicted pass among dev passes"))

    endpoint = ARCHIVE / "answer_state_v1"
    endpoint_manifest = read(endpoint / "prepare.json")
    assert sha(endpoint / "inputs.jsonl") == endpoint_manifest["artifacts_sha256"]["inputs.jsonl"]
    saved = {r["index"]: r for r in records(endpoint / "inputs.jsonl") if r["role"] == "dev"}
    knowledge_rows = records(ARCHIVE / "records.jsonl")
    info_rows = records(RUNS / "cs467-information-channels-20261113-v1" / "records.jsonl")
    assert sha(CODE / "answers.jsonl") == read(CODE / "generate.json")["answers_sha256"]
    code_answers = records(CODE / "answers.jsonl")
    code_data = {f: records(CODE / f"{f}.jsonl") for f in FAMILIES[3:]}
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                                       local_files_only=True)

    for j, reason in devcases:
        group, p, y = str(dg[j]), float(devprob[j]), int(dy[j])
        summary = {"panel": "source_dev", "group": group, "reason": reason, "retained_lr": p,
                   "trained_moe_467": float(mp[j]), "official_pass": y}
        if j < len(kd):
            index = int(source["original_indices"][kd[j]])
            r = knowledge_rows[index]
            info = info_rows[r["source_index"]]["official"]
            assert r["index"] == index and saved[index]["task_id"] == r["payload"]["task"]["id"]
            answer = tok.decode(saved[index]["response_tokens"], clean_up_tokenization_spaces=False)
            assert hashlib.sha256(answer.encode()).hexdigest() == saved[index]["response_sha256"]
            summary["id"] = f"knowledge-record-{index}"
            question = {k: info[k] for k in ("question", "options", "answer", "answer_index") if k in info}
        else:
            index = code_dev[j - len(kd)]
            metadata = code_meta[index]
            assert metadata["role"] == "dev" and code_answers[index]["index"] == index
            summary["id"] = metadata["native_id"]
            d = code_data[group][metadata["original_index"]]
            question = {k: d[k] for k in ("prompt", "code", "input", "output", "test_list") if k in d}
            answer = code_answers[index]["text"]
        examples.append({**summary, "question": question, "answer_excerpt": answer[-1750:]})

    meta = read(OLD / "query_metadata.json")
    gpqa_gen = read(OLD / "generate_gpqa.json")
    assert sha(OLD / "gpqa_answers.json") == gpqa_gen["answers_sha256"]
    assert sha(OLD / "outcomes.npz") == manifest["parent_input_hashes"]["old_outcomes"]["sha256"]
    gpqa = {r["index"]: r for r in read(OLD / "gpqa_questions.json")}
    gpqa_answers = {r["index"]: r for r in read(OLD / "gpqa_answers.json")}
    observed = np.load(OLD / "outcomes.npz")["y"]
    lr = np.load(CONTROL / "old637_predictions.npz")["2183__logistic_nll__s467"]
    gpqa_rows = [i for i, row in enumerate(meta) if row["suite"] == "gpqa_diamond"]
    assert gpqa.keys() == gpqa_answers.keys() == set(range(len(gpqa_rows)))
    assert np.array_equal(observed[gpqa_rows], [gpqa_answers[j]["score"] for j in range(len(gpqa_rows))])
    failures = [(i, j) for j, i in enumerate(gpqa_rows) if observed[i] == 0]
    for i, j in sorted(failures, key=lambda row: (-float(q[row[0]] - lr[row[0]]), row[0]))[:2]:
        question = gpqa[j]["messages"][0]["content"]
        match = re.search(r"(?s)(.*?)(?:\n\nAnswer:.*)$", question)
        examples.append({"panel": "gpqa_diamond", "group": meta[i]["group"], "id": gpqa[j]["record_id"],
                         "reason": "largest trained-MoE overestimate relative to retained LR among failures",
                         "retained_lr": float(lr[i]), "trained_moe_467": float(q[i]), "official_pass": int(observed[i]),
                         "question": (match[1] if match else question)[-1800:], "official_option": gpqa[j]["correct"],
                         "answer_excerpt": gpqa_answers[j]["text"][-1900:]})

    return {"protocol_sha256": sha(HERE / "error_review_protocol.json"), "script_sha256": sha(HERE / "error_review.py"),
            "training_manifest_sha256": sha(JOINT / "prepare.json"), "trained_moe": moe, "seed": 467,
            "examples": examples, "new_fits": 0, "new_solver_answers": 0, "new_official_labels": 0}


@app.local_entrypoint()
def main(show_examples: bool = False):
    results = collect.remote()
    summaries = [{k: v for k, v in row.items() if k not in ("question", "answer_excerpt", "official_option")}
                 for row in results["examples"]]
    aggregate = {**results, "examples": summaries}
    (HERE / "error_review.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    if show_examples:
        for row in results["examples"]:
            print(json.dumps(row, ensure_ascii=False))
