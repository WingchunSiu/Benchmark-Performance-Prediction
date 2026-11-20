"""Select new-policy experiment prompts without using source outcome scores."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "self_success_20261020"


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main():
    p = json.loads((ROOT / "protocol.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(p["teacher"]["id"], revision=p["teacher"]["revision"])
    old = [json.loads(l) for l in (OLD / "records.jsonl").read_text().splitlines()]
    excluded_test = {norm(r["problem"]) for r in old if r["split"] == "test"}
    metadata = {}
    for split in ["train", "test"]:
        path = hf_hub_download(p["metadata_dataset"], f"data/{split}-00000-of-00001.parquet", repo_type="dataset", revision=p["metadata_revision"])
        for r in pd.read_parquet(path).to_dict("records"):
            metadata[norm(r["problem"])] = {k:r[k] for k in ["level", "type"]}
    rng = np.random.default_rng(p["seed"])
    records, prompts, seen = [], [], set()
    eligibility = {}
    config = "Qwen--Qwen2.5-Math-1.5B-Instruct"
    for split, spec in p["splits"].items():
        path = hf_hub_download(p["dataset"], f"{config}/{split}-00000-of-00001.parquet", repo_type="dataset", revision=p["dataset_revision"])
        frame = pd.read_parquet(path, columns=["problem_id", "problem", "formatted_prompt", "ground_truth"])
        candidates = []
        for r in frame.to_dict("records"):
            identity = norm(r["problem"])
            if identity in seen or (split == "test" and identity in excluded_test):
                continue
            tokens = len(tokenizer.encode(r["formatted_prompt"], add_special_tokens=False))
            if tokens <= 512:
                candidates.append((r, tokens))
        eligibility[split] = len(candidates)
        for j in sorted(rng.choice(len(candidates), spec["questions"], replace=False)):
            r, tokens = candidates[int(j)]
            identity = norm(r["problem"])
            assert identity not in seen
            seen.add(identity)
            i = len(records)
            records.append({"index":i,"split":split,"problem_id":r["problem_id"],"problem":r["problem"],"gold":r["ground_truth"],"input_tokens":tokens, **metadata[identity]})
            prompts.append({"index":i,"split":split,"prompt":r["formatted_prompt"],"input_tokens":tokens,"samples":spec["samples"]})
    for name, rows in [("records.jsonl",records),("prompts.jsonl",prompts)]:
        (ROOT / name).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    manifest = {"eligible_pool":eligibility,"questions":len(records),"previous_test_questions_excluded":len(excluded_test),"source_outcomes_used":False,"sha256":{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ["protocol.json","records.jsonl","prompts.jsonl"]}}
    (ROOT / "manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))


if __name__ == "__main__":
    main()
