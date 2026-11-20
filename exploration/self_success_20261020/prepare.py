"""Download pinned public data and construct deterministic question-level splits."""
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent


def boxed(text):
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    start += 7
    depth = 1
    for j in range(start, len(text)):
        depth += (text[j] == "{") - (text[j] == "}")
        if depth == 0:
            return text[start:j]
    return None


def number(s):
    if s is None:
        return None
    s = s.strip().replace("\\,", "").replace("\\!", "").replace(" ", "")
    s = s.replace("\\left", "").replace("\\right", "").replace("$", "")
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", s):
        return Fraction(s)
    m = re.fullmatch(r"([+-]?)\\(?:d?frac|tfrac)\{([+-]?\d+)\}\{([+-]?\d+)\}", s)
    if m and int(m[3]):
        return (-1 if m[1] == "-" else 1) * Fraction(int(m[2]), int(m[3]))
    if re.fullmatch(r"[+-]?\d+/[+-]?\d+", s):
        a, b = s.split("/")
        return Fraction(int(a), int(b)) if int(b) else None
    return None


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main():
    protocol = json.loads((ROOT / "protocol.json").read_text())
    metadata = {}
    for split in ["train", "test"]:
        p = hf_hub_download(protocol["metadata_dataset"], f"data/{split}-00000-of-00001.parquet", repo_type="dataset", revision=protocol["metadata_revision"])
        for row in pd.read_parquet(p).to_dict("records"):
            metadata[norm(row["problem"])] = {k: row[k] for k in ["level", "type"]}
    rng = np.random.default_rng(protocol["seed"])
    records, prompts, discrepancies = [], [], []
    stats = {}
    seen = set()
    for split, count in protocol["split_sizes"].items():
        frames = {}
        for key, config in protocol["target_configs"].items():
            p = hf_hub_download(protocol["source_dataset"], f"{config}/{split}-00000-of-00001.parquet", repo_type="dataset", revision=protocol["dataset_revision"])
            frames[key] = {r["problem_id"]: r for r in pd.read_parquet(p).to_dict("records")}
        common = sorted(set.intersection(*(set(f) for f in frames.values())))
        ids = [common[j] for j in sorted(rng.choice(len(common), count, replace=False))]
        stats[split] = {"common_pool": len(common), "selected": len(ids)}
        for pid in ids:
            source = frames["math15"][pid]
            problem = source["problem"]
            identity = norm(problem)
            if identity in seen:
                raise ValueError("Duplicate normalized question across or within splits")
            seen.add(identity)
            row = {"index": len(records), "problem_id": pid, "split": split, "problem": problem, **metadata.get(identity, {"level": "Unknown", "type": "Unknown"}), "outcomes": {}}
            for key, frame in frames.items():
                r = frame[pid]
                assert norm(r["problem"]) == identity
                assert r["formatted_prompt"] == source["formatted_prompt"], "Target prompt mismatch"
                ys, corrected = [], []
                for j, solution in enumerate(r["generated_solutions"]):
                    y = int(solution["score"])
                    assert solution["score"] in [0, 1]
                    pred, gold = number(boxed(solution["text"])), number(r["ground_truth"])
                    fixed = int(pred == gold) if pred is not None and gold is not None else y
                    ys.append(y)
                    corrected.append(fixed)
                    if fixed != y:
                        discrepancies.append({"index": row["index"], "split": split, "target": key, "sample": j, "original": y, "audited": fixed, "gold": r["ground_truth"], "boxed": boxed(solution["text"]), "tail": solution["text"][-1000:]})
                row["outcomes"][key] = {"labels": ys, "audited_labels": corrected, "rate": float(np.mean(ys)), "source_success_rate": float(r["success_rate"]), "temperature": r["temperature"], "max_len": int(r["max_len"]), "samples": len(ys), "model_name": r["model_name"]}
            records.append(row)
            prompts.append({"index": row["index"], "split": split, "prompt": source["formatted_prompt"]})
    for filename, data in [("records.jsonl", records), ("prompts.jsonl", prompts)]:
        with (ROOT / filename).open("w") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {"protocol_sha256": hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest(), "prompts_sha256": hashlib.sha256((ROOT / "prompts.jsonl").read_bytes()).hexdigest(), "records_sha256": hashlib.sha256((ROOT / "records.jsonl").read_bytes()).hexdigest(), "splits": stats, "missing_metadata": sum(r["level"] == "Unknown" for r in records), "upstream_success_rate_disagreements": {k: sum(abs(r["outcomes"][k]["rate"] - r["outcomes"][k]["source_success_rate"]) > 1e-7 for r in records) for k in protocol["target_configs"]}, "numeric_label_disagreements": len(discrepancies)}
    (ROOT / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    (ROOT / "numeric_label_audit.json").write_text(json.dumps(discrepancies, ensure_ascii=False, indent=2))
    print(json.dumps(manifest, indent=2))
    for split in stats:
        for key in protocol["target_configs"]:
            a = [r["outcomes"][key]["rate"] for r in records if r["split"] == split]
            print(split, key, "mean", round(float(np.mean(a)), 4), "all_fail", a.count(0.0), "mixed", sum(0 < x < 1 for x in a))


if __name__ == "__main__":
    main()
