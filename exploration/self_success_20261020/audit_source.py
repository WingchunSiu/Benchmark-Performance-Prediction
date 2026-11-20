"""Post-hoc full source-label audit. Does not alter primary artifacts."""
import importlib.metadata
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from analyze import bootstrap_difference, metrics
from grading import GRADING_POLICY, grade

ROOT = Path(__file__).resolve().parent


def main():
    start = time.monotonic()
    protocol = json.loads((ROOT / "protocol.json").read_text())
    records = [json.loads(l) for l in (ROOT / "records.jsonl").read_text().splitlines()]
    labels, discrepancies, counts = {}, [], Counter()
    for split in protocol["split_sizes"]:
        for target, config in protocol["target_configs"].items():
            source = hf_hub_download(protocol["source_dataset"], f"{config}/{split}-00000-of-00001.parquet", repo_type="dataset", revision=protocol["dataset_revision"])
            source = {r["problem_id"]: r for r in pd.read_parquet(source).to_dict("records")}
            for r in records:
                if r["split"] != split:
                    continue
                original = source[r["problem_id"]]
                ys = []
                for j, s in enumerate(original["generated_solutions"]):
                    y, method, box = grade(s["text"], original["ground_truth"])
                    counts[f"{split}/{target}/samples"] += 1
                    counts[f"{split}/{target}/{method}"] += 1
                    if y is None:
                        y = int(s["score"])
                    ys.append(y)
                    if y != s["score"]:
                        counts[f"{split}/{target}/{int(s['score'])}_to_{y}"] += 1
                        discrepancies.append({"index": r["index"], "split": split, "target": target, "sample": j, "source_label": int(s["score"]), "new_label": y, "method": method, "gold": original["ground_truth"], "boxed": box, "tail": s["text"][-1200:]})
                labels.setdefault(str(r["index"]), {})[target] = ys
            print(split, target, dict(counts), "seconds", round(time.monotonic()-start,1), flush=True)
    (ROOT / "source_full_audit_labels.json").write_text(json.dumps(labels, indent=2))
    (ROOT / "source_full_audit_disagreements.json").write_text(json.dumps(discrepancies, ensure_ascii=False, indent=2))
    predictions = pd.read_parquet(ROOT / "results/test_predictions.parquet")
    output = {"counts": dict(counts), "grader_version": importlib.metadata.version("math-verify"), "grading_policy": GRADING_POLICY, "seconds": time.monotonic()-start, "methods_fixed_predictions": {}, "paired_comparisons": {}, "split_rates": {}}
    for split in protocol["split_sizes"]:
        for target in protocol["target_configs"]:
            rs = [r for r in records if r["split"] == split]
            output["split_rates"][f"{split}/{target}"] = {"source": float(np.mean([np.mean(r["outcomes"][target]["labels"]) for r in rs])), "new": float(np.mean([np.mean(labels[str(r["index"])][target]) for r in rs]))}
    for target in protocol["target_configs"]:
        arrays = {}
        for method, df in predictions[predictions.target == target].groupby("method"):
            if method.startswith("shuffle_"):
                continue
            q = np.array([np.mean(labels[str(i)][target]) for i in df["index"]])
            p = df.probability.to_numpy()
            arrays[method] = p
            output["methods_fixed_predictions"][f"{target}/{method}"] = metrics(p, q)
        own = f"hidden_{target}"
        for baseline in ["tfidf_human", "hidden_math15", "hidden_generic15", "hidden_math7"]:
            if own != baseline:
                output["paired_comparisons"][f"{target}/{own}_minus_{baseline}"] = bootstrap_difference(arrays[own], arrays[baseline], q)
    (ROOT / "source_full_audit_results.json").write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
