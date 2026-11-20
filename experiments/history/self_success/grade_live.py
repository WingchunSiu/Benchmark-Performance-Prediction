"""Independent local grading of the pinned-policy fresh-rollout check."""
import importlib.metadata
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from analyze import bootstrap_difference, metrics
from grading import GRADING_POLICY, grade

ROOT = Path(__file__).resolve().parent


def main():
    protocol = json.loads((ROOT / "protocol.json").read_text())
    source = hf_hub_download(protocol["source_dataset"], f"{protocol['target_configs']['math15']}/test-00000-of-00001.parquet", repo_type="dataset", revision=protocol["dataset_revision"])
    source_by_id = {r["problem_id"]: r for r in pd.read_parquet(source).to_dict("records")}
    records = {r["index"]: r for r in map(json.loads, (ROOT / "records.jsonl").read_text().splitlines())}
    outputs = [json.loads(l) for l in (ROOT / "live_rollouts.jsonl").read_text().splitlines()]
    graded, counts = [], Counter()
    for r in outputs:
        original = source_by_id[records[r["index"]]["problem_id"]]
        gold = original["ground_truth"]
        ys = []
        sample_grades = []
        for sample in r["samples"]:
            y, grading, box = grade(sample["text"], gold)
            counts["samples"] += 1
            counts["truncated"] += sample["finish_reason"] == "length"
            counts["missing_boxed"] += box is None
            ys.append(y)
            sample_grades.append({"label": y, "method": grading, "boxed": box, "finish_reason": sample["finish_reason"], "output_tokens": sample["output_tokens"]})
        graded.append({"index": r["index"], "problem": original["problem"], "ground_truth": gold, "source_labels": records[r["index"]]["outcomes"]["math15"]["labels"], "source_audited_labels": records[r["index"]]["outcomes"]["math15"]["audited_labels"], "labels": ys, "sample_grades": sample_grades})
    (ROOT / "live_grades.json").write_text(json.dumps(graded, indent=2, ensure_ascii=False))
    usable = [r for r in graded if None not in r["labels"]]
    indices = [r["index"] for r in usable]
    q = np.array([np.mean(r["labels"]) for r in usable])
    predictions = pd.read_parquet(ROOT / "results/test_predictions.parquet")
    predictions = predictions[predictions.target == "math15"]
    methods = {}
    arrays = {}
    for name, df in predictions.groupby("method"):
        if name.startswith("shuffle_"):
            continue
        p = df.set_index("index").loc[indices].probability.to_numpy()
        arrays[name] = p
        methods[name] = metrics(p, q)
    comparisons = {f"own_minus_{name}": bootstrap_difference(arrays["hidden_math15"], arrays[name], q) for name in ["tfidf", "tfidf_human", "hidden_generic15", "hidden_math7"]}
    source_q = np.array([np.mean(r["source_labels"]) for r in usable])
    source_fixed = np.array([np.mean(r["source_audited_labels"]) for r in usable])
    result = {"questions": len(usable), "excluded_unparsed_gold_questions": len(graded) - len(usable), "grading_version": importlib.metadata.version("math-verify"), "counts": dict(counts), "source_rate_on_cohort": float(source_q.mean()), "source_numeric_audited_rate_on_cohort": float(source_fixed.mean()), "fresh_rate": float(q.mean()), "source_fresh_rate_spearman": float(pd.Series(source_q).corr(pd.Series(q), method="spearman")), "methods": methods, "paired_comparisons": comparisons, "scope": "128 length-bounded test questions, four new samples each. No predictor refit or hyperparameter reselection on fresh outcomes. Source vs fresh rates differ in unknown upstream revision/backend and partially in grader, so differences cannot be uniquely attributed to model drift."}
    result["grading_policy"] = GRADING_POLICY
    (ROOT / "live_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
