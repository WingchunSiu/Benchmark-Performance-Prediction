"""Count cached official training questions without new solver calls."""
import json
from pathlib import Path

import modal

LOCAL = Path(__file__).resolve().parent
app = modal.App("cs467-predictor-scale-inventory-20261101")
volume = modal.Volume.from_name("cs467-public-outcomes-20261023")
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "numpy==2.2.6", "pandas==2.2.3", "pyarrow==19.0.1")


@app.function(image=image, cpu=2, memory=4096, timeout=300, volumes={"/runs": volume})
def inventory():
    import re
    import unicodedata
    from collections import Counter
    import numpy as np
    import pandas as pd

    volume.reload()
    source = Path("/runs/cs467-data-quality-20261028-v1")
    read = lambda p: json.loads(Path(p).read_text())
    canon = lambda s: re.sub(r"\s+", "", unicodedata.normalize("NFKC", s)).casefold()
    old = [json.loads(line) for line in (source / "records.jsonl").open()]
    indices = set(np.load(source / "fits/all_data_final/train_indices.npy").tolist())
    retained = {canon(r["problem"]) for r in old if r["index"] in indices}
    excluded = {canon(r["problem"]) for r in old if r["index"] not in indices}
    paths = [Path("/runs/cs467-balanced-math-20261027-v2/records.jsonl"),
             Path("/runs/cs467-generalization-eval-20261028-v1/records.jsonl"),
             Path("/runs/cs467-math-swe-idbd-20261030-v1/records.jsonl")]
    for path in paths:
        if path.exists():
            excluded.update(canon(json.loads(line)["problem"]) for line in path.open())
    excluded -= retained
    topics = ["algebra", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]
    counts, old_counts, rejected = Counter(), Counter(), Counter()
    seen = set()
    for dataset, revision, parts in [
        ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", ["main"]),
        ("EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3", topics)]:
        root = source / "source_cache" / ("datasets--" + dataset.replace("/", "--")) / "snapshots" / revision
        for topic in parts:
            path = root / topic / "train-00000-of-00001.parquet"
            assert path.exists(), str(path)
            for _, row in pd.read_parquet(path).iterrows():
                problem = row["question"] if topic == "main" else row["problem"]
                key = canon(problem)
                if key in seen or key in excluded:
                    rejected["prior_holdout_pilot_or_duplicate"] += 1
                    continue
                seen.add(key)
                if topic == "main":
                    cohort = "gsm8k"
                else:
                    if row["level"] not in ["Level " + str(i) for i in range(1, 6)]:
                        rejected["unrated"] += 1
                        continue
                    cohort = "easy_math" if int(row["level"][-1]) <= 2 else "harder_math"
                counts[cohort] += 1
                if key in retained:
                    old_counts[cohort] += 1
    assert sum(old_counts.values()) == 2396
    return {"eligible_before_reference_parse": dict(counts), "retained": dict(old_counts),
            "total_before_reference_parse": sum(counts.values()), "rejected": dict(rejected),
            "target": 8000, "max_balanced_three_cohort_size": 3 * min(counts.values()),
            "new_solver_answers": 0, "gpu_allocations": 0}


@app.local_entrypoint()
def main():
    result = inventory.remote()
    (LOCAL / "inventory.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
