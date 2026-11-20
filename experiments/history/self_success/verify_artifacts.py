"""Verify saved experiment identity and absence of split/row misalignment."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = json.loads((ROOT / "protocol.json").read_text())
    manifest = json.loads((ROOT / "data_manifest.json").read_text())
    for key, filename in [("protocol", "protocol.json"), ("prompts", "prompts.jsonl"), ("records", "records.jsonl")]:
        assert sha(ROOT / filename) == manifest[key + "_sha256"], key
    rows = [json.loads(l) for l in (ROOT / "records.jsonl").read_text().splitlines()]
    assert [r["index"] for r in rows] == list(range(len(rows)))
    assert len({" ".join(r["problem"].split()) for r in rows}) == len(rows)
    for key, spec in p["feature_models"].items():
        path = ROOT / "features" / f"{key}.npz"
        meta = json.loads(path.with_suffix(".json").read_text())
        assert meta["revision"] == spec["revision"]
        assert meta["prompts_sha256"] == manifest["prompts_sha256"]
        assert sha(path) == meta["feature_sha256"]
        f = np.load(path)
        assert np.array_equal(f["indices"], np.arange(len(rows)))
        for k in ["eoi", "mean", "controls"]:
            assert np.isfinite(f[k]).all(), (key, k)
        assert np.all(f["controls"][:, 0] > 0)
    df = pd.read_parquet(ROOT / "results/test_predictions.parquet")
    test = {r["index"] for r in rows if r["split"] == "test"}
    for (target, method), g in df.groupby(["target", "method"]):
        assert len(g) == len(test) and set(g["index"]) == test
        assert g.probability.between(0, 1).all()
        q = np.array([np.mean(rows[i]["outcomes"][target]["labels"]) for i in g["index"]])
        assert np.allclose(q, g.observed_rate)
    live = ROOT / "live_rollouts.jsonl"
    if live.exists():
        meta = json.loads((ROOT / "live_rollouts_metadata.json").read_text())
        plan = json.loads((ROOT / "live_plan.json").read_text())
        out = [json.loads(l) for l in live.read_text().splitlines()]
        assert sha(live) == meta["sha256"]
        assert [r["index"] for r in out] == plan["indices"]
        assert all(len(r["samples"]) == plan["sampling"]["n"] for r in out)
        assert sum(s["output_tokens"] for r in out for s in r["samples"]) == meta["output_tokens"]
    result = {"checks": "passed", "questions": len(rows), "test_questions": len(test), "feature_models": list(p["feature_models"]), "prediction_rows": len(df), "live_artifacts_checked": live.exists()}
    (ROOT / "integrity_checks.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
