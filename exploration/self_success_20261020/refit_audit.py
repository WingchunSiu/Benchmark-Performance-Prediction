"""Post-hoc label sensitivity with every selected feature/setting held fixed."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from analyze import bootstrap_difference, fit_soft, metrics

ROOT = Path(__file__).resolve().parent


def main():
    rows = [json.loads(l) for l in (ROOT / "records.jsonl").read_text().splitlines()]
    labels = json.loads((ROOT / "source_full_audit_labels.json").read_text())
    primary = json.loads((ROOT / "results/metrics.json").read_text())
    train = np.array([r["split"] == "train" for r in rows])
    test = np.array([r["split"] == "test" for r in rows])
    texts = [r["problem"] for r in rows]
    categories = np.array([[r["level"], r["type"]] for r in rows])
    result, predictions = {}, []
    for target in ["math15", "math7"]:
        q = np.array([np.mean(labels[str(r["index"])][target]) for r in rows])
        arrays = {}
        for method in ["tfidf_human", "hidden_generic15", "hidden_math15", "hidden_math7"]:
            model = joblib.load(ROOT / "results/models" / f"{target}_{method}.joblib")
            if method == "tfidf_human":
                vectorizers, encoder = model["transformer"]
                X = sparse.hstack([v.transform(texts) for v in vectorizers] + [encoder.transform(categories)]).tocsr()
            else:
                key = model["details"]["feature_model"]
                features = np.load(ROOT / "features" / f"{key}.npz")
                j = list(features["layers"]).index(model["details"]["layer"])
                raw = features[model["details"]["pooling"]][:, j].astype(np.float32)
                X = model["transformer"].transform(raw).astype(np.float64)
                del features, raw
            clf = fit_soft(X[train], q[train], primary[target][method]["C"])
            p = clf.predict_proba(X[test])[:, 1]
            arrays[method] = p
            result[f"{target}/{method}"] = metrics(p, q[test])
            for idx, prob, rate in zip(np.where(test)[0], p, q[test]):
                predictions.append({"index": int(idx), "target": target, "method": method, "probability": prob, "audited_rate": rate})
        own = f"hidden_{target}"
        for baseline in arrays:
            if baseline != own:
                result[f"{target}/{own}_minus_{baseline}"] = bootstrap_difference(arrays[own], arrays[baseline], q[test])
    pd.DataFrame(predictions).to_parquet(ROOT / "results/audit_refit_predictions.parquet", index=False)
    (ROOT / "source_full_audit_refit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
