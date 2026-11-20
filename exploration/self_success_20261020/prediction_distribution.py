"""Descriptive checks requested after the pilot; no fitting or selection."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def describe(p, q, samples):
    p, q = np.asarray(p), np.asarray(q)
    yes = p >= .5
    tp = np.sum(q[yes]) * samples
    fp = np.sum(1-q[yes]) * samples
    tn = np.sum(1-q[~yes]) * samples
    fn = np.sum(q[~yes]) * samples
    bins = []
    for lo, hi in [(0,.2),(.2,.5),(.5,.8),(.8,.95),(.95,1.000001)]:
        mask = (p >= lo) & (p < hi)
        bins.append({"probability_range": [lo,min(hi,1)], "questions": int(mask.sum()), "mean_prediction": float(p[mask].mean()) if mask.any() else None, "actual_rollout_success": float(q[mask].mean()) if mask.any() else None})
    count = max(1, len(q)//5)
    order = np.argsort(p)
    return {"questions": len(q), "samples_per_question": samples, "actual_rollout_success": float(q.mean()), "correct_rollouts": round(float(q.sum()*samples)), "total_rollouts": len(q)*samples, "question_outcomes": {"all_samples_failed": int((q==0).sum()), "mixed": int(((q>0)&(q<1)).sum()), "all_samples_passed": int((q==1).sum())}, "mean_prediction": float(p.mean()), "prediction_quantiles": {str(x):float(np.quantile(p,x)) for x in [0,.1,.25,.5,.75,.9,1]}, "predicted_success_at_0.5_questions": int(yes.sum()), "predicted_success_at_0.5_fraction": float(yes.mean()), "rollout_classification_accuracy_at_0.5": float((tp+tn)/(len(q)*samples)), "always_predict_success_accuracy": float(q.mean()), "failure_recall_at_0.5": float(tn/(tn+fp)), "failure_precision_at_0.5": float(tn/(tn+fn)) if tn+fn else None, "confusion_rollouts_at_0.5": {"predicted_success_actual_success":round(float(tp)), "predicted_success_actual_failure":round(float(fp)), "predicted_failure_actual_failure":round(float(tn)), "predicted_failure_actual_success":round(float(fn))}, "lowest_20pct": {"questions":count,"mean_prediction":float(p[order[:count]].mean()),"actual_success":float(q[order[:count]].mean())}, "highest_20pct": {"questions":count,"mean_prediction":float(p[order[-count:]].mean()),"actual_success":float(q[order[-count:]].mean())}, "probability_bins": bins}


def main():
    df = pd.read_parquet(ROOT / "results/test_predictions.parquet")
    output = {}
    for target in ["math15", "math7"]:
        r = df[(df.target==target) & (df.method==f"hidden_{target}")]
        output[f"source800_{target}_own"] = describe(r.probability, r.observed_rate, 5)
    live = json.loads((ROOT / "live_grades.json").read_text())
    indices = [r["index"] for r in live]
    q = np.array([np.mean(r["labels"]) for r in live])
    for method in ["hidden_math15", "hidden_generic15"]:
        r = df[(df.target=="math15") & (df.method==method)].set_index("index").loc[indices]
        output[f"fresh128_{method}"] = describe(r.probability, q, 4)
    (ROOT / "prediction_distribution.json").write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
