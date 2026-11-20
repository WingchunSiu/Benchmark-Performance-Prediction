"""Separate changed question composition from changed outcomes/checker."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze import bootstrap_difference, metrics

ROOT = Path(__file__).resolve().parent


def main():
    p = pd.read_parquet(ROOT / "results/test_predictions.parquet")
    p = p[p.target == "math15"].pivot(index="index", columns="method", values="probability")
    ids = json.loads((ROOT / "live_plan.json").read_text())["indices"]
    rows = {r["index"]: r for r in map(json.loads, (ROOT / "records.jsonl").read_text().splitlines())}
    audit = json.loads((ROOT / "source_full_audit_labels.json").read_text())
    live = {r["index"]: r for r in json.loads((ROOT / "live_grades.json").read_text())}
    cohorts = [
        ("all800_source", list(p.index), [rows[i]["outcomes"]["math15"]["rate"] for i in p.index]),
        ("cohort128_source", ids, [rows[i]["outcomes"]["math15"]["rate"] for i in ids]),
        ("cohort128_regraded_source", ids, [np.mean(audit[str(i)]["math15"]) for i in ids]),
        ("cohort128_fresh", ids, [np.mean(live[i]["labels"]) for i in ids]),
    ]
    result = {}
    for name, indices, rates in cohorts:
        q = np.array(rates)
        result[name] = {"questions": len(indices), "success_rate": float(q.mean())}
        for method in ["tfidf_human", "hidden_generic15", "hidden_math15", "hidden_math7"]:
            result[name][method] = metrics(p.loc[indices, method].to_numpy(), q)["brier"]
        result[name]["own_minus_generic"] = bootstrap_difference(p.loc[indices, "hidden_math15"].to_numpy(), p.loc[indices, "hidden_generic15"].to_numpy(), q)
    (ROOT / "live_cohort_controls.json").write_text(json.dumps(result, indent=2))
    contrasts = [v["own_minus_generic"] for v in result.values()]
    d = np.array([v["difference_a_minus_b"] for v in contrasts])
    low = np.array([v["ci95"][0] for v in contrasts])
    high = np.array([v["ci95"][1] for v in contrasts])
    fig, ax = plt.subplots(figsize=(11, 4.8))
    y = np.arange(4)
    ax.errorbar(d, y, xerr=np.array([d-low, high-d]), fmt="o", color="#218c8d", capsize=4)
    ax.axvline(0, ls="--", color="#777777")
    ax.set_yticks(y, ["800 questions: original outcomes", "128 selected: original outcomes", "Same 128: regraded original outcomes", "Same 128: newly generated outcomes"])
    ax.invert_yaxis()
    ax.set_xlabel("Brier(Math-1.5B features) - Brier(Generic-1.5B features)", labelpad=8)
    ax.set_title("The feature ranking depends on the cohort", fontweight="bold")
    fig.text(.43, .045, "Negative favors Math; positive favors Generic. 95% question-bootstrap intervals.\nAll source-trained predictors held fixed; no tuning on fresh answers.", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.2)
    fig.subplots_adjust(left=.43, right=.98, top=.88, bottom=.25)
    fig.savefig(ROOT / "results/figures/cohort_stability.png", dpi=180)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
