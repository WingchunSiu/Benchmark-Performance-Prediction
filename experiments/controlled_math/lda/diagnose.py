"""Post-fit diagnostics; no training, parameter selection, or prediction changes."""
import hashlib
import json
from pathlib import Path

import modal

LOCAL = Path(__file__).resolve().parent
app = modal.App("cs467-shrinkage-lda-diagnostics-20261101")
volume = modal.Volume.from_name("cs467-public-outcomes-20261023")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy==2.2.6", "scipy==1.15.2", "scikit-learn==1.6.1")
         .env({"OPENBLAS_NUM_THREADS": "6", "OMP_NUM_THREADS": "6"}))
if modal.is_local():
    image = image.add_local_dir(LOCAL.parents[2] / "predictor", "/root/predictor",
                                ignore=["__pycache__", "*.log"])


@app.function(image=image, cpu=6, memory=4096, timeout=600, volumes={"/runs": volume})
def diagnose():
    import sys
    sys.path.insert(0, "/root")
    import numpy as np
    from scipy.special import expit
    from sklearn.metrics import roc_auc_score
    from predictor.model import SuccessPredictor

    volume.reload()
    output = Path("/runs/cs467-shrinkage-lda-20261101-v1")
    source = Path("/runs/cs467-data-quality-20261028-v1")
    broader = Path("/runs/cs467-generalization-eval-20261028-v1")
    read = lambda p: json.loads(Path(p).read_text())
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    lock = read(output / "prediction_lock.json")
    for filename, key in [("selected.npz", "selected_model_sha256"),
                          ("baseline.npz", "baseline_export_sha256"),
                          ("predictions.npz", "predictions_sha256")]:
        assert sha(output / filename) == lock[key]
    models = {"baseline": SuccessPredictor.load(output / "baseline.npz"),
              "candidate": SuccessPredictor.load(output / "selected.npz")}
    assert np.array_equal(models["baseline"].mean, models["candidate"].mean)
    assert np.array_equal(models["baseline"].scale, models["candidate"].scale)
    quantiles = [0, .05, .25, .5, .75, .95, 1]

    def summarize(logits, c, n):
        y = np.asarray(c) / np.asarray(n)
        p = expit(logits)
        return {"questions": len(p), "mean_raw_probability": float(p.mean()),
                "observed": float(y.mean()), "quantile_levels": quantiles,
                "logit_quantiles": np.quantile(logits, quantiles).tolist(),
                "fraction_below_0p005": float(np.mean(p < .005)),
                "fraction_above_0p995": float(np.mean(p > .995)),
                "raw_logit_outcome_auroc": float(roc_auc_score(
                    np.r_[np.ones(len(y)), np.zeros(len(y))], np.r_[logits, logits],
                    sample_weight=np.r_[y, 1 - y]))}

    result = {"purpose": "Post-fit error diagnosis only; no model or selection changes.",
              "models": {name: {"standardized_coef_l2_norm": float(np.linalg.norm(model.coef)),
                                  "intercept": model.intercept}
                         for name, model in models.items()},
              "prediction_lock_sha256": sha(output / "prediction_lock.json"),
              "scaler_matches_baseline_exactly": True,
              "ranking_note": "AUROC uses raw logits, avoiding ties introduced by scoring bounds. NLL and Brier remain bounded as specified."}
    comparison = read(output / "comparison.json")
    saved = np.load(output / "predictions.npz")
    for directory, broad in [(source, False), (broader, True)]:
        records = [json.loads(line) for line in (directory / "records.jsonl").open()]
        grades = {g["index"]: g for g in read(directory / "grades.json")}
        x = np.array(np.load(directory / "features.npy", mmap_mode="r")[:, 1],
                     dtype=np.float32, copy=True)
        x -= models["baseline"].mean
        x /= models["baseline"].scale
        logits = {name: x @ model.coef + model.intercept for name, model in models.items()}
        for name in models:
            key = ("broader" if broad else "source")
            key = "baseline_" + key if name == "baseline" else key
            assert np.array_equal(np.clip(expit(logits[name]), .005, .995), saved[key])
        if broad:
            keep = read(directory / "evaluate.json")["eligibility"]["eligible_indices"]
            cohorts = {"broader_all": keep}
            cohorts.update({"panel/" + g: [i for i in keep if records[i]["panel"] == g]
                            for g in sorted({records[i]["panel"] for i in keep})})
            split, group_key = "broader_test", "panel"
        else:
            cohorts = {"train": np.load(source / "fits/all_data_final/train_indices.npy").tolist(),
                       "development": [r["index"] for r in records if r["role"].startswith("dev")],
                       "first_test": [r["index"] for r in records if r["role"].startswith("test")]}
            split, group_key = "first_test", "group"
            first = cohorts["first_test"]
            cohorts.update({"first_panel/" + g: [i for i in first if records[i]["group"] == g]
                            for g in sorted({records[i]["group"] for i in first})})
        for cohort, indices in cohorts.items():
            c = [grades[i]["successes"] for i in indices]
            n = [grades[i]["n"] for i in indices]
            result[cohort] = {name: summarize(values[indices], c, n)
                              for name, values in logits.items()}
            if cohort.startswith(("panel/", "first_panel/")):
                group = records[indices[0]][group_key]
                for name in models:
                    row = comparison[split][name]["groups"][group]
                    row["clipped_probability_outcome_auroc"] = row.get(
                        "clipped_probability_outcome_auroc", row["outcome_auroc"])
                    row["outcome_auroc"] = result[cohort][name]["raw_logit_outcome_auroc"]
    initial = output / "comparison_initial.json"
    if not initial.exists():
        initial.write_text((output / "comparison.json").read_text())
    comparison["ranking_note"] = result["ranking_note"]
    comparison["post_fit_diagnostics"] = "diagnostics.json"
    for filename, value in [("diagnostics.json", result), ("comparison.json", comparison)]:
        (output / filename).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    volume.commit()
    return {"diagnostics": result, "comparison": comparison}


@app.local_entrypoint()
def main():
    result = diagnose.remote()
    initial = LOCAL / "comparison_initial.json"
    if not initial.exists():
        initial.write_text((LOCAL / "comparison.json").read_text())
    for key in ("diagnostics", "comparison"):
        (LOCAL / (key + ".json")).write_text(json.dumps(result[key], indent=2) + "\n")
    print(json.dumps({"models": result["diagnostics"]["models"],
                      "development": result["diagnostics"]["development"]}, indent=2))
