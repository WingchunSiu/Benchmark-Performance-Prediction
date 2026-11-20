"""Independent LDA algebra, effective complexity, and dev-only calibration audit."""
import hashlib
import json
from pathlib import Path

import modal

LOCAL = Path(__file__).resolve().parent if modal.is_local() else Path("/root")
app = modal.App("cs467-lda-probability-audit-20261101")
volume = modal.Volume.from_name("cs467-public-outcomes-20261023")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy==2.2.6", "scipy==1.15.2", "scikit-learn==1.6.1", "joblib==1.4.2")
         .env({"OMP_NUM_THREADS": "6", "OPENBLAS_NUM_THREADS": "6", "MKL_NUM_THREADS": "6"}))
if modal.is_local():
    image = image.add_local_dir(LOCAL.parents[1] / "predictor", "/root/predictor",
                                ignore=["__pycache__", "*.log"])


@app.function(image=image, cpu=6, memory=12288, timeout=1800, volumes={"/runs": volume})
def inspect_probability():
    import sys
    sys.path.insert(0, "/root")
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve, eigvalsh
    from scipy.optimize import minimize
    from scipy.special import expit
    from sklearn.model_selection import StratifiedKFold
    from predictor.model import SuccessPredictor, score

    volume.reload()
    read = lambda p: json.loads(Path(p).read_text())
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    output = Path("/runs/cs467-shrinkage-lda-20261101-v1")
    source = Path("/runs/cs467-data-quality-20261028-v1")
    regression = Path("/runs/cs467-generalization-eval-20261028-v1")
    lock = read(output / "prediction_lock.json")
    for path, key in [(source / "features.npy", "source_features_sha256"),
                      (source / "grades.json", "source_grades_sha256"),
                      (output / "selected.npz", "selected_model_sha256"),
                      (output / "baseline.npz", "baseline_export_sha256")]:
        assert sha(path) == lock[key]
    records = [json.loads(line) for line in (source / "records.jsonl").open()]
    grades = {g["index"]: g for g in read(source / "grades.json")}
    train = np.load(source / "fits/all_data_final/train_indices.npy")
    dev = np.array([r["index"] for r in records if r["role"].startswith("dev")])
    models = {"baseline": SuccessPredictor.load(output / "baseline.npz"),
              "lda": SuccessPredictor.load(output / "selected.npz")}
    x = np.array(np.load(source / "features.npy", mmap_mode="r")[:, 1], dtype=np.float32)
    x -= models["baseline"].mean
    x /= models["baseline"].scale
    z = x[train].astype(np.float64)
    y = np.array([grades[int(i)]["successes"] / grades[int(i)]["n"] for i in train])
    prior = y.mean()
    mu1, mu0 = y @ z / y.sum(), (1 - y) @ z / (1 - y).sum()
    # Independent construction: explicitly sum the two weighted residual scatters.
    a, b = z - mu1, z - mu0
    covariance = (a.T @ (a * y[:, None]) + b.T @ (b * (1 - y)[:, None])) / len(z)
    alpha = lock["selected_alpha"]
    covariance *= 1 - alpha
    covariance.flat[::covariance.shape[0] + 1] += alpha * (
        np.trace(covariance) / ((1 - alpha) * covariance.shape[0]))
    factor = cho_factor(covariance, lower=True, check_finite=False)
    reference_coef = cho_solve(factor, mu1 - mu0, check_finite=False)
    reference_intercept = float(np.log(prior / (1 - prior)) - .5 * (mu1 + mu0) @ reference_coef)
    probe = x[dev[:40]].astype(np.float64)
    stored_logit = probe @ models["lda"].coef + models["lda"].intercept
    q1, q0 = probe - mu1, probe - mu0
    distance1 = np.einsum("ij,ij->i", q1, cho_solve(factor, q1.T, check_finite=False).T)
    distance0 = np.einsum("ij,ij->i", q0, cho_solve(factor, q0.T, check_finite=False).T)
    density_logit = np.log(prior / (1 - prior)) - .5 * (distance1 - distance0)
    coef_error = float(np.max(np.abs(reference_coef - models["lda"].coef)))
    logit_error = float(np.max(np.abs(stored_logit - density_logit)))
    assert coef_error < 1e-8 and logit_error < 1e-7
    del covariance, factor, a, b

    # Local effective degrees of freedom of the penalized logistic fit,
    # accounting for its unpenalized intercept. This is a curvature diagnostic.
    p = expit(z @ models["baseline"].coef + models["baseline"].intercept)
    variance = p * (1 - p)
    weighted_mean = variance @ z / variance.sum()
    design = (z - weighted_mean) * np.sqrt(variance[:, None])
    fisher_values = np.maximum(eigvalsh(design @ design.T, check_finite=False), 0)
    penalty = 1 / .001  # sklearn's equal-question sum-NLL convention.
    effective_df = float(1 + np.sum(fisher_values / (fisher_values + penalty)))
    gradient = z.T @ (p - y) + penalty * models["baseline"].coef

    strata = np.array(["geometry" if records[i]["role"] == "dev_ood"
                       else records[i]["group"] for i in dev])
    unique = sorted(set(strata) - {"geometry"})
    weights = np.array([(.5 if g == "geometry" else .5 / len(unique)) / np.sum(strata == g)
                        for g in strata])
    assert len(unique) == 6 and abs(weights.sum() - 1) < 1e-12
    dy = np.array([grades[int(i)]["successes"] / grades[int(i)]["n"] for i in dev])
    all_logits = {name: x @ model.coef + model.intercept for name, model in models.items()}

    def fit_affine(s, target, weight):
        matrix = np.column_stack([s, np.ones(len(s))])
        weight = weight / weight.sum()
        def objective(params):
            t = matrix @ params
            loss = np.sum(weight * (np.logaddexp(0, t) - target * t))
            gradient = matrix.T @ (weight * (expit(t) - target))
            return float(loss), gradient
        fit = minimize(objective, [1., 0.], jac=True, method="L-BFGS-B",
                       bounds=[(1e-6, 100), (-50, 50)],
                       options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 2000})
        assert fit.success, fit.message
        return fit.x

    def dev_loss(logits):
        pred = np.clip(expit(logits), 1e-7, 1 - 1e-7)
        return float(np.sum(weights * (-dy * np.log(pred) - (1 - dy) * np.log1p(-pred))))

    calibration, recipes = {}, {}
    for name, logits in all_logits.items():
        s = logits[dev]
        out_of_fold = np.empty(len(dev))
        for fit_ix, val_ix in StratifiedKFold(5, shuffle=True, random_state=4671102).split(s, strata):
            params = fit_affine(s[fit_ix], dy[fit_ix], weights[fit_ix])
            out_of_fold[val_ix] = s[val_ix] * params[0] + params[1]
        params = fit_affine(s, dy, weights)
        recipes[name] = params.tolist()
        calibration[name] = {"raw_development_nll": dev_loss(s),
                             "cross_fitted_development_nll": dev_loss(out_of_fold),
                             "all_dev_fit_nll": dev_loss(s * params[0] + params[1]),
                             "slope": float(params[0]), "intercept": float(params[1])}
    audit = {"independent_check": {"max_coef_error": coef_error,
                                   "max_density_logit_error": logit_error,
                                   "success_prior": float(prior),
                                   "conclusion": "Stored LDA agrees with an independent Cholesky solve and Gaussian density ratio."},
             "baseline_complexity": {"nominal_parameters": 4097, "training_questions": len(train),
                                     "local_effective_df_including_intercept": effective_df,
                                     "sum_loss_l2_coefficient": penalty,
                                     "penalized_gradient_max_abs": float(np.max(np.abs(gradient))),
                                     "interpretation": "Local curvature diagnostic, not a count of trained parameters or a generalization guarantee."},
             "calibration": calibration,
             "selection_note": "Both frozen heads receive identical dev-only affine calibration. OOF calibration conditions on the previously dev-selected heads; diagnostic, not unbiased nested model selection.",
             "recipes": recipes, "original_prediction_lock_sha256": sha(output / "prediction_lock.json")}
    (output / "affine_calibration_lock.json").write_text(json.dumps(audit, indent=2) + "\n")
    # Parameters are now fixed. Read historical test outcomes only for scoring.
    rr = [json.loads(line) for line in (regression / "records.jsonl").open()]
    keep = np.array(read(regression / "evaluate.json")["eligibility"]["eligible_indices"])
    rg = {g["index"]: g for g in read(regression / "grades.json")}
    rx = np.array(np.load(regression / "features.npy", mmap_mode="r")[:, 1], dtype=np.float32)
    rx -= models["baseline"].mean
    rx /= models["baseline"].scale
    groups = np.array([rr[i]["panel"] for i in keep])
    c, n = [rg[i]["successes"] for i in keep], [rg[i]["n"] for i in keep]
    scored = {}
    predictions = {}
    for name, model in models.items():
        s = rx @ model.coef + model.intercept
        slope, intercept = recipes[name]
        for suffix, t in [("raw", s), ("dev_calibrated", slope * s + intercept)]:
            pred = np.clip(expit(t), .005, .995)
            key = name + "_" + suffix
            predictions[key] = pred
            scored[key] = score(c, n, pred[keep], groups)
    np.savez(output / "affine_calibration_predictions.npz", **predictions)
    audit["historical_broader_test"] = scored
    audit["calibration_predictions_sha256"] = sha(output / "affine_calibration_predictions.npz")
    audit["new_solver_answers"] = 0
    audit["gpu_allocations"] = 0
    (output / "probability_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    volume.commit()
    return audit


@app.local_entrypoint()
def main():
    result = inspect_probability.remote()
    (LOCAL / "probability_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"algebra": result["independent_check"],
                      "complexity": result["baseline_complexity"],
                      "calibration": result["calibration"],
                      "test_nll": {k: v["equal_group_nll"] for k, v in result["historical_broader_test"].items()}}, indent=2))
