"""CPU-only, development-selected shrinkage LDA on the fixed 8B caches."""
import hashlib
import json
from pathlib import Path

import modal

LOCAL = Path(__file__).resolve().parent if modal.is_local() else Path("/root/lda_experiment")
app = modal.App("cs467-shrinkage-lda-20261101")
volume = modal.Volume.from_name("cs467-public-outcomes-20261023")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy==2.2.6", "scipy==1.15.2", "scikit-learn==1.6.1", "joblib==1.4.2")
         .env({"OMP_NUM_THREADS": "6", "OPENBLAS_NUM_THREADS": "6", "MKL_NUM_THREADS": "6"}))
if modal.is_local():
    image = (image.add_local_dir(LOCAL.parents[2] / "predictor", "/root/predictor",
                                 ignore=["__pycache__", "*.log"])
             .add_local_dir(LOCAL, "/root/lda_experiment", ignore=["__pycache__", "*.log"]))


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def source_data():
    import joblib
    import numpy as np
    from predictor.model import SuccessPredictor

    spec = read("/root/predictor/baseline.json")
    source = Path(spec["source_run"])
    regression = Path(spec["regression_run"])
    frozen = source / spec["source_fit"]
    assert sha(frozen / "model.joblib") == spec["source_model_sha256"]
    manifest = read(source / "manifest.json")
    assert (manifest["model"], manifest["revision"]) == (spec["solver"], spec["revision"])
    assert manifest["thinking"] is False
    for key in ("temperature", "top_p", "top_k", "max_tokens"):
        assert manifest["sampling"][key] == spec["answering_policy"][key]
    assert sha(source / "records.jsonl") == manifest["records_sha256"]
    records = [json.loads(line) for line in (source / "records.jsonl").open()]
    assert [r["index"] for r in records] == list(range(len(records)))
    train = np.load(frozen / "train_indices.npy")
    excluded = set(read(source / "quality_decisions.json")["exclude_training_indices"])
    assert set(train) == {r["index"] for r in records if r["role"] == "train"} - excluded
    assert len(train) == len(set(train)) == 2396
    assert sum(records[i]["source"] == "gsm8k" for i in train) == 796
    assert sum(records[i]["source"] == "math" and records[i]["level"] <= 2 for i in train) == 800
    assert sum(records[i]["source"] == "math" and records[i]["level"] >= 3 for i in train) == 800
    hashes = {records[i]["question_hash"] for i in train}
    assert len(hashes) == len(train)
    assert not hashes & {r["question_hash"] for r in records if r["role"] != "train"}
    column = spec["features"]["cache_column"]
    x = np.load(source / "features.npy", mmap_mode="r")[:, column]
    assert x.shape == (len(records), 4096)
    obj = joblib.load(frozen / "model.joblib")
    assert obj["feature"] == "final" and obj["head"].C == .001
    baseline = SuccessPredictor.from_sklearn(obj["transform"], obj["head"])
    error = float(np.max(np.abs(baseline.predict(x, bounds=None)
                                - np.load(frozen / "prediction.npy"))))
    assert error < 1e-6
    rr = [json.loads(line) for line in (regression / "records.jsonl").open()]
    assert [r["index"] for r in rr] == list(range(len(rr)))
    assert not hashes & {r["question_hash"] for r in rr}
    rx = np.load(regression / "features.npy", mmap_mode="r")[:, column]
    assert rx.shape == (len(rr), 4096)
    return spec, source, regression, records, rr, train, x, rx, baseline, error


def selected_grades(source, allowed):
    return {g["index"]: g for g in read(source / "grades.json") if g["index"] in allowed}


def counts(grades, indices):
    return ([grades[int(i)]["successes"] for i in indices],
            [grades[int(i)]["n"] for i in indices])


def development(records, grades, predictions):
    import numpy as np
    from predictor.model import score

    p = np.clip(predictions, 1e-7, 1 - 1e-7)
    groups = sorted({r["group"] for r in records if r["role"] == "dev_id"})
    assert len(groups) == 6
    familiar = []
    for group in groups:
        indices = [r["index"] for r in records if r["role"] == "dev_id" and r["group"] == group]
        familiar.append(score(*counts(grades, indices), p[indices])["nll"])
    geometry = [r["index"] for r in records if r["role"] == "dev_ood"]
    assert len(geometry) == 60
    assert sum(r["role"] == "dev_id" for r in records) == 200
    return float(.5 * (np.mean(familiar) + score(*counts(grades, geometry), p[geometry])["nll"]))


def code_hashes():
    paths = ["/root/lda_experiment/lda.py", "/root/lda_experiment/remote.py",
             "/root/lda_experiment/protocol.json", "/root/predictor/model.py",
             "/root/predictor/baseline.json"]
    return {str(Path(p).relative_to("/root")): sha(p) for p in paths}


@app.function(image=image, cpu=6, memory=8192, timeout=1800, volumes={"/runs": volume})
def fit():
    import sys
    import time
    sys.path[:0] = ["/root", "/root/lda_experiment"]
    import numpy as np
    from lda import fit_lda_path
    from predictor.model import SuccessPredictor

    volume.reload()
    protocol = read("/root/lda_experiment/protocol.json")
    output = Path(protocol["run"])
    if (output / "prediction_lock.json").exists():
        lock = read(output / "prediction_lock.json")
        assert lock["code_sha256"] == code_hashes(), "Use a new run directory after changing code."
        assert sha(output / "predictions.npz") == lock["predictions_sha256"]
        return read(output / "fit.json")

    spec, source, regression, records, rr, train, x, rx, baseline, error = source_data()
    allowed = set(map(int, train)) | {r["index"] for r in records if r["role"].startswith("dev")}
    grades = selected_grades(source, allowed)
    assert all(grades[int(i)]["n"] == 2 for i in train)
    assert sum(counts(grades, train)[0]) == 4399
    assert sum(counts(grades, train)[1]) == 4792
    baseline_raw = baseline.predict(x, bounds=None)
    bd = development(records, grades, baseline_raw)
    original = read(source / spec["source_fit"] / "result.json")
    assert abs(bd - original["development_score"]) < 1e-7
    started = time.monotonic()
    print("Fitting one shared covariance decomposition on 2396 training questions.", flush=True)
    models, diagnostics = fit_lda_path(x[train], *counts(grades, train), protocol["alpha_grid"])
    fit_seconds = time.monotonic() - started
    trials = [{"alpha": alpha,
               "development_nll": development(records, grades, model.predict(x, bounds=None))}
              for alpha, model in models.items()]
    chosen = min(trials, key=lambda v: (v["development_nll"], -v["alpha"]))
    alpha = chosen["alpha"]
    candidate = models[alpha]
    output.mkdir(parents=True, exist_ok=True)
    for value, model in models.items():
        model.save(output / "models" / ("alpha_" + str(value) + ".npz"))
    candidate.save(output / "selected.npz")
    baseline.save(output / "baseline.npz")
    p = candidate.predict(x)
    rp = candidate.predict(rx)
    bp = baseline.predict(x)
    brp = baseline.predict(rx)
    original_lock = read(regression / "prediction_lock.json")
    assert sha(regression / "predictions.npz") == original_lock["sha256"]
    baseline_error = float(np.max(np.abs(brp - np.load(regression / "predictions.npz")["all_data_final"])))
    assert baseline_error < 1e-6
    restored = SuccessPredictor.load(output / "selected.npz")
    assert np.array_equal(restored.predict(x), p)
    assert np.array_equal(restored.predict(rx), rp)
    np.savez(output / "predictions.npz", source=p, broader=rp,
             baseline_source=bp, baseline_broader=brp)
    result = {"selected_alpha": alpha, "trials": trials,
              "baseline_development_nll": bd,
              "candidate_development_nll": chosen["development_nll"],
              "diagnostics": diagnostics, "fit_seconds": fit_seconds,
              "max_source_baseline_replay_error": error,
              "max_broader_baseline_replay_error": baseline_error,
              "new_solver_answers": 0, "gpu_allocations": 0}
    lock = {"selected_alpha": alpha, "selection_data": protocol["selection"],
            "evaluation_status": protocol["evaluation_status"], "code_sha256": code_hashes(),
            "source_model_sha256": spec["source_model_sha256"],
            "train_indices_sha256": sha(source / spec["source_fit"] / "train_indices.npy"),
            "source_records_sha256": sha(source / "records.jsonl"),
            "source_grades_sha256": sha(source / "grades.json"),
            "source_features_sha256": sha(source / "features.npy"),
            "broader_records_sha256": sha(regression / "records.jsonl"),
            "broader_features_sha256": sha(regression / "features.npy"),
            "selected_model_sha256": sha(output / "selected.npz"),
            "baseline_export_sha256": sha(output / "baseline.npz"),
            "predictions_sha256": sha(output / "predictions.npz"),
            "fit_result_sha256": None}
    write(output / "fit.json", result)
    lock["fit_result_sha256"] = sha(output / "fit.json")
    write(output / "protocol.json", protocol)
    write(output / "prediction_lock.json", lock)
    volume.commit()
    print("Selected alpha and saved all test predictions before test scoring.", flush=True)
    return result


@app.function(image=image, cpu=6, memory=8192, timeout=600, volumes={"/runs": volume})
def evaluate():
    import sys
    sys.path.insert(0, "/root")
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from predictor.model import SuccessPredictor, score

    volume.reload()
    protocol = read("/root/lda_experiment/protocol.json")
    output = Path(protocol["run"])
    lock = read(output / "prediction_lock.json")
    assert lock["code_sha256"] == code_hashes()
    for filename, key in [("selected.npz", "selected_model_sha256"),
                          ("baseline.npz", "baseline_export_sha256"),
                          ("predictions.npz", "predictions_sha256"),
                          ("fit.json", "fit_result_sha256")]:
        assert sha(output / filename) == lock[key]
    spec = read("/root/predictor/baseline.json")
    source, regression = Path(spec["source_run"]), Path(spec["regression_run"])
    for directory, prefix in [(source, "source"), (regression, "broader")]:
        assert sha(directory / "records.jsonl") == lock[prefix + "_records_sha256"]
        assert sha(directory / "features.npy") == lock[prefix + "_features_sha256"]
    assert sha(source / "grades.json") == lock["source_grades_sha256"]
    assert sha(source / spec["source_fit"] / "train_indices.npy") == lock["train_indices_sha256"]
    records = [json.loads(line) for line in (source / "records.jsonl").open()]
    rr = [json.loads(line) for line in (regression / "records.jsonl").open()]
    first = np.array([r["index"] for r in records if r["role"].startswith("test")])
    assert len(first) == 500
    audited = read(regression / "evaluate.json")
    keep = np.array(audited["eligibility"]["eligible_indices"])
    assert len(keep) == 1051 and len(set(keep)) == 1051
    groups = np.array([rr[i]["panel"] for i in keep])
    assert len(set(groups)) == 9
    first_groups = np.array([records[i]["group"] for i in first])
    grades = selected_grades(source, set(map(int, first)))
    rg = selected_grades(regression, set(map(int, keep)))
    fc, fn = counts(grades, first)
    rc, rn = counts(rg, keep)
    saved = np.load(output / "predictions.npz")
    features = np.load(regression / "features.npy", mmap_mode="r")[:, spec["features"]["cache_column"]]
    assert np.array_equal(SuccessPredictor.load(output / "selected.npz").predict(features), saved["broader"])
    assert np.array_equal(SuccessPredictor.load(output / "baseline.npz").predict(features), saved["baseline_broader"])

    def metrics(c, n, pred, names):
        result = score(c, n, pred, names)
        result["equal_group_brier"] = float(np.mean([v["brier"] for v in result["groups"].values()]))
        y = np.asarray(c) / np.asarray(n)
        for group, row in result["groups"].items():
            mask = names == group
            yy, pp = y[mask], pred[mask]
            if yy.sum() and (1 - yy).sum():
                row["outcome_auroc"] = float(roc_auc_score(
                    np.r_[np.ones(len(yy)), np.zeros(len(yy))], np.r_[pp, pp],
                    sample_weight=np.r_[yy, 1 - yy]))
            row["lower_bound_fraction"] = float(np.mean(pred[mask] == .005))
            row["upper_bound_fraction"] = float(np.mean(pred[mask] == .995))
        return result

    baseline = metrics(rc, rn, saved["baseline_broader"][keep], groups)
    candidate = metrics(rc, rn, saved["broader"][keep], groups)
    expected = audited["metrics"]["all_data_final"]["averages"]["equal_panel"]["nll"]
    assert abs(baseline["equal_group_nll"] - expected) < 1e-7
    y = np.asarray(rc) / np.asarray(rn)
    a, b = saved["broader"][keep], saved["baseline_broader"][keep]
    differences = {
        "nll": (-y * np.log(a) - (1 - y) * np.log1p(-a))
               - (-y * np.log(b) - (1 - y) * np.log1p(-b)),
        "brier": (a * a - 2 * a * y + y) - (b * b - 2 * b * y + y),
    }
    rng = np.random.default_rng(4671101)
    bootstrap = {key: [] for key in differences}
    for group in sorted(set(groups)):
        indices = np.flatnonzero(groups == group)
        draw = rng.choice(indices, size=(2000, len(indices)), replace=True)
        for key, values in differences.items():
            bootstrap[key].append(values[draw].mean(axis=1))
    uncertainty = {key: {
        "difference": float(np.mean([values[groups == g].mean() for g in sorted(set(groups))])),
        "paired_question_ci95": np.quantile(np.mean(bootstrap[key], axis=0), [.025, .975]).tolist(),
    } for key, values in differences.items()}
    result = {
        "fit": read(output / "fit.json"), "lock": lock,
        "broader_test": {"baseline": baseline, "candidate": candidate},
        "first_test": {
            "baseline": metrics(fc, fn, saved["baseline_source"][first], first_groups),
            "candidate": metrics(fc, fn, saved["source"][first], first_groups)},
        "candidate_minus_baseline": uncertainty,
        "broader_grades_sha256": sha(regression / "grades.json"),
        "broader_eligibility_sha256": sha(regression / "evaluate.json"),
        "evaluation_status": protocol["evaluation_status"],
        "new_solver_answers": 0, "gpu_allocations": 0,
    }
    write(output / "comparison.json", result)
    volume.commit()
    return result


@app.local_entrypoint()
def main(stage: str = "all"):
    if stage not in {"all", "fit", "evaluate"}:
        raise ValueError("Use all, fit, or evaluate.")
    if stage in {"all", "fit"}:
        result = fit.remote()
        write(LOCAL / "fit.json", result)
        print(json.dumps({"selected_alpha": result["selected_alpha"],
                          "baseline_dev_nll": result["baseline_development_nll"],
                          "lda_dev_nll": result["candidate_development_nll"],
                          "fit_seconds": result["fit_seconds"]}, indent=2))
    if stage in {"all", "evaluate"}:
        result = evaluate.remote()
        write(LOCAL / "comparison.json", result)
        print(json.dumps({"baseline_nll": result["broader_test"]["baseline"]["equal_group_nll"],
                          "lda_nll": result["broader_test"]["candidate"]["equal_group_nll"],
                          "differences": result["candidate_minus_baseline"]}, indent=2))
