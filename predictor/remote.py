"""Export, verify, and compare the fixed 8B baseline using cached data on Modal."""
import hashlib
import json
from pathlib import Path

import modal

LOCAL = Path(__file__).resolve().parent
app = modal.App("cs467-final-layer-baseline-20261031")
volume = modal.Volume.from_name("cs467-public-outcomes-20261023")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy==2.2.6", "scipy==1.15.2", "scikit-learn==1.6.1", "joblib==1.4.2")
         .env({"OMP_NUM_THREADS": "6", "OPENBLAS_NUM_THREADS": "6", "MKL_NUM_THREADS": "6"})
         .add_local_dir(LOCAL, "/root/predictor", ignore=["*.log", "__pycache__"]))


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


@app.function(image=image, cpu=6, memory=8192, timeout=1800, volumes={"/runs": volume})
def run(candidate_c: float | None = None, blend: bool = False):
    import sys
    sys.path.insert(0, "/root/predictor")
    import joblib
    import numpy as np
    from model import SuccessPredictor, blend_predictions, fit_head, score

    if blend and candidate_c is not None:
        raise ValueError("Change either the weight penalty or the blend, not both.")

    volume.reload()
    spec = read("/root/predictor/baseline.json")
    source, regression, output = (Path(spec[k]) for k in ("source_run", "regression_run", "output_run"))
    frozen = source / spec["source_fit"]
    assert sha(frozen / "model.joblib") == spec["source_model_sha256"]
    manifest = read(source / "manifest.json")
    assert (manifest["model"], manifest["revision"]) == (spec["solver"], spec["revision"])
    assert manifest["thinking"] is False
    for key in ("temperature", "top_p", "top_k", "max_tokens"):
        assert manifest["sampling"][key] == spec["answering_policy"][key]
    records = [json.loads(line) for line in (source / "records.jsonl").open()]
    assert [r["index"] for r in records] == list(range(len(records)))
    assert sha(source / "records.jsonl") == manifest["records_sha256"]
    grades = {g["index"]: g for g in read(source / "grades.json")}
    train = np.load(frozen / "train_indices.npy")
    assert len(train) == len(set(train)) == spec["training"]["questions"]
    assert all(records[i]["role"] == "train" and grades[i]["n"] == 2 for i in train)
    expected_train = {r["index"] for r in records if r["role"] == "train"}
    expected_train -= set(read(source / "quality_decisions.json")["exclude_training_indices"])
    assert set(train) == expected_train
    composition = {
        "gsm8k": sum(records[i]["source"] == "gsm8k" for i in train),
        "easy_math": sum(records[i]["source"] == "math" and records[i]["level"] <= 2 for i in train),
        "harder_math": sum(records[i]["source"] == "math" and records[i]["level"] >= 3 for i in train)}
    assert all(composition[k] == spec["training"][k] for k in composition)
    hashes = [records[i]["question_hash"] for i in train]
    assert len(set(hashes)) == len(hashes)
    assert not set(hashes) & {r["question_hash"] for r in records if r["role"] != "train"}
    features = np.load(source / "features.npy", mmap_mode="r")[:, spec["features"]["cache_column"]]
    assert features.shape == (len(records), spec["features"]["dimensions"])
    obj = joblib.load(frozen / "model.joblib")
    original = read(frozen / "result.json")
    assert obj["feature"] == "final" and obj["head"].C == spec["training"]["C"]
    model = SuccessPredictor.from_sklearn(obj["transform"], obj["head"])
    raw = model.predict(features, bounds=None)
    saved = np.load(frozen / "prediction.npy")
    replay_error = float(np.max(np.abs(raw - saved)))
    assert replay_error < 1e-6, replay_error

    def outcomes(indices):
        return ([grades[i]["successes"] for i in indices], [grades[i]["n"] for i in indices])

    # Refit from training rows only and check against the existing model.
    fresh = fit_head(features[train], *outcomes(train), C=spec["training"]["C"],
                     max_iter=spec["training"]["max_iter"], tol=spec["training"]["tol"])
    refit_error = float(np.max(np.abs(fresh.predict(features, bounds=None) - raw)))
    assert refit_error < 1e-6, refit_error
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "baseline.npz"
    if model_path.exists():
        assert np.allclose(SuccessPredictor.load(model_path).predict(features, bounds=None), raw,
                           atol=1e-12, rtol=0)
    else:
        model.save(model_path)
    assert np.allclose(SuccessPredictor.load(model_path).predict(features, bounds=None), raw,
                       atol=1e-12, rtol=0)
    write(output / "baseline.json", spec)
    p = model.predict(features)
    first_test = np.array([r["index"] for r in records if r["role"].startswith("test")])
    assert len(first_test) == 500
    first = score(*outcomes(first_test), p[first_test], [records[i]["group"] for i in first_test])

    # Reproduce the audited nine-group regression result.
    rr = [json.loads(line) for line in (regression / "records.jsonl").open()]
    rg = {g["index"]: g for g in read(regression / "grades.json")}
    assert not set(hashes) & {r["question_hash"] for r in rr}
    rx = np.load(regression / "features.npy", mmap_mode="r")[:, spec["features"]["cache_column"]]
    rp = model.predict(rx)
    prior_lock = read(regression / "prediction_lock.json")
    assert sha(regression / "predictions.npz") == prior_lock["sha256"]
    regression_error = float(np.max(np.abs(rp - np.load(regression / "predictions.npz")["all_data_final"])))
    assert regression_error < 1e-6, regression_error
    audited = read(regression / "evaluate.json")
    keep = np.array(audited["eligibility"]["eligible_indices"])
    assert len(keep) == 1051 and len(set(rr[i]["panel"] for i in keep)) == 9
    rc, rn = ([rg[i]["successes"] for i in keep], [rg[i]["n"] for i in keep])
    groups = np.array([rr[i]["panel"] for i in keep])
    broader = score(rc, rn, rp[keep], groups)
    assert abs(broader["equal_group_nll"] - audited["metrics"]["all_data_final"]["averages"]["equal_panel"]["nll"]) < 1e-7

    result = {"status": "passed", "baseline": spec["name"], "solver": spec["solver"],
              "training_questions": len(train), "training_answers": sum(outcomes(train)[1]),
              "composition": composition, "C": obj["head"].C,
              "model_path": str(model_path), "model_sha256": sha(model_path),
              "source_model_sha256": sha(frozen / "model.joblib"),
              "source_records_sha256": sha(source / "records.jsonl"),
              "source_grades_sha256": sha(source / "grades.json"),
              "source_train_indices_sha256": sha(frozen / "train_indices.npy"),
              "max_prediction_replay_error": replay_error, "max_refit_error": refit_error,
              "max_regression_prediction_error": regression_error,
              "first_test": first, "broader_test": broader,
              "evaluation_status": spec["evaluation_status"],
              "development_coverage": "Mathematics only; no science development labels added",
              "checks": ["model revision and answering policy", "audited training membership",
                         "question separation", "training-only fit", "model export and reload",
                         "saved prediction replay", "fresh CPU refit", "audited metrics replay"],
              "new_solver_answers": 0, "gpu_allocations": 0}
    write(output / "verification.json", result)
    volume.commit()
    if candidate_c is None and not blend:
        return result

    dev_groups = sorted({r["group"] for r in records if r["role"] == "dev_id"})
    def development(pred):
        pred = np.clip(pred, 1e-7, 1 - 1e-7)
        familiar = [score(*outcomes([r["index"] for r in records if r["role"] == "dev_id" and r["group"] == g]),
                          pred[[r["index"] for r in records if r["role"] == "dev_id" and r["group"] == g]])["nll"]
                    for g in dev_groups]
        geometry = [r["index"] for r in records if r["role"] == "dev_ood"]
        return 0.5 * (np.mean(familiar) + score(*outcomes(geometry), pred[geometry])["nll"])
    bd = float(development(raw))
    assert abs(bd - original["development_score"]) < 1e-7

    if blend:
        mixed_path = source / "fits/mixed"
        mixed_sha = sha(mixed_path / "model.joblib")
        assert mixed_sha == prior_lock["frozen_models"]["mixed"]
        mixed_obj = joblib.load(mixed_path / "model.joblib")
        assert mixed_obj["feature"] == "layer24"
        mixed = SuccessPredictor.from_sklearn(mixed_obj["transform"], mixed_obj["head"])
        mixed_raw = mixed.predict(np.load(source / "features.npy", mmap_mode="r")[:, 0], bounds=None)
        mixed_train = np.load(mixed_path / "train_indices.npy")
        assert len(mixed_train) == 796 and set(mixed_train) <= set(train)
        assert np.max(np.abs(mixed_raw - np.load(mixed_path / "prediction.npy"))) < 1e-6
        # The full grid and both endpoints are fixed before scoring test predictions.
        grid = np.linspace(0, 1, 101)
        trials = [{"mixed_weight": float(w),
                   "development_nll": float(development(blend_predictions(raw, mixed_raw, w, bounds=None)))}
                  for w in grid]
        chosen = min(trials, key=lambda trial: (trial["development_nll"], trial["mixed_weight"]))
        weight = chosen["mixed_weight"]
        dest = output / "comparison_blend"
        dest.mkdir(exist_ok=True)
        mixed.save(dest / "mixed.npz")
        recipe = {"formula": "(1-weight)*final_probability + weight*mixed_probability",
                  "mixed_weight": weight, "final_model": str(model_path),
                  "mixed_model": str(dest / "mixed.npz"), "clip_after_blending": spec["probability_bounds"]}
        write(dest / "blend.json", recipe)
        # Select with mathematics development data only. No test losses enter selection.
        mixed_rp = mixed.predict(np.load(regression / "features.npy", mmap_mode="r")[:, 0], bounds=None)
        assert np.max(np.abs(np.clip(mixed_rp, .005, .995)
                             - np.load(regression / "predictions.npz")["mixed"])) < 1e-6
        cp = blend_predictions(raw, mixed_raw, weight)
        crp = blend_predictions(model.predict(rx, bounds=None), mixed_rp, weight)
        np.savez(dest / "predictions.npz", source=cp, broader=crp)
        lock = {"changed_factor": "blend_of_two_frozen_heads", "mixed_weight": weight,
                "baseline_model_sha256": spec["source_model_sha256"], "mixed_model_sha256": mixed_sha,
                "training_questions": {"final": 2396, "mixed_subset": 796},
                "selection_data": "Original mathematics development questions only",
                "trials": trials, "predictions_sha256": sha(dest / "predictions.npz"),
                "evaluation_status": spec["evaluation_status"]}
        write(dest / "prediction_lock.json", lock)
        volume.commit()
        candidate_score = score(rc, rn, crp[keep], groups)
        # Resample whole questions within each panel, preserving all sampled answers.
        yy = np.asarray(rc) / np.asarray(rn)
        def losses(pred):
            return -yy * np.log(pred) - (1 - yy) * np.log1p(-pred)
        delta = losses(crp[keep]) - losses(rp[keep])
        rng = np.random.default_rng(4671031)
        bootstrap = []
        for g in sorted(set(groups)):
            values = delta[groups == g]
            bootstrap.append(rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1))
        ci = np.quantile(np.mean(bootstrap, axis=0), [.025, .975]).tolist()
        comparison = {"lock": lock, "recipe": recipe, "baseline_development_nll": bd,
                      "candidate_development_nll": chosen["development_nll"],
                      "baseline_broader_nll": broader["equal_group_nll"], "candidate_broader": candidate_score,
                      "nll_difference": candidate_score["equal_group_nll"] - broader["equal_group_nll"],
                      "paired_question_bootstrap_ci95": ci,
                      "new_solver_answers": 0, "gpu_allocations": 0}
        # Check the exported models and recipe before reporting.
        restored = blend_predictions(SuccessPredictor.load(model_path).predict(rx, bounds=None),
                                     SuccessPredictor.load(dest / "mixed.npz").predict(
                                         np.load(regression / "features.npy", mmap_mode="r")[:, 0], bounds=None),
                                     weight)
        assert np.array_equal(restored, crp)
        write(dest / "comparison.json", comparison)
        volume.commit()
        return comparison

    # C is the only allowed change. All membership, features, labels and scoring stay fixed.
    if not np.isfinite(candidate_c) or candidate_c <= 0 or candidate_c == obj["head"].C:
        raise ValueError("Choose a positive C different from the baseline value.")
    tag = format(candidate_c, ".12g").replace(".", "p").replace("-", "m")
    dest = output / ("comparison_C_" + tag)
    candidate = fit_head(features[train], *outcomes(train), C=candidate_c)
    cp_raw = candidate.predict(features, bounds=None)
    cp, crp = candidate.predict(features), candidate.predict(rx)
    dest.mkdir(exist_ok=True)
    candidate.save(dest / "model.npz")
    np.savez(dest / "predictions.npz", source=cp, broader=crp)
    lock = {"changed_factor": "C", "baseline": obj["head"].C, "candidate": candidate_c,
            "train_indices_sha256": result["source_train_indices_sha256"],
            "source_model_sha256": result["source_model_sha256"],
            "predictions_sha256": sha(dest / "predictions.npz"),
            "selection_data": "Original mathematics development questions only",
            "development_probability_bounds": [1e-7, 0.9999999],
            "regression_probability_bounds": spec["probability_bounds"],
            "evaluation_status": spec["evaluation_status"]}
    write(dest / "prediction_lock.json", lock)
    volume.commit()
    cd = float(development(cp_raw))
    comparison = {"lock": lock, "baseline_development_nll": bd, "candidate_development_nll": cd,
                  "development_winner": "candidate" if cd < bd else "baseline",
                  "baseline_broader_nll": broader["equal_group_nll"],
                  "candidate_broader": score(rc, rn, crp[keep], groups)}
    write(dest / "comparison.json", comparison)
    volume.commit()
    return comparison


@app.local_entrypoint()
def main(candidate_c: float = 0.0, blend: bool = False):
    result = run.remote(None if candidate_c == 0.0 else candidate_c, blend)
    name = "blend_comparison.json" if blend else ("verification.json" if candidate_c == 0.0 else "comparison.json")
    write(LOCAL / name, result)
    print(json.dumps(result, indent=2, allow_nan=False))
