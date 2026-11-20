"""Train/dev-selected probes and question-paired exploratory evaluation."""
import argparse
import json
import os
import re
import time
from pathlib import Path

for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(var, "2")

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent


def values(rows, target, audited=False):
    k = "audited_labels" if audited else "labels"
    return np.array([np.mean(r["outcomes"][target][k]) for r in rows])


def brier_items(p, q):
    return p * p - 2 * p * q + q


def metrics(p, q):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    labels = np.r_[np.ones(len(q)), np.zeros(len(q))]
    out = {"brier": float(np.mean(brier_items(p, q))), "rate_mse": float(np.mean((p - q) ** 2)), "nll": float(np.mean(-q * np.log(p) - (1 - q) * np.log1p(-p))), "auroc_success": float(roc_auc_score(labels, np.r_[p, p], sample_weight=np.r_[q, 1 - q])), "auprc_failure": float(average_precision_score(labels, np.r_[1 - p, 1 - p], sample_weight=np.r_[1 - q, q])), "spearman_rate": float(spearmanr(p, q).statistic) if np.std(p) > 1e-10 else None, "mean_prediction": float(np.mean(p)), "success_prevalence": float(np.mean(q))}
    ece = 0.0
    for i in range(10):
        mask = (p >= i / 10) & (p < (i + 1) / 10)
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - q[mask].mean())
    out["ece_10"] = float(ece)
    return out


def fit_soft(X, q, C):
    X2 = sparse.vstack([X, X]) if sparse.issparse(X) else np.concatenate([X, X], axis=0)
    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=600, tol=1e-6)
    clf.fit(X2, np.r_[np.ones(len(q)), np.zeros(len(q))], sample_weight=np.r_[q, 1 - q])
    return clf


def surface(text):
    words = text.split()
    return [len(text), len(words), len(text.splitlines()), sum(c.isdigit() for c in text), len(re.findall(r"\d+(?:\.\d+)?", text)), len(re.findall(r"\\[a-zA-Z]+", text)), text.count("$"), text.count("="), text.count("?"), text.count("{"), max([len(w) for w in words] or [0]), len(re.findall(r"\b(?:how|find|prove|compute|determine|integer|triangle|probability)\b", text.lower()))]


def select_classifier(X, q, masks, Cs):
    best, trials = None, []
    for C in Cs:
        clf = fit_soft(X[masks["train"]], q[masks["train"]], C)
        p = clf.predict_proba(X[masks["validation"]])[:, 1]
        score = float(np.mean(brier_items(p, q[masks["validation"]])))
        trials.append({"C": C, "validation_brier": score})
        if best is None or score < best[0]:
            best = (score, clf, C)
    return best, trials


def bootstrap_difference(a, b, q, seed=4671020):
    delta = brier_items(a, q) - brier_items(b, q)
    rng = np.random.default_rng(seed)
    means = np.array([delta[rng.integers(len(delta), size=len(delta))].mean() for _ in range(2000)])
    return {"difference_a_minus_b": float(delta.mean()), "ci95": [float(x) for x in np.quantile(means, [0.025, 0.975])], "questions": len(q), "bootstrap_replicates": 2000}


def run(surface_only=False):
    started = time.monotonic()
    protocol = json.loads((ROOT / "protocol.json").read_text())
    records = [json.loads(l) for l in (ROOT / "records.jsonl").read_text().splitlines()]
    masks = {split: np.array([r["split"] == split for r in records]) for split in protocol["split_sizes"]}
    texts = [r["problem"] for r in records]
    targets = {key: values(records, key) for key in protocol["target_configs"]}
    audited = {key: values(records, key, True) for key in targets}
    Cs = protocol["regularization_C"]
    output = ROOT / ("surface_results" if surface_only else "results")
    output.mkdir(exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    result, predictions, dev_predictions, tuning, fitted = {}, {}, {}, {}, {}

    def record_model(target, name, X, best, trials, transformer=None, extra=None):
        score, clf, C = best
        p = clf.predict_proba(X[masks["test"]])[:, 1]
        predictions[(target, name)] = p
        dev_predictions[(target, name)] = clf.predict_proba(X[masks["validation"]])[:, 1]
        entry = {"validation_brier": score, "C": C, **metrics(p, targets[target][masks["test"]]), "audited_fixed_prediction_metrics": metrics(p, audited[target][masks["test"]])}
        if extra:
            entry.update(extra)
        result.setdefault(target, {})[name] = entry
        tuning[f"{target}/{name}"] = trials
        fitted[(target, name)] = (X, best, transformer)
        print(target, name, "dev", round(score, 5), "test", round(entry["brier"], 5), flush=True)
        joblib.dump({"classifier": clf, "transformer": transformer, "details": extra}, output / "models" / f"{target}_{name}.joblib")

    # Non-neural baseline features. Fit all transformations on train questions only.
    count_scaler = StandardScaler().fit(np.array([surface(t) for t in texts])[masks["train"]])
    counts = count_scaler.transform(np.array([surface(t) for t in texts]))
    encoder = OneHotEncoder(handle_unknown="ignore")
    categories = np.array([[r["level"], r["type"]] for r in records])
    encoder.fit(categories[masks["train"]])
    meta = encoder.transform(categories)
    tfidf_parts, vectorizers = [], []
    for kwargs in [dict(analyzer="word", ngram_range=(1, 2), max_features=10000, min_df=2), dict(analyzer="char", ngram_range=(3, 5), max_features=10000, min_df=3)]:
        vectorizer = TfidfVectorizer(sublinear_tf=True, **kwargs)
        vectorizer.fit([t for t, keep in zip(texts, masks["train"]) if keep])
        tfidf_parts.append(vectorizer.transform(texts))
        vectorizers.append(vectorizer)
    tfidf = sparse.hstack(tfidf_parts).tocsr()
    matrices = {"surface": (counts, count_scaler), "tfidf": (tfidf, vectorizers), "human_metadata": (meta, encoder), "tfidf_human": (sparse.hstack([tfidf, meta]).tocsr(), (vectorizers, encoder))}
    for target, q in targets.items():
        prior = q[masks["train"]].mean()
        p = np.full(masks["test"].sum(), prior)
        predictions[(target, "constant")] = p
        dev_predictions[(target, "constant")] = np.full(masks["validation"].sum(), prior)
        result.setdefault(target, {})["constant"] = {"validation_brier": float(np.mean(brier_items(dev_predictions[(target, "constant")], q[masks["validation"]]))), **metrics(p, q[masks["test"]]), "audited_fixed_prediction_metrics": metrics(p, audited[target][masks["test"]])}
        for name, (X, transformer) in matrices.items():
            best, trials = select_classifier(X, q, masks, Cs)
            record_model(target, name, X, best, trials, transformer)

    if not surface_only:
        for feature_key in protocol["feature_models"]:
            feature_path = ROOT / "features" / f"{feature_key}.npz"
            wait_start = time.monotonic()
            while not (feature_path.exists() and feature_path.with_suffix(".json").exists()):
                if time.monotonic() - wait_start > 600:
                    raise FileNotFoundError(f"GPU features did not arrive within 600 seconds: {feature_key}")
                print(f"Waiting for committed GPU features: {feature_key}", flush=True)
                time.sleep(10)
            feature_meta = json.loads(feature_path.with_suffix(".json").read_text())
            manifest = json.loads((ROOT / "data_manifest.json").read_text())
            assert feature_meta["prompts_sha256"] == manifest["prompts_sha256"]
            features = np.load(feature_path)
            assert np.array_equal(features["indices"], np.arange(len(records)))
            scalar_scaler = StandardScaler().fit(features["controls"][masks["train"]])
            scalar_X = scalar_scaler.transform(features["controls"])
            for target, q in targets.items():
                best, trials = select_classifier(scalar_X, q, masks, Cs)
                record_model(target, f"scalars_{feature_key}", scalar_X, best, trials, scalar_scaler)
            candidates = []
            for pool in ["eoi", "mean"]:
                for j, layer in enumerate(features["layers"]):
                    raw = features[pool][:, j].astype(np.float32)
                    if float(np.ptp(raw[masks["train"]], axis=0).max()) < 1e-6:
                        X, pca = np.zeros((len(raw), 1)), None
                    else:
                        pca = PCA(n_components=min(128, raw.shape[1], int(masks["train"].sum()) - 1), whiten=True, svd_solver="randomized", random_state=protocol["seed"])
                        pca.fit(raw[masks["train"]])
                        X = pca.transform(raw).astype(np.float64)
                    candidates.append((pool, int(layer), X, pca))
            for target, q in targets.items():
                selected = None
                all_trials = []
                for pool, layer, X, pca in candidates:
                    best, trials = select_classifier(X, q, masks, Cs)
                    all_trials.extend([{"layer": layer, "pooling": pool, **t} for t in trials])
                    if selected is None or best[0] < selected[0][0]:
                        selected = (best, X, pca, pool, layer)
                best, X, pca, pool, layer = selected
                record_model(target, f"hidden_{feature_key}", X, best, all_trials, pca, {"feature_model": feature_key, "pooling": pool, "layer": layer, "pca_components": X.shape[1]})
                # Fixed selected specification, shuffled question labels; never select on test.
                shuffled = np.random.default_rng(protocol["seed"] + 9).permutation(q[masks["train"]])
                control = fit_soft(X[masks["train"]], shuffled, best[2])
                predictions[(target, f"shuffle_{feature_key}")] = control.predict_proba(X[masks["test"]])[:, 1]
                result[target][f"shuffle_{feature_key}"] = metrics(predictions[(target, f"shuffle_{feature_key}")], q[masks["test"]])
                # Independent conservative label-sensitivity refit, fixed chosen layer/pooling/C.
                clf_fixed = fit_soft(X[masks["train"]], audited[target][masks["train"]], best[2])
                pa = clf_fixed.predict_proba(X[masks["test"]])[:, 1]
                result[target][f"hidden_{feature_key}"]["audited_refit_fixed_hyperparameters"] = metrics(pa, audited[target][masks["test"]])
            del features, candidates

        # Refit the baseline pipelines on audited labels, holding hyperparameters fixed.
        for (target, name), (X, best, transformer) in fitted.items():
            if name.startswith("hidden_"):
                continue
            clf = fit_soft(X[masks["train"]], audited[target][masks["train"]], best[2])
            result[target][name]["audited_refit_fixed_hyperparameters"] = metrics(clf.predict_proba(X[masks["test"]])[:, 1], audited[target][masks["test"]])

    comparisons = {}
    for target in targets:
        q = targets[target][masks["test"]]
        primary = f"hidden_{target}"
        if (target, primary) in predictions:
            for baseline in ["constant", "tfidf", "tfidf_human", "human_metadata", "hidden_math15", "hidden_generic15", "hidden_math7"]:
                if baseline != primary and (target, baseline) in predictions:
                    comparisons[f"{target}/{primary}_minus_{baseline}"] = bootstrap_difference(predictions[target, primary], predictions[target, baseline], q)
    test_records = [r for r in records if r["split"] == "test"]
    strata = []
    for target in targets:
        for column in ["level", "type"]:
            for value in sorted(set(r[column] for r in test_records)):
                m = np.array([r[column] == value for r in test_records])
                for (t, name), p in predictions.items():
                    if t == target and not name.startswith("shuffle_"):
                        strata.append({"target": t, "method": name, "column": column, "stratum": value, "questions": int(m.sum()), **metrics(p[m], targets[t][masks["test"]][m])})
    rows_out = []
    for (target, name), p in predictions.items():
        for r, prob in zip(test_records, p):
            rows_out.append({"index": r["index"], "target": target, "method": name, "probability": prob, "observed_rate": r["outcomes"][target]["rate"], "audited_rate": np.mean(r["outcomes"][target]["audited_labels"]), "level": r["level"], "type": r["type"]})
    pd.DataFrame(rows_out).to_parquet(output / "test_predictions.parquet", index=False)
    pd.DataFrame(strata).to_csv(output / "strata.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(result, indent=2))
    (output / "tuning.json").write_text(json.dumps(tuning, indent=2))
    (output / "paired_comparisons.json").write_text(json.dumps(comparisons, indent=2))
    (output / "run_metadata.json").write_text(json.dumps({"seconds": time.monotonic() - started, "surface_only": surface_only, "question_splits": {k: int(v.sum()) for k, v in masks.items()}, "training_and_selection": "Train-only transformations; dev-selected hyperparameters, pooling, layer; no source test solution features.", "uncertainty": "2000 paired question bootstraps; exploratory, unadjusted for multiple comparisons."}, indent=2))
    print("Finished", round(time.monotonic() - started, 1), "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.surface_only)
