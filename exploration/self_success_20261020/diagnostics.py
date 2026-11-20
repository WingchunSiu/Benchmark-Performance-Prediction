"""Summarize cross-target specificity, errors and standalone research figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)


def main():
    metrics = json.loads((OUT / "metrics.json").read_text())
    tuning = json.loads((OUT / "tuning.json").read_text())
    predictions = pd.read_parquet(OUT / "test_predictions.parquet")
    records = {r["index"]: r for r in map(json.loads, (ROOT / "records.jsonl").read_text().splitlines())}
    names = ["constant", "tfidf", "tfidf_human", "hidden_generic15", "hidden_math15", "hidden_math7"]
    labels = ["Training prior", "TF-IDF", "TF-IDF + level/topic", "Generic 1.5B features", "Math 1.5B features", "Math 7B features"]
    colors = ["#b0b8c3", "#8795ab", "#5e799c", "#d99a39", "#218c8d", "#745bb1"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharey=True)
    rng = np.random.default_rng(4671020)
    for ax, target, title in zip(axes, ["math15", "math7"], ["Predict Math-1.5B outcomes", "Predict Math-7B outcomes"]):
        ptable = predictions[predictions.target == target].pivot(index="index", columns="method", values="probability")
        q = np.array([records[int(i)]["outcomes"][target]["rate"] for i in ptable.index])
        means, errors = [], []
        for name in names:
            p = ptable[name].to_numpy()
            loss = p * p - 2 * p * q + q
            boot = np.array([loss[rng.integers(len(loss), size=len(loss))].mean() for _ in range(2000)])
            low, high = np.quantile(boot, [.025, .975])
            means.append(loss.mean())
            errors.append([loss.mean() - low, high - loss.mean()])
        ys = np.arange(len(names))
        ax.barh(ys, means, color=colors, height=.66)
        ax.errorbar(means, ys, xerr=np.array(errors).T, fmt="none", ecolor="#28313b", capsize=3, linewidth=1)
        for y, value in zip(ys, means):
            ax.text(value + .013, y, f"{value:.3f}", va="center", fontsize=9)
        ax.set_title(title, fontweight="bold")
        ax.set_yticks(ys, labels)
        ax.set_xlabel("Rollout Brier score (lower is better)")
        ax.set_xlim(0, .225)
        ax.grid(axis="x", alpha=.18)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.suptitle("Pre-generation success prediction: 800 held-out questions", fontsize=14, fontweight="bold")
    fig.text(.5, .015, "Train/dev/test: 2000/400/800. Error bars: question-bootstrap 95% intervals. Original public labels.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, .04, 1, .94])
    fig.savefig(FIG / "brier_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, target in zip(axes, ["math15", "math7"]):
        for key, color, label in zip(["math15", "generic15", "math7"], [colors[4], colors[3], colors[5]], ["Math 1.5B", "Generic 1.5B", "Math 7B"]):
            trials = pd.DataFrame(tuning[f"{target}/hidden_{key}"])
            curve = trials.groupby("layer").validation_brier.min()
            ax.plot(curve.index / curve.index.max(), curve, "o-", label=label, color=color)
        ax.axhline(metrics[target]["tfidf_human"]["validation_brier"], ls="--", color=colors[2], label="TF-IDF + level/topic")
        ax.set_title(f"Target: {target}")
        ax.set_xlabel("Representation depth / model depth")
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Validation Brier (lower is better)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Where is the predictive signal readable?", fontweight="bold")
    fig.text(.5, .015, "Best pooling and C at each depth, selected on validation. This is a diagnostic, not a causal localization.", ha="center", fontsize=8)
    fig.tight_layout(rect=[0, .04, 1, .94])
    fig.savefig(FIG / "depth_validation.png", dpi=180)
    plt.close(fig)

    # Same-question model-specific residual diagnostic. No new fitted models.
    specificity = {}
    for feature in ["tfidf_human", "hidden_generic15", "hidden_math15", "hidden_math7"]:
        p15 = predictions[(predictions.target == "math15") & (predictions.method == feature)].set_index("index")
        p7 = predictions[(predictions.target == "math7") & (predictions.method == feature)].set_index("index").loc[p15.index]
        true_gap = p7.observed_rate - p15.observed_rate
        pred_gap = p7.probability - p15.probability
        specificity[feature] = {"rate_gap_mse": float(np.mean((pred_gap - true_gap) ** 2)), "rate_gap_spearman": float(pred_gap.corr(true_gap, method="spearman")), "actual_mean_gap_7_minus_15": float(true_gap.mean()), "predicted_mean_gap": float(pred_gap.mean()), "scope": "Five saved samples per question per target; true probability gap is noisy. Different heads fitted to same feature model, not a causal test."}
    (OUT / "specificity.json").write_text(json.dumps(specificity, indent=2))

    # Save high-loss cases for qualitative review without dropping them from metrics.
    error_cases = []
    for target in ["math15", "math7"]:
        df = predictions[(predictions.target == target) & (predictions.method == f"hidden_{target}")].copy()
        df["rate_error"] = (df.probability - df.observed_rate).abs()
        for r in df.sort_values("rate_error", ascending=False).head(12).to_dict("records"):
            r["problem"] = records[r["index"]]["problem"]
            error_cases.append(r)
    (OUT / "high_error_cases.json").write_text(json.dumps(error_cases, ensure_ascii=False, indent=2))
    print(json.dumps({"specificity": specificity, "figures": [str(p) for p in FIG.glob('*.png')]}, indent=2))


if __name__ == "__main__":
    main()
