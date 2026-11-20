"""Build a short Chinese report and a scientific learning-curve figure from aggregates."""
import json
from pathlib import Path

import numpy as np

LOCAL = Path(__file__).resolve().parent


def build():
    result = json.loads((LOCAL / "evaluate.json").read_text())
    fit = result["fit"]["conditions"]
    metrics = result["metrics"]
    full = next(name for name in fit if name.startswith("n8000_"))
    fresh = metrics["fresh_test"]
    baseline, expanded = fresh["original_two"], fresh[full]
    lines = ["# 固定 Qwen3-8B 的数据扩量实验", "", "2026-11-01。", "",
             "8,000 道训练题：3,250 道 GSM8K、1,500 道 Level 1–2 MATH、3,250 道 Level 3–5 MATH。保留原 2,396 题，新增 5,604 题，全部来自官方训练 split。MATH 仍只包含原来的五个训练主题。",
             "", "学习曲线每题只使用一次作答；旧题取原记录的第一次作答。新增题由同一个固定 8B solver、相同提示词和采样策略作答。旧的 2,396 题／每题两次模型作为单独参照，不将题数、标签数和模型混在一起。",
             "", "## 新的 500 题测试", "", "五组各 100 道新题、每题四次作答。题目来自之前使用过的数据源，但与已有训练、开发、测试及 pilot 的规范化文本不重复。所有 head、开发集选择和预测在新测试评分前锁定。", "",
             "| 模型 | 新测试五组等权 NLL | Brier |", "|---|---:|---:|"]
    for label, name in [("原 2,396 题／每题两次", "original_two"), ("原 2,396 题／每题一次", "original_one"), ("扩至 8,000 题／每题一次", full)]:
        m = fresh[name]
        lines.append(f"| {label} | {m['equal_group_nll']:.5f} | {m['equal_group_brier']:.5f} |")
    lines += ["", "## 控制组成的学习曲线", "",
              "各规模是同一 8,000 题池的嵌套、按来源／主题／难度近似同比例子集，不根据成败采样。较小规模各有三个固定抽样种子；8,000 题因成员相同只拟合一次。每个子集单独拟合标准化，并仅用原数学开发集选 C。表中三个种子取 loss 平均，不是模型集成。", "",
              "| 训练题数，每题一次 | 新测试五组 NLL | 新测试四组数学 NLL | 旧九组 NLL |", "|---:|---:|---:|---:|"]
    sizes, all_means, math_means, all_std, math_std = [], [], [], [], []
    for size in [1000, 2396, 4000, 8000]:
        names = [name for name in fit if name.startswith(f"n{size}_")]
        all_values = [fresh[name]["equal_group_nll"] for name in names]
        math_values = [np.mean([v["nll"] for group, v in fresh[name]["groups"].items() if group != "arc_challenge"]) for name in names]
        older = np.mean([metrics["historical_broader_test"][name]["equal_group_nll"] for name in names])
        lines.append(f"| {size:,} | {np.mean(all_values):.5f} | {np.mean(math_values):.5f} | {older:.5f} |")
        sizes.append(size); all_means.append(np.mean(all_values)); math_means.append(np.mean(math_values))
        all_std.append(np.std(all_values)); math_std.append(np.std(math_values))
    lines += ["", "## 逐组结果", "", "| 新测试组 | 实际成功率 | 原模型 NLL | 8,000 题 NLL | 原模型预测 | 8,000 题预测 |", "|---|---:|---:|---:|---:|---:|"]
    for group, base in baseline["groups"].items():
        current = expanded["groups"][group]
        lines.append(f"| {group} | {base['observed']:.1%} | {base['nll']:.5f} | {current['nll']:.5f} | {base['predicted']:.1%} | {current['predicted']:.1%} |")
    lines += ["", "## 配对比较", ""]
    for name, value in result["fresh_comparisons"].items():
        lo, hi = value["paired_question_ci95"]
        lines.append(f"- `{name}`：NLL 差值 {value['difference']:+.5f}，95% 区间 [{lo:+.5f}, {hi:+.5f}]。")
    lines += ["", "差值为负表示 8,000 题模型更好。区间在每个测试组内重采样整题，固定已训练模型；与三个 2,396 题子集的比较使用三个模型的逐题 loss 平均，不包含全部训练集抽样不确定性。",
              "", "旧九组和第一数学测试已被研究过，只作探索性回归比较。原 baseline 的旧九组 NLL 必须复现为 0.3052666。不能把旧 2,396 题与新 8,000 题之间的全部差异归因于数据量，因为两者组成和每题作答数也不同。",
              "", "完整参数选择、逐组统计和校验值见 `fit.json`、`evaluate.json`。所有原始记录、向量、模型和逐题预测保留在 Modal `/runs/cs467-predictor-scale-20261101-v1`。"]
    (LOCAL / "RESULTS.md").write_text("\n".join(lines) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
        for axis, means, spread, title, base in [
            (axes[0], all_means, all_std, "Fresh test: five groups", baseline["equal_group_nll"]),
            (axes[1], math_means, math_std, "Fresh test: four math groups", np.mean([v["nll"] for g, v in baseline["groups"].items() if g != "arc_challenge"]))]:
            axis.errorbar(sizes, means, yerr=spread, fmt="o-", capsize=4, label="One outcome per question")
            axis.axhline(base, color="gray", linestyle="--", label="Original 2396 / two outcomes")
            axis.set(title=title, xlabel="Distinct training questions", ylabel="Equal-group NLL (lower is better)")
            axis.grid(alpha=.2); axis.legend(fontsize=8)
        fig.savefig(LOCAL / "learning_curve.png", dpi=170)
        plt.close(fig)
    except ImportError:
        pass
    print(json.dumps({"fresh_baseline_nll": baseline["equal_group_nll"], "fresh_8000_nll": expanded["equal_group_nll"],
                      "comparisons": result["fresh_comparisons"]}, indent=2))


if __name__ == "__main__": build()
