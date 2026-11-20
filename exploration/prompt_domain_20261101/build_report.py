"""Readable paired-format results from aggregate statistics only."""
import json
from pathlib import Path

LOCAL = Path(__file__).resolve().parent


def build():
    result = json.loads((LOCAL / "evaluate.json").read_text())
    stats = result["group_metrics"]
    names = {"final_logistic": "原 final head", "layer24_logistic": "原 layer24 head",
             "lda": "LDA", "lda_calibrated": "开发集校准后的 LDA"}
    lines = ["# 泛化误差：提示格式与题目内容的配对诊断", "", "2026-11-01。冻结所有 predictor，不使用本批标签训练或选模型。", "",
             "96 道基础题：自由回答数学、ARC 科学、MMLU 数学、MMLU 科学各 24 道。MMLU 数学和科学使用同一选择题模板；题目取官方 validation split，本项目只作诊断评估。",
             "", "每题的 original 条件和变体都重新生成四次作答，同一基础题共用采样种子。wording 只交换首句 Solve/Answer，保留题干、选项、答案要求。numbered 将选择题 A–D 改为 1–4 并明确请求选项编号，选项内容与顺序不变；这是输入／输出格式的联合变动。真实成功率对每个条件重新测量。", "",
             "## 预测与实测成功率", "", "| 题目组 | 条件 | 实测 | 原 final | 原 layer24 | LDA | 校准 LDA |", "|---|---|---:|---:|---:|---:|---:|"]
    for group in sorted(stats):
        for variant in ["original", "wording", "numbered"]:
            if variant not in stats[group]["final_logistic"]: continue
            actual = stats[group]["final_logistic"][variant]["observed"]
            forecasts = [stats[group][head][variant]["mean_raw_prediction"] for head in names]
            lines.append(f"| {group} | {variant} | {actual:.1%} | " + " | ".join(f"{p:.1%}" for p in forecasts) + " |")
    lines += ["", "## 同一道题的变化", "",
              "下面均为变体减 original。看预测变化是否跟随实际成功率变化，不能只把预测不变当作好结果。误差变化 = 预测变化 − 实测变化。区间按基础题配对 bootstrap，只有 24 题／组，适合定位较大的效应。", "",
              "| 题目组 | Head | 变体 | 预测变化 | 实测变化 | 误差变化 95% 区间 |", "|---|---|---|---:|---:|---|"]
    for group, heads in result["paired_changes"].items():
        for head in ["final_logistic", "layer24_logistic", "lda_calibrated"]:
            for variant, values in heads[head].items():
                dp = values["predicted_success_change"]["mean"]
                dy = values["observed_success_change"]["mean"]
                lo, hi = values["forecast_error_change"]["paired_question_ci95"]
                lines.append(f"| {group} | {names[head]} | {variant} | {100*dp:+.1f} pp | {100*dy:+.1f} pp | [{100*lo:+.1f}, {100*hi:+.1f}] pp |")
    lines += ["", "## 同格式下的 MMLU 题目对照", "",
              "| Head | 条件 | 数学平均预测误差 | 科学平均预测误差 |", "|---|---|---:|---:|"]
    for head, variants in result["same_format_mmlu_domains"].items():
        for variant, values in variants.items():
            lines.append(f"| {names[head]} | {variant} | {100*values['math_forecast_error']:+.1f} pp | {100*values['science_forecast_error']:+.1f} pp |")
    lines += ["", "两组 MMLU 采用相同来源和格式，但题目不同；不能把这当成随机分配领域的因果实验。格式对照也只覆盖这里的措辞和编号，未穷尽所有 prompt style。原始概率用于预测变化；NLL/Brier 按原协议将概率截断到 [0.005,0.995]，完整 loss 见 evaluate.json。",
              "", "所有原题、生成作答、特征及逐题预测留在 Modal `/runs/cs467-prompt-domain-20261101-v1`。模型和预测的校验值在生成及评分前保存。"]
    (LOCAL / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__": build()
