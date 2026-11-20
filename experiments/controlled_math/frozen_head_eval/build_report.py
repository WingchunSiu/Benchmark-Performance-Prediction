import json
from pathlib import Path

LOCAL = Path(__file__).resolve().parent


def build():
    result = json.loads((LOCAL / "evaluate.json").read_text())
    history = json.loads((LOCAL / "historical_audit.json").read_text())
    current = result["metrics"]["final_logistic"]
    lines = ["# 原 final head 的能力边界评估", "", "2026-11-01。停止扩量训练后，固定原 2,396 题 final-layer logistic head；没有训练或校准新模型。", "",
             "## 新的 500 题", "", "五组各 100 道、每题四次作答。题目从官方测试 split 中提前选出，与已有项目训练、开发、测试和 pilot 规范化文本不重复。来源仍是原数据集，不能称为全新数据源。所有预测在生成和评分前保存校验值。", "",
             "| 测试组 | 平均预测 | 实测成功率 | 预测偏差 95% 区间 | NLL | 成败 AUROC |", "|---|---:|---:|---|---:|---:|"]
    for group, m in current["groups"].items():
        lo, hi = m["forecast_error_ci95"]; auc = m["outcome_auroc"]
        auc_text = "—" if auc is None else f"{auc:.3f}"
        lines.append(f"| {group} | {m['mean_raw_prediction']:.1%} | {m['observed']:.1%} | [{100*lo:+.1f}, {100*hi:+.1f}] pp | {m['nll']:.4f} | {auc_text} |")
    lines += ["", f"原 final head 五组等权 NLL 为 **{current['equal_group_nll']:.5f}**，Brier 为 **{current['equal_group_brier']:.5f}**。", "",
              "| 固定方法 | 五组等权 NLL | Brier |", "|---|---:|---:|"]
    for name, metric in result["metrics"].items():
        lines.append(f"| {name} | {metric['equal_group_nll']:.5f} | {metric['equal_group_brier']:.5f} |")
    lines += ["", "LDA 和 layer24 是其他固定方法；它们的失败不能直接当作原 final head 的局限。", "",
              "## 重复尝试的收益", "", "以下用原 head 的单次预测 p 换算 1−(1−p)^4，比较四次实测中至少成功一次的比例；并非直接训练过 pass@4 的 head。", "",
              "| 新测试组 | 预测 pass@4 | 实测 pass@4 |", "|---|---:|---:|"]
    for group, m in current["groups"].items():
        values = m["pass_at_k"]["4"]
        lines.append(f"| {group} | {values['predicted']:.1%} | {values['observed']:.1%} |")
    lines += ["", "## 已研究过的旧测试：补算结果", "", "这些是历史诊断，不是本轮新测试。", "",
              "| 旧测试组 | 单次预测／实测 | AUROC（95% 区间） | 四次预测／实测 |", "|---|---|---|---|"]
    for group in ["aime", "arc_challenge", "deepmath"]:
        m = history["panels"][group]; ci = m.get("auroc_ci95")
        auc = f"{m['auroc']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
        lines.append(f"| {group} | {m['predicted']:.1%} / {m['observed']:.1%} | {auc} | {m['pass4']['predicted']:.1%} / {m['pass4']['observed']:.1%} |")
    lines += ["", "旧 AIME 的平均单次概率高估约17.5pp，配对题目 bootstrap 区间为[9.6,24.5]pp；换算 pass@4 高估约47.1pp，区间为[35.2,57.6]pp。排序有信息，不等于概率已校准或可直接准确预测重复尝试收益。旧 ARC 的 AUROC 区间很宽，不能凭点估计0.53断言没有信号，也没有证据支持很强的逐题区分。", "",
              "数据不足、概率估计失真、题型／格式变化是不同解释；结合配对格式实验再判断，不能只靠训练题数少于特征维度下结论。扩量数据仍保持停止状态。"]
    if (LOCAL / "quality_summary.json").exists():
        audit = json.loads((LOCAL / "quality_summary.json").read_text())
        groups = audit["groups"]
        lines += ["", "## 完整性检查与下一步", "",
                  "500题、2,000次作答全部生成并保存。原流水线在汇总前中断，随后只恢复CPU评分和评估，没有重复生成。",
                  f"评分检查发现{sum(g['truncated'] for g in groups.values())}次截断、{sum(g['unparsed'] for g in groups.values())}次无法解析（两类可重叠），按既定规则计入结果。另有{sum(g['percent_unit_fixed'] for g in groups.values())}次预先规定的百分号单位修正。ARC的397个规范boxed字母答案与独立字母比较评分全部一致。",
                  "", "当时提出的训练覆盖面对照已在后续[官方覆盖实验](../../coverage_readouts/official_coverage/FINDINGS.md)中检验。当前状态统一见[研究入口](../../../RESEARCH_NOTES.md)。"]
    (LOCAL / "RESULTS.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__": build()
