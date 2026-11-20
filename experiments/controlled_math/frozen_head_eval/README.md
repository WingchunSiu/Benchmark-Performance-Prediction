# 先评估原 predictor，再决定训练方向

已完成：500 题、2,000 次作答。原流水线在生成完成后、汇总前中断；随后仅运行 CPU 评分与汇总恢复结果，没有重复生成。结果见 `RESULTS.md`；评分完整性检查见 `quality_summary.json`。后续覆盖面实验已在 11/7 完成，当前工作见 [研究入口](../../../RESEARCH_NOTES.md)。

2026-11-01。按用户要求停下 8,000 题扩量收集，保留已提交记录；当前不拟合新 head。

这里使用已提前预留、尚未评分的 500 道测试题：GSM8K、熟悉 MATH、counting/probability、geometry、ARC-Challenge 各 100 道，每题四次作答。与原训练／开发／测试及 pilot 的规范化题目不重复。来源仍是已有数据集，因此这是新题评估，不是五个全新数据源。

原 2,396 题 final-layer logistic head 是主要对象。旧 layer24 head、LDA 和仅用旧数学开发集校准的 LDA 作为次要诊断。所有权重和校准参数固定，先保存预测校验值，再生成及评分。另有原训练成功率常数基线。

评估单次概率 NLL/Brier、逐组平均概率误差、逐题排序，以及通过单次预测换算的 pass@2/4。与 `../prompt_diagnostic` 的同题格式对照一起，判断问题来自概率校准、领域内容还是输入／答案格式。

`historical_audit.json` 是对旧 1,051 题的补充诊断，不是新测试。它特别保留原 final head 的 AIME／ARC bootstrap 区间和 pass@4，避免误用 mixed head 或 LDA 的失败来评价原 head。

```sh
modal run experiments/controlled_math/frozen_head_eval/remote.py --stage prepare
modal run --detach experiments/controlled_math/frozen_head_eval/remote.py --stage pipeline
modal run experiments/controlled_math/frozen_head_eval/remote.py --stage historical_audit
python3 experiments/controlled_math/frozen_head_eval/build_report.py
```

一次最多一张 GPU；可与一次最多一张 GPU 的格式诊断并行。原题、作答、特征和模型留在 Modal `/runs/cs467-frozen-eval-20261101-v1`，本地只保存代码和汇总。
