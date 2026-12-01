# 知识与代码任务的联合比较

完成：2026-12-01。固定 Qwen3-1.7B，复用原官方运行，CPU 拟合；没有新增 solver 生成或评分。本轮全部 query 在此前已评测，属于联合回归比较。

## 主要结果

把原数学／化学／工程标签和新增 CRUXEval-output／MBPP+ support 合成相同的 **2,439 标签**（2,207 train＋232 dev），共同评测 1,955 道留出题。主指标为四个固定 benchmark family 的整组 score AE 等权平均；MMLU 和 GPQA 各自合并旧、新两个不重叠面板。单位均为百分点。

| 方法 | Dev NLL 选参后的 score MAE | Dev score MAE 选参后的 score MAE |
|---|---:|---:|
| 共用 logistic（五来源等权） | 10.974 | 5.627 |
| 共用 logistic（按题数加权） | 5.610 | 6.265 |
| 三个独立 heads | 4.087 | 3.925 |
| 三专家软 MoE | 4.576 | 4.708 |
| 五专家软 MoE | 4.719 | 4.719 |

保留旧知识 logistic（NLL 选参）＋旧代码 pooled logistic，联合 MAE **3.700**；两者共用本轮全部已购买标签池，但各自使用原来的 scaler／拟合。按领域直接使用 support 正确率为 **6.851**。

共享一套线性权重会产生知识与代码估分的取舍；显式分工优于本轮强制共用权重的结果。标准软 MoE 接近独立 heads，没有获得比独立 heads 更低的联合误差。来源平衡也影响结果：等权来源的 NLL 选参 pooled 在 GPQA 上预测 54.55%，按题数加权版本预测 36.96%，实际为 28.19%。

## 各题集预计分与实跑分

这是 predictor query population 的分数；CRUXEval／MBPP+ 的全量官方分数仍为 34.50%／50.26%，其中包含已购买的 support 题。

| 方法 | MMLU 586 题 | GPQA 447 题 | CRUXEval 672 题 | MBPP+ 250 题 |
|---|---:|---:|---:|---:|
| 官方实跑 | 48.12% | 28.19% | 34.38% | 48.00% |
| 原知识 head＋原代码 pooled | 46.48% | 27.12% | 36.93% | 57.53% |
| 共用 logistic／NLL | 53.29% | 54.55% | 37.30% | 57.45% |
| 共用 logistic／score | 46.51% | 39.49% | 35.96% | 56.01% |
| 共用 logistic 按题数／NLL | 51.69% | 36.96% | 36.39% | 56.09% |
| 独立 heads／NLL | 45.82% | 29.54% | 37.10% | 57.97% |
| 独立 heads／score | 45.82% | 29.54% | 36.45% | 57.97% |
| 三专家软 MoE／NLL | 49.79% | 30.08% | 37.13% | 59.98% |
| 三专家软 MoE／score | 45.79% | 32.80% | 36.51% | 57.76% |
| 五专家软 MoE／NLL＝score | 45.86% | 32.91% | 36.51% | 57.76% |
| 五专家硬路由诊断 | 47.07% | 27.79% | 36.45% | 57.97% |

## 专家有没有发挥作用

三专家分别使用知识、CRUXEval、MBPP+ 训练题；五专家将知识进一步分为化学、工程、数学。专家拟合最终成败，gate 拟合来源身份。所有新方法共享同一个仅由 train 拟合的 scaler，专家正则和 gate 正则按 source dev 独立选取；独立 heads 各有自己的正则选择。详见 [protocol](protocol.json)。

- 代码题分流很明确：五专家在 CRUXEval／MBPP+ 上分别给相应专家约 99.50%／99.21% 平均权重。它们的收益主要来自把不同任务交给不同预测头。
- GPQA 是重要差别：五专家把平均 4.27% 权重给 CRUXEval、16.09% 给 MBPP+；其中 MBPP+ 专家在 GPQA 上的平均预测是 56.34%。这种权重会参与抬高混合预测。
- 数学上，`p(y|h)=Σ_k g_k(h) p_k(y|h)`。本轮 `g_k` 监督是来源身份，因此优化的是来源分类；它没有直接优化“哪个专家在未见来源上估分最准”。新来源的 gate 权重与专家适用性是接下来的机制问题。
- 预先保留的同专家硬路由诊断将五专家总体 MAE 从 4.719 降到 3.374，GPQA 预测从 32.91% 变为 27.79%。这是同一固定权重的路由对照；当前结果仍保留标准软 MoE 为主要 MoE 比较。
- 简单增加专家数没有带来标准软混合的改善：三／五专家 NLL 选择 MAE 为 4.58／4.72。MBPP+ 仍是独立 heads 和 MoE 的主要估分偏差来源。

## 与事先预测的比较

事先预计代码 gate 仍接近确定分流、MoE 与独立 heads 的代码平均误差相差约 1 pp；实际三专家 NLL 选择的差为约 1.02 pp，score 选择约 −0.08 pp。五专家在代码上同样集中路由。新增的判断依据是：GPQA 中代码专家的软权重影响预测，而五来源等权训练的 pooled 会明显高估 GPQA。此次没有预先承诺 pooled 在知识与代码间的取舍方向。

## 条件、成本与复现

- Source train／dev 共 2,183 条知识标签，代码各 96 train＋32 dev；GPQA 没有自身训练标签。原始 split 与所有 query 身份保持不变。
- 主要评价：MMLU 586、GPQA 447、CRUXEval 672、MBPP+ 250。原 old637／fresh396 的套件误差保留在 `evaluate.json/continuity`，所有原 cohort 单独报告。
- IFEval／IFBench 的原行为压力测试保留在原报告；本轮共同拟合／评测的新增矩阵是上述四个 family。
- 新 fitting 为 56 次确定性 CPU 拟合，20 个锁定向量；拟合约 8.72 秒，evaluate 约 2.16 秒（不含 Modal 启动）。没有新增 GPU、solver 生成、评分或标签。
- 权重重放、原产物哈希与 support／query 检查见 `verification.json`；完整选择、路由与原始聚合指标见 `fit.json`／`evaluate.json`。原始数组和模型保留在 Modal `/work/joint_suite`，本地没有复制。
- 单次固定 support；paired bootstrap 是固定权重和题集组成下的 query 重采样。与既有 frozen 组合的比较同时包含 scaler、训练加权与拟合差异，报告中据此区分。

```sh
modal run experiments/task_information/benchmark_specific/score_confirmation/joint_suite/run_joint.py --stage pipeline
modal run experiments/task_information/benchmark_specific/score_confirmation/joint_suite/verify_joint.py
python3 experiments/task_information/benchmark_specific/score_confirmation/joint_suite/build_report.py
```
