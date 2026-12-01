# CS467：当前研究状态

更新：2026-12-01。这是唯一当前研究入口；具体条件与数字由链接的 protocol／结果文件提供。历史查 [实验索引](research/inventory.md)，长期规则查 [AGENTS.md](AGENTS.md)。

## 问题与当前设置

**用较少评测计算，估计固定 checkpoint 在相关、未测 benchmark／subset 上的实际得分。** 用少量已有官方成败训练 predictor；目标题允许冻结 solver 做 prefill，省去完整生成和评分。逐题输出概率，平均得到预计分数；主指标为预先固定题集上的 score MAE，NLL／Brier／AUROC 帮助解释结果。

当前先做 Qwen3-1.7B 的 non-agentic 任务：既有 MMLU-Pro／GPQA 知识推理题，加入 CRUXEval-output 和 MBPP+ 代码题。IFEval／IFBench 保留为行为迁移压力测试。Checkpoint 选择、训练数据选择是动机；当前实证针对一个冻结 checkpoint。Agentic／逐轮预测暂缓，文献保留。

**12/1 范围纠正：新增 benchmark 要与原套件共同比较。** 已完成代码实验有两部分：把旧知识 head 直接预测代码题，以及用相同 256 条代码标签比较 pooled／独立 heads／MoE；该遗漏已由 [联合比较](experiments/task_information/benchmark_specific/score_confirmation/joint_suite/RESULTS.md) 补齐：原知识与代码共 2,439 标签，四类任务共 1,955 道 query。

## 保留方法与关键发现

保留参照是原知识 pooled logistic＋原代码 pooled logistic 的组合；联合 score MAE 3.70 pp。独立 heads、MLP、MoE 为对照，保留来源正确率／目标 support 正确率及同预算直接抽样。Solver 始终遵循各 benchmark 官方 policy；predictor 沿用已完成的统一读取方式，不重开新格式／special-token 分支。

| 发现 | 实际观察与证据 |
|---|---|
| 原任务与代码共同评测已完成 | 相同 2,439 标签，新拟合独立 heads／三专家软 MoE／五专家软 MoE 的 NLL 选择 MAE 为 4.09／4.58／4.72 pp；score 选择为 3.93／4.71／4.72。五专家的硬路由诊断为 3.37 pp；GPQA 平均约 20% 软权重分给代码专家。[联合报告](experiments/task_information/benchmark_specific/score_confirmation/joint_suite/RESULTS.md) |
| Prefill 有成败信号 | 同域 1.7B 留题 NLL 0.6178、AUROC 0.700；完整回答后状态融合 NLL 0.5795。64／128 token 的早期执行未稳定超过原 prefill。[信息与执行诊断](experiments/task_information/full_task_history/RESULTS.md) |
| 知识推理新题上 logistic 保持强参照 | 独立新 396 题，GPQA＋physics 等权 score MAE：NLL 选参 logistic 1.02 pp，MoE 2.98 pp；另列 broad 子集。旧题上与各领域的变化见报告。[新题确认](experiments/task_information/benchmark_specific/score_confirmation/moe_confirmation/RESULTS.md)、[匹配选参](experiments/task_information/benchmark_specific/score_confirmation/selection_control/RESULTS.md) |
| 主指标与 dev 选参损失要区分 | 按 dev score MAE 选参没有稳定胜过 NLL。来源 dev 上更好的 aggregate 误差未稳定迁移到不同题集；两种选择结果均保留。[读取与选参](experiments/task_information/benchmark_specific/score_confirmation/RESULTS.md) |
| 代码题补充了不同的成功机制 | 官方全量分数：CRUXEval-output 34.50%（276/800），MBPP+ 50.26%（190/378）。相同 256 条代码标签，独立／pooled／MoE 在留出代码题上的 MAE 为 6.57／6.04／6.53 pp；各题集 support 正确率 3.73 pp。[代码比较](experiments/task_information/benchmark_specific/score_confirmation/code_transfer/RESULTS.md) |
| 两代码专家主要实现题集分流 | Gate 对题集分类 100% 正确，平均约 99.7% 权重给对应专家，MoE 接近独立 heads。此设计的 gate 学题集身份，尚未检验按成败联合训练的共享专家机制。[诊断](experiments/task_information/benchmark_specific/score_confirmation/code_transfer/fit_code.json) |
| 行为迁移与同域适应差别大 | 知识 head 在 IFEval／IFBench 明显高估；加入本题集标签的结果另列。[零目标标签迁移](experiments/task_information/instruction_transfer/README.md)、[目标标签对照](experiments/task_information/benchmark_specific/RESULTS.md) |

## 当前未决问题与下一步

**来源身份监督的 gate 怎样与“哪个专家更适合估分”区分？** 联合软 MoE 的代码路由接近确定分流，GPQA 上却混入代码专家；硬路由诊断改变了这一偏差。独立 heads 当前比标准软 MoE 更准，知识与代码直接共用一套权重也有取舍。

下一项机制检验应固定现有表示、标签预算与原套件，先用 source 内留来源验证比较来源分类 gate 和根据独立预测误差学习的路由／共享残差，检查能否保住知识估分并降低代码误差。先明确相应假设、预期与最小对照，再决定是否训练；当前未启动新的架构实验。

**当前运行：无。** 联合比较已完成，CPU 权重重放、split 与聚合核查见该目录的 verification；全部 query 属于此前已看面板，此轮记作回归比较。

## 按需入口

- [实验索引](research/inventory.md)：旧实验的条件、结果与证据；包含 SFT、蒸馏、扩量、stability、reader、prefix 与主动评测，不重复启动。
- [文献](research/literature.md)：paper 方法与证据，含 EarlyEval／Doomed；实验决策以本页为准。
- [成稿清单](final_report/REVISION_PLAN.md)：课程要求与结果整合；现有 PDF 仍为 11/6 初稿。
- [数学定义](final_report/PROBLEM_FORMULATION.md)：逐题概率、得分误差、抽样与成本。

暂停的 8,000 题／9B 扩量、hinted pilot、逐题 frontier-LLM 与 agentic 支线继续保留原状态。
