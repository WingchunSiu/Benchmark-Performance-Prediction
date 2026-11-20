# CS467：当前研究状态

更新：2026-11-19。这是项目唯一的当前研究入口；按结果更新现有条目，不再追加并列的“新主线”。具体数字、配置和复现命令以链接的实验文件为准。

## 核心问题与动机——最高优先级

**给定一道具体的题和一个目标模型，在不让模型完成整次推理／作答的情况下，判断这道题对它到底难不难。当前用指定作答条件下的成功概率来刻画这种难度。难度针对这个模型，而不是人的难度评级或题库的平均难度。**

**核心价值：在支付完整生成与验证成本之前，获得对目标模型逐题能力的判断。** 直接用途是：对新题集逐题预测并汇总，降低评测成本；根据目标模型的能力选择难度合适的训练题，包括 synthetic tasks。同一个逐题预测能力应面向不同 benchmark、训练题库和其他新题来源，泛化与少量新数据适应都要实测。

**过去的表现提供事实依据，但它只是可能的证据来源；不规定必须用历史记录作为推理输入，也不规定必须采用监督预测头。Hidden state、linear head、task reader、显式历史和其他先验都是待检验的方法选择，不能替代问题定义。** 当前 1.7B／8B 实验用于研究这一能力，成本价值按未来目标模型的实际用途判断。

这是 [10 月 proposal](proposal/main.tex) 中训练数据选择／采样预算动机与 [midterm](midterm_report/main.tex) 中低成本 capability evaluation 的延续。方法从独立适配的 decision model 转向冻结模型的小预测头；11 月转用固定官方 MMLU-Pro 协议。保留这些已完成的进展；后续局部探索服务于上述目标。

当前保留的基线：官方完整 prompt → 冻结 solver 的最后位置、最终归一化 hidden state → 训练集标准化 → L2 logistic head → 成功概率。每个 solver 用自己的标签、表示和 head；不使用生成后的答案或推理状态。新方法围绕完整题目、目标模型历史和 solver 表示的实际信息增益比较，见下方当前实验设计。

## 已有证据：从这里承接

| 证据 | 保留的结论与来源 |
|---|---|
| Midterm：固定 8B、2,396 数学训练题×2 次 | 同预算 796 题时 mixed 相比 GSM8K-only，九组 NLL 0.452→0.316；full final-layer 为 0.305。AIME 排序有用但概率偏高。见 [midterm](midterm_report/main.tex)、[可复用基线](predictor/README.md)。这是早期 custom 协议。 |
| 官方 MMLU-Pro：1.7B／8B，各 700 math＋chemistry＋engineering | 已完成 mixed 覆盖、600/1200/2100 学习曲线、低秩／MLP／MoE／experts、层与 token-reader 比较。近期保留 pooled final-layer linear；方法更复杂没有稳定总体收益。见[实验索引](research/inventory.md)。 |
| 660 新题确认：1.7B | 原 head NLL 0.6773，domain constant 0.6993；subject-score MAE 9.59 pp，covered／held-out 分别 2.77／11.86 pp。测试过 semantic encoder、拼接、mean／attention reader。见[信息通道结果](experiments/task_information/information_channels/FINDINGS.md)。 |
| 行为类型迁移：1.7B | 冻结数学／知识 head 对 IFEval／IFBench 的 AUROC 为 0.516／0.523；实际 strict 69.69／18.00%，预测 83.74／80.75%。见[官方迁移](experiments/task_information/instruction_transfer/README.md)。 |
| 11/19 既有行为方法比较 | 已测 TF-IDF、ModernBERT frozen／LoRA、近邻／RBF、TabICL 等。IFBench 128 标签下 TF-IDF NLL／AUROC 0.387／0.756，IFEval 无同样收益，跨来源概率迁移弱。见[完整结果](experiments/task_information/method_comparison/README.md)。约束 ID-only 是自行提出的支线，已停止推进。 |

1.7B／8B 都已完成原 2,100-label 学习曲线。11/13 后的新 reader／行为任务只测过 1.7B。历史结果、失败方法和原始评分继续保留；不把已完成比较重复列为待办。正式 benchmark 的题目、prompt、生成与评分遵循固定官方版本；历史 custom 结果单列。

## 最新完成：完整题目与历史比较

- **状态：训练、评分和核验已完成。** 一张 A100，复用已有 solver outcomes；没有新 solver rollout 或逐题 LLM API 调用。72 次小 reader 拟合、240 个预测向量，10 项核验通过。
- **结果入口：**[完整结果与三组图](experiments/task_information/full_task_history/RESULTS.md)、[逐条件指标](experiments/task_information/full_task_history/evaluate.json)。原始产物保存在 Modal 的 `/runs/cs467-general-task-prediction-20261119-v1/execution`；不重复启动已完成的训练。
- **共同数据：**2,015 MMLU train、168 source-dev、每个 IF 来源 128 support。原 2,100／180 中有 85／12 条与保留的 legacy query 重合，已从未来拟合清单排除；全部 query 保留。六套共 3,157 query：MMLU covered 600、subject shift 512、八学科 660、IFEval 413、IFBench 172、legacy 四组 800。
- **检验：**source-outcome 训练的全文 encoder、task reader、task＋history reader、再加入 solver 表示的融合，对照同数据的 constant／solver linear／全文 TF-IDF／文本 linear。比较 source-only、加入两类 IF、留出一类再加入 0/8/32/128 标签；三固定 support 顺序／训练种子。
- **选择与评分：**source dev 选 encoder epoch、正则与 reader 停止点；query 标签在所有预测保存后统一评分。逐套报告 NLL、族内 AUROC、分数偏差／MAE、校准、成本和负结果。所有 query 都已看过，属于 regression/development 证据。
- **唯一配置：**[protocol.json 的 execution_round](experiments/task_information/full_task_history/protocol.json)。[预检](experiments/task_information/full_task_history/preflight.json)记录数据审计；训练阶段的实际清单见[prepare_execution.json](experiments/task_information/full_task_history/prepare_execution.json)。18 项输入／记忆自泄漏检查已通过。
- **本轮判断：**source-only solver head 在三套 MMLU-Pro 的 NLL 仍最强（0.618／0.655／0.673）。全文＋history＋solver 为 0.637／0.659／0.673；IFEval 融合 NLL 降至 0.622，但 AUROC 0.501。加入 IF 标签后 IFBench 改善伴随其他组退化；显式历史没有稳定总体增益。保留现有 head，不选总体替代者；后续先讨论这些信息比较的结论，不自动加大 head 或扩量。旧 8B 九组结果继续保留。

## 轨迹监督探索（独立 worktree）

- 检验历史作答的内容，而不是再比较纯 0/1 的 LoRA 和冻结 head。先做两种不同的学习问题：[assistant-token SFT＋联合目标](experiments/task_information/trajectory_supervision/protocol.json) 更新评估副本；[行为子类边缘化](experiments/task_information/trajectory_supervision/modes_protocol.json) 不更新模型权重，让预测器区分同为成功或失败的不同作答模式。每组保留题目–轨迹配对打乱对照。
- 复用 Qwen3-1.7B 的 2,015 道 MMLU 训练题、168 道开发题、每类 IF 的 128 道支持题和原六套回归题。目标 solver 保持不变；不补跑作答。新题输入仍为完整 prompt 和既定 policy，候选不读新题输出。两轮均为探索性重放，不替代最新已完成的主比较。
- [阶段结果](experiments/task_information/trajectory_supervision/RESULTS.md)：真实轨迹的行为子类比打乱子类更可预测，但三个官方 MMLU 回归集逐题 NLL 与 AUROC 都退步；source-only 的 IF 概率改善未带来明确排序增益，加入 IF 支持后也不稳定。Assistant-token v2 通过因果边界检查，收到 Modal 取消信号后按同一注册重启，尚无查询结果。

## 研究与操作约束

- 七项持续检查：**特征；失败比例与任务覆盖；过拟合／选择；分布变化；校准；标签与 policy 一致性；不确定性与测试重用。** 它们用于检查观察，不是七条并行研究线。
- subset baseline、8,000 题扩量、9B math/SWE 的未完成部分仍暂缓。逐题 frontier-LLM 扩展已取消，未发 API 请求；原 80 题 pilot 保留在索引中。Synthetic curriculum／safety／agentic 是应用背景，不自动启动新支线。
- 原始题目、输出、特征与权重放 Modal；本地保留代码、配置、聚合结果和必要图。最多两个项目 GPU，优先 A100-80GB 或更高；不使用 subagent。更多约束见 [AGENTS.md](AGENTS.md)。
- [实验索引](research/inventory.md)按需回查，含完成／部分完成／设计项；历史目录中写的 “current／next” 不构成当前行动指令。
- [Final report 修订清单](final_report/REVISION_PLAN.md)只管理 5–6 页成稿；当前 PDF 仍是 11/6 初稿。人工分析、结果整合与相关工作待更新。[数学说明](final_report/PROBLEM_FORMULATION.md)记录逐题概率、平均分和重复采样的关系。
