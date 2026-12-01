# Final report：成稿清单

更新：2026-12-01。研究现状与实验决策只见 [RESEARCH_NOTES.md](../RESEARCH_NOTES.md)，本页管理成稿要求和材料。

## 核心表述与证据组织

从实际用途切入：了解 checkpoint 在新题集上的能力需要完整生成与评分；研究能否利用 prefill 与少量已有成败，以较低成本估计它在相关未测 benchmark 上的得分。逐题概率是估分的实现方式，**固定题集的 score MAE 是主要应用指标**；NLL／Brier、校准和 AUROC 用于解释。将标签取得、训练和部署成本分别列清。

正文围绕最强的实证发现组织，Abstract／Introduction 使用“问题 → 缺口 → 方法 → 有证据的结果”。训练数据选择、checkpoint 比较和 routing 保留为动机，当前实验范围据实陈述。保留原数学／知识／推理任务，代码题作为新增成功机制；IFEval／IFBench 为次要压力测试。Agentic 逐轮更新放 future work。

最终方法根据完整比较选择。当前 pooled logistic 是参照，MLP／MoE 是已实现的非线性候选。11/20 的 benchmark-specific MLP 成稿选择属于当时证据；代码题上的 pooled 结果也不单独决定全项目方法。最新联合比较状态从研究入口读取。

## 课程要求与交付检查

| 要求 | 当前状态与待办 |
|---|---|
| **5–6 页正文，参考文献另计** | `main.tex`／`main.pdf` 仍为 11/6 初稿；旧六页检查仅适用于该版本。整合后重新编译、计页并逐页渲染检查 |
| Abstract／introduction／conclusion | 根据最终证据更新，明确低成本能力估分的动机、方法和主要结果 |
| Data and evaluation | 写清官方版本、prompt／生成／评分 policy、canonical split、重复标签、来源／目标标签、套件权重；原 custom protocol 单列。GPQA 已有 637 题面板及 396 新题确认，不再写作未完成候选 |
| 原方法和必要 baselines | 描述 frozen prefill → 特征 → 概率 → 预计分数；包括 pooled logistic、独立 heads、来源／support rate；length／TF-IDF 和同预算实跑抽样按对应证据列出 |
| **一个超过线性的新方法或实质 midterm refinement** | 课程硬要求：超过 linear classifier，不能只是调超参。已有 MLP、bilinear、MoE、token-reader／LightGBM 可提供材料；选择与全文问题最相关的一项并如实比较 |
| 训练与选参 | 写清损失、正则、dev 选择及预算；分别报告 NLL 与 score-MAE 选择。区分 retrospective 回归、query-informed 改动和冻结后的新题确认 |
| Comprehensive experiments | 整合原两个 solver 的覆盖／扩量、660 新题、来源到目标迁移、读取对齐、637／396 面板与新增代码评测。新增套件与原套件共同展示，注明不同监督条件 |
| Discussion／manual error analysis | 11/6 review 是旧 head 分析；为最终保留系统补充代表性题目，结合实际错例分析高估、低估、policy／来源差异 |
| Related work | 按方法邻近程度整理 prefill probes、跨来源能力预测和少量标签估分；相关 paper 见文献笔记，避免照实验过程排列 |
| 成本与复现 | 分开报告 source 标签成本、prefill、完整生成／评分与拟合；已有分段计时的边界据实标注。固定代码／数据哈希，说明 Modal 产物访问与命令；分享方式仍待落实 |
| 最终核查 | 表格对原聚合文件；检查引用、单位、suite 权重和测试重用；更新 document verification，生成最终 PDF |

## 证据入口

- [Midterm](../midterm_report/main.tex)：原问题、基础方法和旧人工分析。
- [官方覆盖](../experiments/coverage_readouts/official_coverage/FINDINGS.md)、[新 covered-domain 题](../experiments/coverage_readouts/domain_experts/FINDINGS.md)、[学习曲线](../experiments/coverage_readouts/training_scale/FINDINGS.md)：两个 solver 的覆盖、标签规模和方法比较。
- [完整任务／历史信息](../experiments/task_information/full_task_history/RESULTS.md)、[660 题信息通道](../experiments/task_information/information_channels/FINDINGS.md)：输入信息与 prefill 基线。
- [来源迁移与读取对齐](../experiments/task_information/benchmark_specific/score_confirmation/RESULTS.md)、[独立新题 MoE](../experiments/task_information/benchmark_specific/score_confirmation/moe_confirmation/RESULTS.md)、[匹配 NLL 选参](../experiments/task_information/benchmark_specific/score_confirmation/selection_control/RESULTS.md)：近期知识推理证据。
- [联合知识＋代码比较](../experiments/task_information/benchmark_specific/score_confirmation/joint_suite/RESULTS.md)：同标签池的完整矩阵，独立 heads、pooled 与三／五专家路由对照。
- [CRUXEval／MBPP+](../experiments/task_information/benchmark_specific/score_confirmation/code_transfer/RESULTS.md)：正式代码分数、零代码标签迁移与相同代码标签的共享比较。
- [Benchmark-specific 方法](../experiments/task_information/benchmark_specific/RESULTS.md)、[bilinear](../experiments/coverage_readouts/nonlinear_heads/DESIGN.md)、[MoE](../experiments/coverage_readouts/moe/FINDINGS.md)：非线性候选的具体实现与结果。
- [Strong assessor pilot](../experiments/task_information/llm_assessor_pilot/FINDINGS.md)、[旧人工分析](DEVELOPMENT_REVIEW.md)、[数学说明](PROBLEM_FORMULATION.md)：按最终论证取用。

保留特征、覆盖、过拟合／选择、分布变化、校准、标签 policy 和不确定性的讨论。详细失败记录留在实验报告，正文保留影响结论的比较。
