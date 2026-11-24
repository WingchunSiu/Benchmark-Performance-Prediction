# Final report：尚待完成的工作

更新：2026-11-24（动机与范围表述）。这里只维护成稿任务。研究结果与下一步状态统一见 [RESEARCH_NOTES.md](../RESEARCH_NOTES.md)，不在这里再维护一套实验计划。

**成稿首要要求：Abstract／Introduction 必须明确写出研究入口中的核心问题与动机——不完成目标模型的整次推理，预测一道具体题对它的难度；用这种逐题能力支持低成本评测与难度合适的训练数据选择。方法选择与结果叙述都服务于这个问题，承接 proposal／midterm 的已有进展。**

**动机写法：先说明为什么需要知道模型能力，以及获得这些信息为什么要花钱。** 选择模型、比较 checkpoint、确定训练内容，都需要了解模型在目标任务上的表现；逐题完整生成与评分会重复消耗计算。引出问题：能否用作答前的低成本信息，预测模型在新题上的成功可能性，并估计整套题的表现？本文深入研究低成本能力评测这一类方法，具体检验其信息、可靠性、泛化和成本。了解模型能力还可支持训练数据选择、训练收益预测和 routing，这些下游用途保留为研究动机；当前实证重点放在评测。效果与成本分别用实测结果说明。

**Benchmark 的双重作用：验证预测方法，同时检验其直接应用。** 用实际作答结果检验预测质量，并衡量用较少推理估计 benchmark 表现的准确性与成本。由此说明能力预测在评测过程本身就有用途，且可为后续模型和训练决策提供信息。拟合与检验按既有协议划分，预测分数与正式实跑分数分别报告。

**范围写法：主场景是题目条件完整给出的数学、知识与推理任务。** 长时交互任务中的新观察、工具反馈和后续决策，在当前预测时尚不可见，因此不把预测这类任务的最终成败写成本文卖点。讨论按可获得的信息说明这一范围；区分长篇推理与需要不断获得新信息的交互任务。该判断不写成已经验证的 long-horizon 负结果。

## 写作原则：发布会

**论文围绕最强且有证据支持的贡献组织，主动讲清它的价值。**

1. **优势优先。** 确定最有说服力的贡献和对应证据，再选择正文结构、图表与篇幅。
2. **论证驱动。** 按研究问题、方法和证据组织内容，省去“先做了什么、后来又试了什么”的过程叙述。
3. **直接表达。** 避免“遗憾的是”“仅”“仍明显落后”“效果有限”等自我削弱措辞；用具体观察、数值和适用条件表达结果。
4. **评价服务目标。** 选择与实际用途、核心论点一致的评价维度和公平对照，明确标签预算、监督信息、成本与执行条件。事后新增的评价口径标明探索性质，保留原有主要比较。
5. **权衡有依据。** 当结果存在取舍，解释有证据支持的目标差异、资源选择和适用范围；把原因假设与实测发现分开。
6. **优势主动说明。** 正文、图注和表注直接写出结果支持哪项贡献，并交代必要的比较条件。
7. **每个实验承担论证职责。** 写清它回答的问题、关键对照和支持的结论；移除与论证无关的过程细节。完整记录留在仓库，正文保留影响主结论的比较及课程要求的误差分析。
8. **开场抓住主线。** Abstract／Introduction 使用“问题 → 缺口 → 思路 → 最硬的结果”，以最终系统和最终证据为中心。
9. **结论强化记忆点。** 回扣已经建立的贡献、实证发现和应用价值；讨论中的必要范围说明放在相关结果处，不在结尾突然改写论文主张。

当前 `main.tex` / `main.pdf` 是 **11/6 初稿**，未整合后来的官方评测、两个 solver 的扩量、非线性方法和强 assessor。已有 PDF 的六页正文检查只适用于该初稿。

## 完成状态

| 要求 | 当前状态与剩余动作 |
|---|---|
| 5–6 页正文，参考文献另计 | 初稿满足；重写后重新编译、计页、渲染检查 |
| Abstract / introduction / conclusion | 围绕已有主线与最终证据更新；目标无需重新定义 |
| Dataset and evaluation | **用户 11/20 决定：正文优先 MMLU-Pro 及相近数学／知识／推理套件，IFEval／IFBench 降为次要压力测试。** 早期 custom-protocol 结果单列；写清各套件、split、单次/多次标签、权重和测试重用。GPQA-Diamond 可作为冻结方法后的候选新题源，但需先固定官方 prompt／scorer／policy 并重新取得目标结果；Marin traces 不是核心 target 标签。未完成的 GPQA／MATH500 工作不得写成已有证据 |
| 原方法与 baselines | 保留 pooled logistic、constant、length、TF-IDF；具体参数及选择规则引用原 protocol |
| 一个超过线性的新方法 | **课程硬要求（用户 11/20 确认）：**必须是新方法或 substantive midterm refinement，超过 linear classifier 且不只是调超参。按用户确定的 **MMLU-focused 成稿口径**，当前选 **benchmark-specific MLP**：三套 MMLU 宏平均 NLL／MAE 为 **0.6629／6.16 pp**，logistic 为 0.6561／6.17 pp；R-Drop 为 0.6684／6.68 pp，LightGBM 为 0.6726／6.97 pp。此选择是 query-informed 的报告优先级调整，不冒充预注册确认。LightGBM 保留为对照及 IF 常数预测诊断；R-Drop 没有稳定增益。其他 bilinear、MoE、domain experts、token readers 紧凑汇总。无需仅为满足形式要求再开架构实验 |
| 方法与 dev 选择过程 | 写清输入→特征→输出、目标函数、超参数、dev 选择及其测试结果；说明 final nonlinear method 针对 midterm 的哪项限制而设计，实际是否克服以结果为准；负结果同样保留 |
| Comprehensive experiments | 整合两个 solver 的覆盖/扩量证据和 1.7B 的 660 新题；80 题强 LLM 作为已看套件诊断，不能替代确认集 |
| Discussion / manual error analysis | 11/6 的旧 head review 已完成；**当前 2100-label 系统仍需新的代表性人工例子分析** |
| Related work | 已有论文来源保留；成稿时更新直接相关比较，包括 prompted/correctness assessors。PCL 与 SOAR 属于近期讨论过的 curriculum 应用文献，是否收入依最终篇幅决定 |
| 可复现交付 | 整理代码、配置、数据来源、远端产物访问与命令；分享范围/访问方式仍需实际落实 |
| 最终检查 | 核对表格与原聚合文件、引用、页面与图，更新 document verification，再导出最终版 |

## 成稿材料入口

- [Midterm](../midterm_report/main.tex)：原任务、历史数据、基础方法和旧 error analysis。
- [官方覆盖](../experiments/coverage_readouts/official_coverage/FINDINGS.md)：mixed 训练的正负结果，两个 solver。
- [分领域 experts](../experiments/coverage_readouts/domain_experts/FINDINGS.md)：新的 covered-domain 确认、简单基线和 nonlinear 比较。
- [学习曲线](../experiments/coverage_readouts/training_scale/FINDINGS.md)：600/1200/2100 标签、容量与 loss/score 区别。
- [Bilinear](../experiments/coverage_readouts/nonlinear_heads/DESIGN.md) / [MoE](../experiments/coverage_readouts/moe/FINDINGS.md)：完整的新方法与负结果。
- [Benchmark-specific LightGBM／R-Drop](../experiments/task_information/benchmark_specific/RESULTS.md)：全量训练、dev 选参、nonlinear 候选及 IF 常数预测诊断。
- [660 题信息通道比较](../experiments/task_information/information_channels/FINDINGS.md)：semantic、hybrid、MLP/mean/attention、新题确认和主要跨学科误差。
- [80 题 strong assessor](../experiments/task_information/llm_assessor_pilot/FINDINGS.md)：排序、概率尺度、输入历史与实测 API 成本。
- [数学说明](PROBLEM_FORMULATION.md)：既有统计定义与推导，写作时选用。
- [旧人工分析](DEVELOPMENT_REVIEW.md)：只代表当时的 predictor，不代替最终系统分析。

保留已有七项诊断关注点，在讨论中用证据对应；不为每一点新增实验。
本清单不授权重启扩量、修改官方题目/评分或用测试组逐个挑方法。
