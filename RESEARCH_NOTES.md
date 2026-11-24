# CS467：当前研究状态

更新：2026-11-24（研究表述与 worktree 合并；归档轨迹监督最终结果）。这是项目唯一的当前研究入口；按结果更新现有条目，不再追加并列的“新主线”。具体数字、配置和复现命令以链接的实验文件为准。

## 核心问题与动机——最高优先级

**给定一道具体的题和一个目标模型，在不让模型完成整次推理／作答的情况下，判断这道题对它到底难不难。当前用指定作答条件下的成功概率来刻画这种难度。难度针对这个模型，而不是人的难度评级或题库的平均难度。**

**首要动机：用更少的评测计算，了解一个模型现在能做什么。** 选择模型、比较 checkpoint 或确定下一步训练内容，都需要了解模型在目标任务上的表现。如果每次判断都要让模型逐题完成推理，再检查答案，就需要反复支付完整作答与评分的成本。我们研究能否利用作答前可获得的低成本信息，预测哪些题对这个模型更难，并估计它在整套新题上的表现。研究价值同时取决于新题预测的可靠性，以及获得这些判断所需的目标模型推理成本。预测质量与成本分别测量，预测分数和实跑的官方分数明确区分。

**研究定位：深入研究低成本能力评测这一类方法。** 在利用便宜信号理解和预测模型表现的多种方法中，我们具体研究：作答前的信息能多准确地反映一个模型会做什么、对新题是否可靠，以及需要多少评测计算。目标模型可以是基座模型，也可以是已经后训练的 checkpoint。了解模型能力可以支持模型选择、训练数据选择、训练收益预测和 routing；这些下游收益共同构成研究动机，当前实证重点放在能力评测。

**Benchmark 评测本身就是直接用途。** 我们既用实际作答结果检验逐题预测，也研究能否以更少的目标模型推理估计 benchmark 表现。同一评测场景同时承担方法验证和应用检验：逐题预测是否可靠、题集分数估计是否准确、需要多少计算，都在这里衡量。用于拟合的结果与用于检验的结果按既有协议划分。

**当前研究范围：优先研究任务条件在作答前完整给出的数学、知识与推理题。** 数学题即使需要较长推理，题目条件也可能已完整给出；我们检验作答前的信息能多好地预测成败。

**后续猜想：把单轮能力预测扩展到 multi-turn／agentic 场景。** 每轮把已有任务上下文、行动与环境反馈作为当时可见的信息，更新对后续完成任务的成功概率。这样可以研究获得新信息后，能力判断如何变化，以及这些判断怎样服务低成本评测与计算分配。长任务在起点的信息有限，是考虑逐轮更新的动机。这里保留为后续研究方向；相关文献与可能的设计见 [agentic 扩展](research/literature.md#agentic-扩展完整系统初始信息与未来轨迹)。

**训练用途：了解模型会什么，可以为选择训练数据和预测训练收益提供依据。** 例如，寻找适合目标模型的训练题，包括 synthetic tasks，并为判断哪些任务还有提升空间提供能力信号。Routing 是另一项下游应用；检验能力理解是支持性的科学问题。当前先解决 non-agentic 新题预测；泛化与少量新数据适应都要实测。

**历史成绩／成败记录是可选证据，问题定义不要求先知道目标模型过去的分数。** Hidden state、linear head、task reader、显式历史和其他先验都是待检验的方法选择，不能替代问题定义。当前 1.7B／8B 实验用于研究这一能力，成本价值按未来目标模型的实际用途判断。

**统一方法：所有题型采用同一套输入构造、训练目标、参数更新流程和推理规则。** 数学、知识、指令题不人工指定不同帮助、辅助监督或专门预测器；若采用端到端训练，各类训练题按同一规则更新共享预测器。架构和训练算法保持开放。允许把完全相同的架构和拟合规则在每个 benchmark 内独立运行，得到 benchmark-specific weights；这属于有标签预算的 benchmark adaptation，不再宣称 zero-label transfer。

**Final 课程硬要求（11/20 用户确认）：**最终必须选择并详细描述一个超过 linear classifier 的新方法或 substantive midterm refinement，不能只是调超参。最终 nonlinear method 可以差于 logistic regression，必须如实比较；已有 MLP、bilinear、MoE、token readers 可以满足形式要求，不为交作业额外编造架构。

这是 [10 月 proposal](proposal/main.tex) 中训练数据选择／采样预算动机与 [midterm](midterm_report/main.tex) 中低成本 capability evaluation 的延续。方法从独立适配的 decision model 转向冻结模型的小预测头；11 月转用固定官方 MMLU-Pro 协议。保留这些已完成的进展；后续局部探索服务于上述目标。

当前保留的基线：官方完整 prompt → 冻结 solver 的最后位置、最终归一化 hidden state → 训练集标准化 → L2 logistic head → 成功概率。每个 solver 用自己的标签、表示和 head；不使用生成后的答案或推理状态。新方法围绕完整题目、目标模型历史和 solver 表示的实际信息增益比较，见下方当前实验设计。

**已完成：全量 benchmark-specific nonlinear 比较。**历史复核发现 global／mixed、IF target-only／cross／adapt、普通 MLP、bilinear、MoE、token readers 已覆盖，因此 V1 在仅注册、未训练后删除 global 和 legacy；V2 锁定 36 向量后修复评分容器初始化，V3 按完全相同实验条件完成，见[协议与结果](experiments/task_information/benchmark_specific/RESULTS.md)。MMLU 使用 2,015 train／168 dev，IF 各 96／32，三个固定 support 顺序，零 solver 生成。Logistic macro NLL／score MAE 为 **0.6099／4.64 pp**，LightGBM 为 **0.6201／5.16 pp**，MLP 为 0.6509／7.72 pp，R-Drop 为 0.6539／8.13 pp；R-Drop 相对普通 MLP **没有稳定增益**。**LightGBM 是注册规则下的 nonlinear candidate，但在 IFEval／IFBench 三个 seeds 均退化为单一常数预测（AUROC 0.500）**，只能作为带明确限制的 final-report 候选，不能声称通用逐题 ranking 改善。44 项核验通过，产物在 `/runs/cs467-benchmark-specific-20261120-v3`；不再为救结果增加架构或参数 sweep。随机 policy 的重复 rollout soft-label 实验未运行。

**Final 数据集与方法呈现优先级（11/20 用户决定）：**MMLU-Pro 及相近的数学／知识／推理题作为正文主证据，IFEval／IFBench 保留为次要行为压力测试，不再用五套等权宏平均主导 final method 选择。按此**事后报告口径**，三套 MMLU 的 NLL／MAE：logistic **0.6561／6.17 pp**，普通 MLP **0.6629／6.16 pp**，R-Drop 0.6684／6.68 pp，LightGBM 0.6726／6.97 pp；因此 MMLU-focused nonlinear candidate 改为普通 benchmark-specific MLP，LightGBM 保留为对照及 IF 常数预测诊断。该选择是 query-informed 的成稿优先级调整，不冒充预注册确认。GPQA-Diamond 可作为冻结方法后的候选新题源：Marin panel 有 198 题、与当前保护题零精确／高词面重叠，但不含核心 Qwen targets，通用 `correct` 字段不可直接采用，需固定官方 prompt／scorer／policy 并重新取得目标结果；benchmark-specific 训练还需独立非 Diamond 题池。MATH500 最多 451 题可用且需进一步语义去重。尚未启动 GPQA／MATH500 新生成。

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

## 已完成：零生成的题后计算与标注分配

- **问题：**固定答案策略，LM 读完同一道完整题目后，如果允许它在无内容位置上多做计算，原始逐题成败是否更可预测？借鉴 [Hinted Scaling Laws](https://arxiv.org/html/2611.02270v1) 主动改变测量轴的思路，但不使用参考解，也不改变被预测的答题条件。题后 filler 的机制先例见 [Reading Between the Dots](https://arxiv.org/html/2607.03502v2)；该论文没有证明此预测任务上的增益。
- **已注册探索：**[协议](experiments/task_information/prefill_intervention/protocol.json)。Qwen3.5-9B reader 与 Qwen3-1.7B 原 solver 分别读取完整题目；对照原始末位、1/8/64 个固定 token、同长同 token 的题前对照。只更改测量，不更改线性读出家族、训练标签和选择规则；逐题没有生成。复用 2,015 train、168 source dev、两类 IF 各 128 support 和六套已查看回归，不作为前瞻确认。先判断逐题 NLL 及排序，再谈应用。
- **已完成：**[结果与解释](experiments/task_information/prefill_intervention/RESULTS.md)；一张 A100 依次抽取两个 reader，0 生成，锁定 72 个预测向量后评分，全 432 个条件×方法×题集单元通过产物核验。Scout 题后 64 点相对同长题前对照，MMLU ΔNLL **+.01095** [+.00437,+.01775]，IF **+.21189** [+.15559,+.27020]，注册判据失败，**停止固定 filler 支线**。IFBench 平均预测贴近实际，但 AUROC .538→.429；IFEval 平均预测由 47.28% 降到 19.29%，实际 69.49%。不是更好的逐题信号；plain 9B 与匹配 1.7B 的 IF NLL 差主要来自 IFBench，不选新主法。
- **同题多模型数据预检：**[Marin 7 月审计](experiments/task_information/paired_panel/README.md)确认 7 个 checkpoint–policy 的 1,198 道题可精确配对；428 道与现有保护 query 精确重合，再筛出 2 道 MATH500 高词面相似题。剩余最多 768 道（MATH500 451、GPQA-D 198、IFEval 119），不视作通过语义去重，尚未复核其他历史范围或重建官方评分，不用于训练。21 份 companion 元数据一致显示 GPQA 每题重复 3 次；它们可以帮助分辨单次抽样噪声，但不会增加独立题数。七个模型均非核心 1.7B／8B target、生成预算也不相同；此 panel 不自动提供核心 target 的配对标签，也不能确认新行为来源泛化。
- **核心同题配对：**[MMLU-Pro 配对审计](experiments/task_information/paired_panel/README.md#core-matched-mmlu-pro-usable-archived-pairs)确认筛后 2,015 train／168 dev 均已有 1.7B＋8B 官方标签，完整 prompt 文本和 token 相同；不必为此重新生成。Train 的 35.1% 成败不一致（7.2% 仅小模型通过）。三学科同模型家族的可行性证据，不是额外配对损失有效或能跨行为迁移的证据。[固定标注预算诊断](experiments/task_information/paired_panel/README.md#fixed-label-budget-repeat-the-item-or-increase-coverage)已完成：同题相比不同题辅助标签 ΔNLL +.00126（条件于固定三学科的 bootstrap 95% CI [−.00030, +.00286]）；不同题相比无辅助 −.00241，但数学 NLL 反向。只在原训练池留学科验证，未动旧 query、未生成。当前不扩大同题标签采购；不能外推为同题对照目标无效。
- **新行为来源候选：**[IFStruct 数据预检](experiments/task_information/paired_panel/README.md#prospective-source-check-ifstruct-not-part-of-the-marin-panel)：2,000 道唯一题，与当前 4,197 条保护题无精确／高词面重合；题目集中在 24 个 entity types，不能视作 2,000 个独立模板。官方判定是确定性的格式／schema 严格通过，不测内容质量；未选作确认集，无生成、评分或训练。
## 最新完成：真实作答 prefix replay

- **关闭跨模型成败迁移支线：**WILD 不含固定目标 1.7B／8B；同家族的成败相关并不证明其他模型在不同题上的错误能改善目标模型的新题预测。保留 WILD 审计和 reader 接口测试；不再准备 WILD 标签、不注册 split、不启动训练。此为优先级决定，不是 WILD 迁移的负实验结果。
- **核心问题：**固定原版 Qwen3-1.7B 和已保存的 deterministic rollout，只让预测器读取同一条回答的 0／8／32／128 个真实前缀 token，预测这一条 rollout 的最终官方二元成败。这里的目标是 run-level early outcome prediction，不混同于跨 rollout 的题目成功概率。
- **协议已冻结：**[protocol.json](experiments/task_information/prefix_replay/protocol.json)。复用 official MMLU-Pro 的 600 mixed train、180 dev 和 512 biology／physics 回归题；每个 K 使用同样的 standardized L2 logistic，source dev 选正则，测试预测锁定后才读标签。primary 是 128 tokens 后仍未结束的共同子集上 K=32 对 K=0 的 macro NLL／AUROC；全量结果单列，防止收益只来自读到答案结尾。
- **数据与运行完成：**1,692 条原始 prompt、完整回答和官方标签均在 Modal，无新 solver rollout。回答长度审计后放弃原拟的 256-token 网格，因为多数回答更短；详见[聚合审计](experiments/task_information/prefix_replay/audit.json)。特征提取耗时 83.2 秒，4 项本地测试和 11 项产物核验全部通过。
- **结果与决定：**[完整结果](experiments/task_information/prefix_replay/RESULTS.md)。在 194 条 128 tokens 后仍未结束的共同子集上，K=32 相对 K=0 的 ΔNLL **+.0001** [−.0568,+.0598]、ΔAUROC **−.0157** [−.1427,+.1125]，预设 gate 失败。K=128 点估计改善（ΔNLL −.0181、ΔAUROC +.0409），但区间均跨 0，且全量 512 条中 318 条此时已结束；只保留为次级观察。**不扩大为更长 prefix、adaptive 或架构 sweep。**

## 已完成：预测辅助主动评测回放

- **历史边界：**10 月已在其他历史题集上测试“全题预测＋随机抽样残差校正”，收益 modest；本轮不重复宣称该估计器或分层采样为新方法。已有 StratPPI 与 TS–Neyman 也覆盖了预测分层和自适应分配，研究问题仅限于 solver-specific prefill 能否为 capability evaluation 提供有用 strata／残差。
- **协议与数据：**[主动评测协议](experiments/task_information/active_evaluation/protocol.json)冻结三个已有 predictor、五套 172–660 题官方 query 和一套 800 题 legacy；16／32／64／128 标签，32／64 为 primary。每格 5,000 次配对有限题集抽样，比较随机、残差校正、固定预测分层和两阶段自适应 Neyman。共 168 个结果单元，零新生成、零 GPU、零重训。
- **结果：**[完整结果](experiments/task_information/active_evaluation/RESULTS.md)。32／64 标签时，自适应相对固定分层的 macro RMSE 改善在三个 predictor 上全部为负（范围 −2.2% 至 −0.2%），注册 gate 全部失败；16 标签时自适应退化 8.4%–10.1%。固定分层相对随机原始抽样的 primary 收益最多约 3.2%，部分 mixed-predictor 校正反而更差；32／64 标签的 macro RMSE 仍约 8／5 个百分点。
- **决定：停止当前自适应分配支线。**不在这些已查看 query 上扫 strata、shrinkage、stage weights、head 或 allocation variants。该负结果不排除其他 prediction-assisted estimator，但不支持把当前方向作为新主方法；标签数收益也尚未换算为 token／GPU 收益。远端 `/runs/cs467-active-evaluation-20261120-v1`，10 项产物核验通过，复现 `bash experiments/task_information/active_evaluation/run.sh`。

## 已完成：轨迹监督探索

- 检验历史作答的内容，而不是再比较纯 0/1 的 LoRA 和冻结 head。先做两种不同的学习问题：[assistant-token SFT＋联合目标](experiments/task_information/trajectory_supervision/protocol.json) 更新评估副本；[行为子类边缘化](experiments/task_information/trajectory_supervision/modes_protocol.json) 不更新模型权重，让预测器区分同为成功或失败的不同作答模式。每组保留题目–轨迹配对打乱对照。
- 复用 Qwen3-1.7B 的 2,015 道 MMLU 训练题、168 道开发题、每类 IF 的 128 道支持题和原六套回归题。目标 solver 保持不变；不补跑作答。新题输入仍为完整 prompt 和既定 policy，候选不读新题输出。两轮均为探索性重放，不替代最新已完成的主比较。
- [最终结果](experiments/task_information/trajectory_supervision/RESULTS.md)：真实轨迹的行为子类比打乱子类更可预测，三个官方 MMLU 回归集逐题 NLL 与 AUROC 均退步。Assistant-token v2 已完成两个 fit pool，锁定 10 个预测向量后评分 3,157 道 query，没有新作答生成。联合目标在 mixed128 下的三个 MMLU NLL 均退步；先做 assistant SFT 再拟合二元读出，在 mixed128 的六套 query 上均降低 NLL，其中 covered MMLU、IFEval 与 legacy 的区间低于零。Legacy NLL 1.091→.931，同时 AUROC .660→.641；其余五套 mixed AUROC 区间跨零。保留冻结 logistic 参照，记录顺序适配对概率质量的改善。
- **合并存档：**`experiment/trajectory-supervision` 的代码、协议、fit lock 与完整聚合分数已并入主目录。`experiment/hinted-probe` 的[短试跑骨架](experiments/task_information/hinted_probe/README.md)也已并入；该 pilot 尚无真实实验结果。

## 研究与操作约束

- 七项持续检查：**特征；失败比例与任务覆盖；过拟合／选择；分布变化；校准；标签与 policy 一致性；不确定性与测试重用。** 它们用于检查观察，不是七条并行研究线。
- subset baseline、8,000 题扩量、9B math/SWE 的未完成部分仍暂缓。逐题 frontier-LLM 扩展已取消，未发 API 请求；原 80 题 pilot 保留在索引中。Synthetic curriculum／safety／agentic 是应用背景，不自动启动新支线。
- 原始题目、输出、特征与权重放 Modal；本地保留代码、配置、聚合结果和必要图。最多两个项目 GPU，优先 A100-80GB 或更高；不使用 subagent。更多约束见 [AGENTS.md](AGENTS.md)。
- [实验索引](research/inventory.md)按需回查，含完成／部分完成／设计项；历史目录中写的 “current／next” 不构成当前行动指令。
- [文献筛选与研究机会](research/literature.md)：核对近期方法／附录及部分公开代码，补查 Future Confidence Distillation、CoCA、Lookahead、Masked by Consensus；新近 Do Correctness Probes Transfer 的主结果读取生成中状态，作为诊断参考单列。当前聚焦 non-agentic 的原始新题预测，所有题使用统一方法；撤回按题型设计不同帮助／训练监督的提议。跨模型成败迁移保留为历史假设，不再推进。方法不限于冻结表示／线性头／零生成。[Agentic 文献与 PreSolve 的关系](research/literature.md#agentic-扩展完整系统初始信息与未来轨迹)记录 EarlyEval、Doomed 与同题重复运行的证据：近似估分的用途相近，但本项目区分未见题的成功概率、运行中的概率更新和停止决策，并把新 solver 标签成本计入比较。现有 non-agentic 主实验不变，尚未选择新主方法；历史 SWE 支线不自动恢复。
- [Final report 修订清单](final_report/REVISION_PLAN.md)只管理 5–6 页成稿；当前 PDF 仍是 11/6 初稿。人工分析、结果整合与相关工作待更新。[数学说明](final_report/PROBLEM_FORMULATION.md)记录逐题概率、平均分和重复采样的关系。
