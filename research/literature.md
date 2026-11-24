# 文献记录

整理日期：2026-11-19。初筛同时覆盖现有记录、report 的 bibliography 和补查的近期论文；重点工作核对原文方法及评价设置，其余按摘要与协议定位。下面的优先级是本项目的阅读取舍。

## 初筛结论：能力预测与新题来源泛化

**首要筛选问题：一种方法能否在完整作答之前，判断具体新题对指定模型、指定 policy 的难度，并把这种判断推广到新的题目来源？** 历史表现、prefill、外部 encoder、任务需求和轻量干预都按其提供的信息判断价值。方法复杂度和某个域的最高分不作为选方向的依据。

**首要用途是低推理成本的 performance evaluation：用预测器 probe 新题／题集，减少为了测量模型能力而逐题生成并评分的 inference。** 逐题可靠性和汇总表现都与这一用途直接相关；训练选题是另一用途，routing 是下游应用。历史分数或成败记录属于可选证据，预测新任务表现才是目标。

阅读时分别记录：①实际观测怎样取得；②拟合和预测的对象；③对本项目可迁移的方法；④现有实验支持哪种泛化。逐题观测、逐题预测、汇总评分是三个层次；最终报告 benchmark 分数的工作，也可能包含有价值的逐题建模或测量方法。

当前适用性单独判断：目标模型与版本、reasoning effort／生成预算、标签 policy、跨来源划分、概率校准、完整成本。早期工作提供概念或对照设计，近期工作优先提供当前方法与实验设置的参考。

### 优先读：直接方法与近期测量思路

| 工作／核对版本 | 对本项目的用途 | 优先核对的证据 |
|---|---|---|
| [Scout Before You Route](https://arxiv.org/html/2611.09028v1)，2026-11-06 | **直接方法，优先。** 小型冻结 scout 的 prefill 同时预测各候选模型逐题成功率与输出长度；成功率使用 per-target logistic probe 与 Platt calibration。 | 正文及 Appendix B、I、J。分开看成功率预测与成本预测：主要迁移收益来自 cost probe；少标签成本实验有固定 success probes，预算应按两者分别计。 |
| [Predicting Task Difficulty Without Rollouts](https://arxiv.org/html/2608.05797v3)，2026-10-15 | **近期评价设计，优先。** 17 个 agentic benchmark；从任务特征预测 IRT 难度，按 benchmark 内排序与 leave-one-benchmark-out 检查。 | §3–5：其 difficulty 是跨 agent 的 IRT 参数，后续预测目标是 benchmark 内标准化值；特征包含 Sonnet 4.6 生成的分析与多模型 entropy，须逐项核对输入和成本。 |
| [LLMs Encode Their Failures](https://arxiv.org/html/2602.09924v4)，COLM 2026，2026-08-11 | **最接近现有基线。** 生成前 probe、指定 policy 的二元成败与重复采样成功率，包含 GPT-OSS reasoning effort 比较。 | §3–4、Appendix A：标签定义、token／层选择、length／TF-IDF 对照。用来定位我们的实现与当前 reasoning 设置。 |
| [LLM Router](https://arxiv.org/html/2603.20895v3)，2026-08-11 | **直接方法。** encoder 与 target 解耦；一个开放模型的 prefill 预测多个目标模型。 | 常规切分与 Appendix B 的整 HLE 留出分开看；关注 per-target AUC／Brier，而不只取 routing saving。 |
| [Masked by Consensus](https://arxiv.org/html/2604.12373v3)，2026-04-19 | **目标模型特异性的直接诊断。** 比较 self／peer 的 question 表示，在完整测试集和模型成败分歧子集上评价。 | §3.3–4：完整集合上的相近表现可能掩盖目标特异信号；分歧子集上事实知识有 self 优势，数学没有同样证据。作者明确保留完整训练集，避免只用分歧题制造标签的负相关。 |
| [Future Confidence Distillation](https://arxiv.org/html/2607.07626v1)，2026-07-08 | **新增直接近邻。** 用作答后的 correctness probe 输出监督作答前 predictor；训练期使用完整答案，部署期读取 pre-solution 表示。 | §3.3、Appendix E.5：已有“未来置信度蒸馏”方法；同域跨数据集迁移与跨领域迁移分开，后者没有稳定的校准收益。 |
| [Confidence Before Answering / CoCA](https://arxiv.org/html/2603.05881v2)，2026-06-03 | **改变 solver 的方法。** 用分段 GRPO 联合训练作答前置信度和答案，以当前 policy 的组内采样成功率监督。 | §3–4：它预测的是训练后 policy 的成功，比较固定原 solver 时需另设 frozen-target predictor；端到端训练和 RL 本身已有先例。 |
| [R-Drop：苏建林博客说明](https://spaces.ac.cn/archives/8496)，2021-07-01 | 同一输入进行两次 dropout forward，任务损失之外加入两次输出分布的对称 KL；是一致性正则化，不创造新的任务信息。 | 作为小样本 MLP 的 midterm refinement 候选；与普通 MLP 使用相同特征、labels、split 和 dev 选择。其价值须由概率质量与稳定性实测，不能直接借用原论文在其他任务上的增益。 |
| [Lookahead Routing](https://arxiv.org/html/2510.19506v1)，NeurIPS 2025 | **输出建模近邻。** 从 query 预测各候选模型的 response latent，再用于 routing。 | §4、Appendix G：已有预测未来输出表示的辅助任务；作者指出前缀常为重复题意，未必含后续解题差异。 |
| [General Scales](https://www.nature.com/articles/s41586-026-10303-2)，Nature 2026-04-01 | **任务需求表示。** 用 rubric 需求特征与目标模型历史结果预测新题；包含整任务和整 benchmark 留出。 | Predictive power analysis、Methods、Extended Data Tables 2–4。需求标注的实际输入与成本需要随实现核对；可解释特征同样要接受来源／格式对照。 |
| [What Makes Something Hard(er)?](https://arxiv.org/html/2610.01627v1)，2026-10-01 | **特征发现与干预检验。** 从历史成败估计 IRT 难度，提出并在独立题目上筛选自然语言假设，还用编辑题检验难度变化。 | §2、4–5：取其 propose→verify→intervene 设计；区分跨模型共同难度与指定模型成功概率，区分同来源留题与跨来源迁移。 |
| [Hinted Scaling Laws](https://arxiv.org/html/2611.02270v1)，2026-11-01 | **保留为相关方法启发。** 逐题施加不同强度的 hint、rollout 并汇总，显露原本近零分模型之间的能力差异；还研究少采样的模型排序。 | §2、4–5、Appendix F：主预测器拟合聚合准确率曲面 L(C,H)；值得提取的是主动构造信息性测量的办法。迁移为新题的 model-specific predictor 是另一个待验证假设。 |

### 保留，但按具体职责使用

| 工作 | 有用部分 | 在本项目中的位置 |
|---|---|---|
| [No Answer Needed](https://arxiv.org/html/2509.10625v3)，2026-03 版本 | 完整的 train-source→test-source 迁移比较，question-only 的简单方向；文中也识别出不同来源学到的方向可有不同迁移行为。 | 直接相关的迁移对照；当前 reasoning 模型证据优先参照上表，知识问答结果按其任务范围使用。 |
| [P(IK)](https://arxiv.org/html/2207.05221v4)，2022 | §5 将作答前成功率与答案后 P(True) 分开；§5.5 用相同题目、不同预训练模型的成败分歧检查模型特异性。 | 概念与对照设计来源；现代方法比较使用当前模型／policy 的实测结果。 |
| [100 Instances Is All You Need](https://arxiv.org/html/2409.03563v1)，2024 | 用参考题的表现向量刻画新模型，再预测新题；明确比较新模型适应与 OOD 数据集。 | 能力表示的候选思路。100 个 source 参考题和新来源 100 个标签分别计预算。 |
| [Analysing the Predictability of Language Model Performance](https://doi.org/10.1145/3706118)，TIST 2025 | 外部 DeBERTa assessor，以历史逐题结果学习跨任务／模型预测。 | 补充问题定义与早期外部 assessor 证据。原文有按 test loss 选 epoch 的设置，方法对照应采用独立 dev。 |
| [Contextual MIRT](https://arxiv.org/html/2608.22295v1)，2026-08 | 题目内容×模型多维能力；分别测“固定题排模型”和“固定模型排题”。 | 评价单位和跨 scenario 迁移的参考；优先核对后者。 |
| [ProbeLLM: Automating Principled Diagnosis of LLM Failures](https://arxiv.org/html/2602.12966v2)，ICML 2026；核对 v2／作者仓库 | 统一的主动失败诊断流程：分层 MCTS 分配全局探索／局部变体预算，实际调用目标模型作答并验证；用题目＋由目标回答与参考答案不匹配生成的错误描述做 failure-aware embedding，再以失败簇中心、边缘失败及邻近成功样本归纳模式。 | **相关的主动评测／能力边界诊断工作。** 优化预算内发现的失败和模式覆盖；PreSolve 优化减少完整目标生成时的新题表现预测。§3.4 的错误感知表示与成功／失败边界对照值得借鉴，所需回答／参考答案属于训练期或实测诊断信息。其主动搜索分布上的 error rate 不直接估计固定 benchmark 的总体错误率；将诊断证据用于新题预测需要另行训练和检验。 |
| [Agent Psychometrics](https://arxiv.org/html/2604.00594v2)，2026-07 | 任务特征×LLM／scaffold 能力分解及整 benchmark 留出。 | 可借鉴 factorization；题干、仓库、测试、参考补丁分列，采用与部署一致的信息条件。 |
| [Representing LLMs in Prompt Semantic Task Space](https://arxiv.org/abs/2509.22506v1)，2025 | 由过去结果求模型的语义成功方向，包含 OOS 题目与分数聚合。 | 轻量能力表示对照；投影分数另行检验概率校准。 |
| [Clotho](https://arxiv.org/html/2509.17314v4)，FSE 2026 | 从成功题的 prefill 密度估计失败风险，并主动选择标注题。 | 少标签／训练题选择的相关方法。task-specific 参考集与跨模型迁移分别记录，密度分数与概率分别评价。 |
| [Reliable and Efficient Amortized Model-based Evaluation](https://proceedings.mlr.press/v267/truong25c.html)，ICML 2025 | 从题目内容预测 IRT 难度，并服务于 adaptive testing 和题目生成。 | 与两个下游用途都相关；对照其评测误差与标签预算，核对新题信息需求。 |
| [Stratified Prediction-Powered Inference](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c9fcd02e6445c7dfbad6986abee53d0d-Abstract.html)，NeurIPS 2024 | 结合自动预测、分层抽样、少量真实标签与有效置信区间；直接覆盖预测辅助的模型评测。 | 残差校正和预测分层都不是我们的新算法贡献；需要比较实际 solver 生成成本及指定模型预测带来的增量。 |
| [TS-Neyman](https://arxiv.org/html/2606.08418v1)，2026-06-07 | 直接研究模型评测中的自适应分层分配；从观测学习层内方差并逼近 Neyman 分配。作者报告 confidence-stratified CivilComments 回放，以及稀疏 pilot 下 two-stage plug-in 的严重退化案例。 | 我们的两阶段分配只是已有框架中的保守实现；价值限于检验 solver-specific prefill 的 strata／残差是否有用。若继续，必须纳入 TS-Neyman 对照，不能把主动分配本身当创新。 |
| [Beyond Scores](https://arxiv.org/html/2604.12191v1)，2026-04 | 细粒度题目—能力 Q-matrix，含数学跨 benchmark 新题预测。 | 需求×能力表示的补充；优先核对 Q-matrix 标注输入、neutral 新题参数与更强基线。各学科重新建 taxonomy 与一个 predictor 跨学科迁移分开。 |
| [Code Correctness Is Linearly Decodable](https://arxiv.org/abs/2606.14530v3)，2026-07 | prefill probe 加上线性控制 prompt 长度。 | 特定 confound 的检查范例；跨来源能力由另行留出来源的实验判断。 |
| [Generalized Correctness Models](https://arxiv.org/html/2509.24988v2)，ICML 2026／2026-09 版本 | 历史表现监督、跨模型训练与 conditioning-factor 消融。 | **重点取 answerless P(c|q) 设置。** 主方法读取目标答案／完整回答，另列为答案后预测；它的总体数字不直接充当 pre-generation 对照。 |

### 对 shortcut 检验有直接用途

| 工作 | 应提取的做法 |
|---|---|
| [Dynamic LLM Routers are Often Misguided](https://arxiv.org/abs/2610.02762v1)，2026-10 | 检查 router 是否利用题源、长度和模型池构成；将逐题预测质量和下游 routing utility 分列。 |
| [Embedding Geometry Shapes LLM Routing](https://arxiv.org/html/2610.19198v1)，2026-10 | 留出整个任务族，再检查近邻的来源和格式。Appendix F.2 的格式限制会填补一部分 hidden-state 优势，同时改变来源组成；两种因素一起记录。 |
| [It's the Problem, Not the Path](https://arxiv.org/abs/2609.03436v1)；[Disentangling Task Difficulty from Run-Level Failure](https://arxiv.org/abs/2610.05572v1)，2026 | 将题目／model-task unit 的差异与同题多次运行差异分开。本项目需要跨题难度预测；组内检验应围绕来源／格式，不能把同题 run-level AUROC 当作 prefill 方法的通用门槛。 |
| [Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117/)；[CheckList](https://aclanthology.org/2020.acl-main.442/)，2020 | 借鉴成对修改与预期行为检验。用于本项目时要重新观测 solver 的反应；对 solver 而言，措辞／格式也可能改变真实成功率。 |
| [WILDS](https://proceedings.mlr.press/v139/koh21a.html)，2021；[Shortcut Learning](https://arxiv.org/abs/2004.07780v5) | 借鉴有意义的 group／distribution-shift 划分。更多来源和不同架构的价值，通过留来源、组内表现和新题确认实测。 |
| [Do Correctness Probes Transfer?](https://aclanthology.org/2026.aacl-long.227/)，AACL-IJCNLP 2026-11 | 新近的跨任务 probe 迁移与层选择对照。**核对 PDF §4.2：其报告状态位于生成中的 pre-answer marker，并非题目 prefill。** 可用作迁移与 shortcut 的诊断参考，不能把其 transfer AUC 当作我们零生成条件下的结果。 |

### 降低阅读优先级：背景、实现引用与当前 noise

这里的 noise 指对当前研究决策的信息增量小；保留原始引用，按最终论证需要取用。

- **聚合能力背景：** [Observational Scaling Laws](https://arxiv.org/abs/2405.10938v3)、[From Benchmarks to Skills](https://aclanthology.org/2026.tacl-1.75/)、[You Don't Need to Run Every Eval](https://arxiv.org/abs/2606.24020v2)。它们主要从已有 benchmark 分数构建能力空间／补全 scorecard；低维能力假设可以借鉴，逐题内容泛化优先读上面的工作。
- **描述级预测：** [EvalCast](https://arxiv.org/abs/2509.20645v4) 用于理解低成本预估的应用；输入是任务／实验描述，直接方法比较优先级较低。
- **单轮生成中的节省：** [Certainty Is Not Just Correctness](https://arxiv.org/abs/2610.00296v1) 适合作为真实生成前缀的对照，不属于零生成设定。EarlyEval 与 Doomed 是 agentic 扩展的核心近邻，见[下节](#agentic-扩展完整系统初始信息与未来轨迹)。
- **通用实现／表示：** [Tev1](https://github.com/togethercomputer/tev1) 是通用选项决策模型，[EAGLE-3](https://arxiv.org/abs/2503.01840v3) 研究 speculative decoding，[Layer by Layer](https://arxiv.org/abs/2502.02013v2) 研究层表示质量。现阶段它们对“指定模型的新题成功概率”提供的直接证据较少，移出 related-work 主线。LoRA、数据集与 checker 论文保留在实现／数据引用中。

### 对本项目的筛选落实

**能力首先体现为：固定目标模型后，在同来源／同类题内区分具体题目的成败；泛化体现为：这种区分和概率尺度能够迁移到新的题目来源。** 来源、格式和长度有时影响真实难度，因此记录其增量信息与迁移稳定性；通过受控对照识别哪些方法主要依赖群体先验。

- TF-IDF 保留为表面特征对照。IFBench 的局部优势用于定位可利用的输入信号；是否选作主方法，依照完整评价矩阵的逐题能力和跨来源证据判断。Hidden state、encoder 和 reader 使用同一要求。
- 来源常数、长度／格式特征、source 内 label permutation、同数据方法对照各有职责。已有六套组内 AUROC、留行为与 support 比较、history permutation 和输入审计继续使用；缺少的特定诊断在有明确问题时再注册。
- 模型特异性优先看相同题目上不同模型的成败分歧，并与各模型全局成功率先验比较；只看到大模型总是预测更高，提供的是全局能力差异证据。该项是文献提炼的诊断建议，尚未声称本项目已完成。
- 同来源留题、留来源、留行为、新模型、少标签适应分别报告；校准标签、reference labels、额外模型分析、prefill 和目标生成预算分别计。主要方法先满足逐题用途，再看平均分误差与选题效果。
- 成对改写／hint 等改变输入或 policy 的研究按自定义诊断另行注册，重新获得结果，不沿用原题标签；正式 benchmark 保持固定官方题目、prompt、生成与评分。

**当前阅读顺序：Scout → Without Rollouts → LLMs Encode／LLM Router → General Scales／Hard(er) → Hinted Scaling Laws。** P(IK)、100 Instances 和早期 assessor 按具体概念／对照需要回查。

## 近期方法的限制与本项目的研究机会

以下把原文观察、数学结构的推论、我们的未验证假设分开。结论来自论文方法／附录与下方注明的公开代码检查；没有复现外部论文分数，也没有启动新实验。候选方向在现有逐题预测问题内比较，不替换已完成的基线与证据。后续本项目的注册实验与实测结果由 [RESEARCH_NOTES.md](../RESEARCH_NOTES.md) 连接。

### 哪些限制有直接证据

| 近期工作 | 原文事实与定位 | 对我们有价值的问题 |
|---|---|---|
| [Scout](https://arxiv.org/html/2611.09028v1#A9) | Appendix I：LiveCodeBench 的 success AUC 从域内 .83 变为迁移 .67；BigCodeBench 迁移 log loss 为 1.17、域内 .67。§11 明确把更好的成功率预测列为需求。 | **成本迁移和成功率迁移需要各自解决。** 可以把贡献集中在跨来源的逐题成功判断。 |
| [LLM Router](https://arxiv.org/html/2603.20895v3#A2) | Appendix B.2 整 HLE 留出时 macro per-target AUC .6367。常规设置按题源与模型一致性分层，保持训练／测试组成。 | 从来源覆盖内有效的 mapping，推进到新来源下的映射；任务要求与来源标记要能被实验区分。 |
| [LLMs Encode Their Failures](https://arxiv.org/html/2602.09924v4#S6) | §6 明列未测 math→code 迁移、post-instruction 位置敏感、extended reasoning 下 probe 变弱。 | 训练信号是否能帮助 prefill 区分具体能力需求；多层／更多 token 已有工作，不能把读取位置变化单独当作贡献。 |
| [Future Confidence Distillation](https://arxiv.org/html/2607.07626v1#A5.SS5) | Appendix E.5：跨领域蒸馏没有稳定校准收益。训练目标来自 post-solution probe 的预测概率，并非实测逐题成功率。 | 多一个软标签不自动产生可迁移能力表示。更丰富的监督须对所有题采用统一获取与训练规则，并检验其对原始新题预测的增量。 |
| [Lookahead Routing](https://arxiv.org/html/2510.19506v1#A7) | Appendix G：当前实现建模回答前 m 个 token；数学回答的开头经常相似。 | 预测未来文本／latent 已有先例；需要检验辅助目标是否保留决定成败的差异，而非主要学到解答风格。 |
| [CoCA](https://arxiv.org/html/2603.05881v2#S3) | 联合更新 confidence 与 answer policy，动态重新取得训练成功率。 | 对训练后模型的自预测有价值；与固定既有目标模型的外部预测是不同设置，不能把改进后的作答结果当作原模型的预测标签。 |
| [Hinted Scaling Laws](https://arxiv.org/html/2611.02270v1) | 对解答加截断／遮盖等形式的 privileged hints，拟合聚合 loss 随计算和帮助变化的曲面，观测原本处于准确率地板的情形。 | 借鉴其主动改变**测量条件**的思路，不把参考解输入 predictor，也不把辅助条件的得分当作原始条件的成功率。 |
| [Reading Between the Dots](https://arxiv.org/html/2607.03502v2)；[IntroLM](https://aclanthology.org/2026.findings-acl.598/) | 前者是 filler 对实际答题表现及内部计算的研究，模型间不一致；后者用专门训练的题后 token 预测作答置信度，是读取新增题后位置的直接先例。 | 我们的固定 token 对照问的是同一个原始策略的成败能否更好预测，而不是 filler 能否改善答案。训练题后 token 的方法须直接和 IntroLM 类对照，不能把“加 token”当创新。 |
| [Without Rollouts](https://arxiv.org/html/2608.05797v3#S3.SS2) | §3 先拟合 1PL IRT，再预测 benchmark 内标准化难度；§5 的跨 benchmark 排序另有检验。 | 其共同难度是有用目标；本项目还要预测指定模型的绝对成功概率，以及不同模型对要求变化的不同反应。 |
| [Hard(er)](https://arxiv.org/html/2610.01627v1#S2.SS1) | §2 的目标也是 1PL 难度；§5 已做题目编辑和重新运行，以固定模型面板的准确率变化检验方向。 | **编辑题目检验难度已有先例。** 可进一步研究把模型各自的响应变化变成 predictor 的训练信号；不能只重复“改题后更难”。 |
| [Contextual MIRT](https://arxiv.org/html/2608.22295v1#S3.SS1) | §3.1：跨 scenario 时，固定模型排题的 AUC 更接近 .5；其报告摘要量是 AUC 分布的第 90 百分位。 | 多维 latent ability 已存在。关键是固定目标模型、新来源逐题预测的整体表现，而非模型总体排序或表现最好的分位数。 |
| [General Scales](https://www.nature.com/articles/s41586-026-10303-2) | 有整 benchmark OOD 证据；输入是 rubric 需求向量，按目标模型拟合 assessor。 | 我的结构判断：相同需求向量的题会得到相同预测。可检验具体数值、依赖结构与要求组合的剩余差异；这属于候选假设，不是论文已报告的失败原因。 |

### 第一性原理：真正缺少的信息是什么

**1. 指定模型的能力包含题目交互。** 在 Without Rollouts 和 Hard(er) 采用的一维模型中，

\[
\operatorname{logit}p_m(x)=\theta_m-\beta_x.
\]

对任意两个题目，难度排序只由 β 决定；对任意两个模型，成功概率排序只由 θ 决定。因此它不能表示“模型 A 擅长这类要求、模型 B 擅长另一类要求”造成的排序交叉。这是该参数化的数学性质。多维 IRT／ZeroRouter／C-MIRT 已放宽这种假设，**增加一个能力向量本身已有先例**。我们的机会在于获得并利用可迁移的具体交互证据。

**2. 区分能力与概率尺度是两个识别问题。** 对 logit 分数加同一个常数不改变 AUROC，却会改变每道题的概率和平均分。新来源的成功率先验若发生变化，旧来源上的排序证据无法单独确定新的截距。我们的 offset、centered kernel 与 support 对照已覆盖这一点；单加校准层适合作为基线。

**3. 监督数据必须让能力信号与题源线索能够被区分。** 假如某类要求在训练中总和某种格式一起出现，只看自然分布的终点 0/1，多个预测规则可能同样拟合训练标签。更多同结构样本、更多层或更大 head 都不自动消除这种歧义。可行的两条路径是：主动构造能区分规则的训练对照；或在新来源出现时，取得少量与所需能力相关的新观测。

### 统一方法下的研究机会

**所有题采用同一套输入构造、训练目标、参数更新流程和推理规则。** 用户要求的是能跨数学、知识和指令任务使用的一套方法；不按题型人工设计不同帮助、辅助监督、训练阶段或专门预测器。此前提出的按题型构造帮助／要求变化的方案撤回，不作为当前候选或后续执行依据。

架构和训练算法保持开放：可以端到端学习表示，可以使用统一的多任务辅助目标，也可以研究固定信息预算下的有限生成；任何选择都须对所有题按同一规则实施。模型读取具体任务后产生不同表示与预测属于共享模型的正常行为，题源标签不用于指定人工分支。

代码核对得到一个具体研究问题：最新全文 encoder 在 `full_task_history/study.py::extract_text` 中只用 MMLU train 更新，经 source dev 选择后冻结；IF support 只训练下游预测器，reader 的停止点也由 source dev 选择。这是已完成比较的实际设置。它检验了该表示与读取方式；历史信息或全文内容的价值仍应在统一训练方案下检验。若选择端到端候选，各类训练题使用同一损失和参数更新规则；所有选择仅使用预先固定的 development 数据。

文献留下的共同机会是：**共享预测器怎样学到指定 solver 对具体题目的可迁移成功规律，并同时保持逐题排序和概率质量。** Prefill probe、未来置信度蒸馏、预测回答 latent、多维能力表示均已有先例。新的研究主张需要指出统一方法增加了什么监督或证据，并在完整原题、固定目标模型和跨来源留出上验证；方法复杂度本身不作为创新依据。

辅助监督若被采用，也须由所有训练题共同适用的自动规则取得。训练期实际生成的输出可以作为离线监督，query 的答案、参考解和结果不进入预测输入；监督获取和推理成本分别记录。同数据、同预算对照用于区分表示学习、辅助目标与额外数据的贡献。

**一个具体的统一候选：用同题跨模型的成败差异学习可迁移的模型—题目交互。** 各来源题目均按同一流程建立 outcome matrix；共享全文 encoder 和预测函数，目标模型用统一规则编码的历史表现表示。主损失始终使用全部训练题／模型的原始成败，保留共同成功、共同失败及两个方向的分歧。可另加预测概率差与实测成败差的辅助目标；所有题使用同一公式，不专门为某题型配置 loss。差分没有增加原 outcome matrix 之外的信息，其价值在于训练约束，须与同数据的共享 BCE 对照。

训练可以按预先固定规则构造跨来源 episode：从一组训练来源提供历史，在另一训练来源预测，再轮换角色；同一 canonical task 的所有模型版本必须处于同一划分。正式 query 与其跨模型副本均不进入训练／选择。分歧测试只是诊断，主要成功标准仍是固定目标模型在完整新来源上的逐题 NLL／Brier 与来源内 AUROC，而非仅预测哪个模型总体更强。训练模型池应具有实际的成败交叉；同家族大小模型的互补性须从缓存 outcome 核对，尚无本项目的交叉统计结果。

最近先例决定了增量边界：100 Instances、UniRoute 已使用历史表现刻画模型；C-MIRT 已联合题目与多维能力；LLM Router 已共享多目标预测网络；Masked by Consensus 已把分歧集合用于特异性评价。候选问题是**同题比较监督与模拟换来源的训练是否带来新增迁移能力**。分别比较独立预测器／共享 BCE、加差分目标、再加跨来源 episode，统一数据与选择规则。解释优先对应可核查的历史模型差异和预测的模型适配关系，不给 latent 维度任意命名为内部能力。这里是待检验假设，尚未确立创新性或方法收益。

目前尚未选定新的主方法。已完成和在跑的六套比较均为 regression；前瞻确认另行预留，正式 benchmark 题目、prompt、生成与评分保持官方协议。[Marin 9 月评测政策](https://github.com/marin-community/marin/issues/10197)可用于筛选明确的 non-agentic 场景，但它的 thinking、上下文和 shot 数可能与我们的旧基准不同；[Marin 7 月公开逐题记录](https://huggingface.co/datasets/marin-community/grug-67b-a2b-snowball-post-sft-evals)是潜在同题多模型数据，不视为旧结果的可替代标签。

### Agentic 扩展：完整系统、初始信息与未来轨迹

Coding／terminal 等长程交互任务的最终结果由行动与环境反馈共同产生。**同一个预测问题可以覆盖单轮与 agentic：固定原始 solver／policy，用当时可见的信息估计完整执行的官方成败。** 现有 non-agentic 主实验不变；本节记录 agentic 近邻与潜在切入点，不启动实验。

**预测对象应明确为固定 agent 系统** A=(模型、harness／scaffold、工具与权限、预算)。初始条件是任务目标与环境 E₀；估计 p_A(task,E₀)，平均掉该配置未来可能产生的轨迹。只用题目文本的系统实际估计 p_A(task,I₀)，其中 I₀ 是它能观察到的初始信息。二者的差别在于环境信息是否充分。

- **任务级预测（第 0 步）**：这个 agent 从初始状态出发，最终通过官方评分的概率是多少？这对应低成本估分和训练题选择。若 policy 确定，单题结果固定为 0 或 1，概率表达预测者在未运行前的不确定性；若 policy 有随机性，则还平均未来的采样与环境随机性。
- **运行级更新（第 \(t\) 步）**：看到本次的行动与反馈后，更新对**这次运行若按原规则继续到结束**的通过概率。它可以服务于提前终止，但阈值属于决策层，不是训练目标。两篇 early-stopping 论文都先打分再决策，而不是直接学习一个 0／1 停止标签。
- **逐题概率和 0／1 标签不矛盾。** 历史完整运行给出二元官方标签；保留逐题概率才能平均得到预估通过率。先报告未见题的 NLL／Brier、校准和来源内排序；若另做停止策略，再报告覆盖、误停／误判、总分误差和实际成本。概率平均得到的是估计分，不代替实跑的官方分数。

最接近的实证工作：

| 工作 | 实际可见信息与结果 | 对本项目的判断 |
|---|---|---|
| [Agent Psychometrics](https://arxiv.org/html/2604.00594v2)，2026-07 版本 | 将 LLM 与 scaffold 分开建模；主设置包含题干、仓库、测试和参考补丁特征。整 benchmark 留出的 AUC 为 .696／.743（SWE-bench Pro／GSO，LLM-judge 特征）。 | agentic 有预测信号；该信息条件适合 benchmark designer。AUC 同时含跨 agent 能力差异。部署时要看 agent 可访问的信息子集，固定 agent 内逐题预测另行检验；新 agent 主要是见过的 LLM／scaffold 的新组合。 |
| [Agentic Uncertainty Reveals Agentic Overconfidence](https://arxiv.org/html/2602.06948v1)，2026-02 | 在 100 道 SWE-bench Pro 上，让预测 agent 作答前只读探索仓库；三个模型 pre-execution AUROC 为 .62／.53／.64，并存在概率高估。 | “让一个强 agent 先看仓库再报概率”已有直接实测；需核对这种探索增加了什么可用证据。该题数下区分能力估计也有较宽区间。 |
| [EarlyEval](https://arxiv.org/html/2609.02783v1)，2026-09 | SWE-bench Verified、TerminalBench、Toolathlon。用同一 benchmark 上其他 agent 的完整轨迹和终点标签，训练读取动作／观察前缀的两个 LightGBM。 | **最接近迭代开发阶段的低成本估分动机，也是主流 benchmark 的参照。** 外层留出 agent，不要求其他 agent 的训练轨迹来自不同题；不是新题或新 benchmark 的泛化证据。SWE 的参考补丁特征不放进我们的主预测器。 |
| [Doomed from the Start](https://arxiv.org/html/2607.06503v2)，2026-07 v2 | TextCraft、WebShop 主实验，ALFWorld 压力测试。读当前动作的 hidden state，按模型／环境／轮次训练 logistic probe；只提前判失败，用多轮阈值控制原本会成功的运行被误停的比例。 | **第 0 步 prefill probe 的运行中近邻。** 同环境按题留出，比 EarlyEval 多控制了题目重合，但不检验换来源；可借鉴其风险控制，不把成功保留率当作概率校准，也不直接横比两篇的节省数字。 |
| [Probe-and-Resume](https://arxiv.org/html/2610.21088v1)，2026-10 | Terminal-Bench 2.1 上比较轨迹、环境只读与可操作副本的 critic；中间状态按同题同深度排序的总体 pairwise accuracy 约为 54%／59%／59%。最终候选状态的检查更有效。 | 直接揭示“缺环境状态”和“中间进展的证据不足”是两个问题。主方法在 agent 声称完成后检查并恢复执行，与初始难度预测的时间点不同。 |
| [Disentangling Task Difficulty from Run-Level Failure](https://arxiv.org/html/2610.05572v1)，2026-10 | 重复运行下，许多早期 monitor 的 within-task AUROC 接近 .50–.55；混合题目／模型后的 pooled AUC 可高得多。 | 选择指标必须对应部署决策。我们的新题难度排序有直接价值；若进一步声称识别某次运行走偏，须另有同题重复运行证据。 |

**与 PreSolve 的联系和边界。** [LLMs Encode Their Failures](https://arxiv.org/html/2602.09924v4) 最接近我们已完成的第 0 步基线；EarlyEval 最接近迭代开发的用途；Doomed 提供从连续分数到停止决策的对照。不是把 logistic 换成 LightGBM 就有贡献：要问的是**在新题上，早期执行有没有提供初始信息里没有的增量证据，以及取得这些证据要付多少成本。**

1. **任务与切分。** Agentic 主结果应落在 SWE-bench Verified、Terminal-Bench 或同等真实的公开 benchmark；若主张跨到非编程的复杂工具使用，可考虑 Toolathlon。受控环境用于调试或机制验证。整题／仓库留出；新 agent 和整来源留出分别报告，不能互代。固定 solver、harness 和官方评分，主方法不读参考补丁、隐藏测试、未发生的反馈或 query 结果。
2. **执行进展，而不是模仿标准轨迹。** 对照第 0 步和固定早期成本下的真实前缀；若加只读环境检查，成本单列。能否复现问题、排除具体假设、验证修改改变了相关行为，是候选证据；和历史成功轨迹走不同的顺序并不意味着走错。同一道未见题有多次运行时，可另测同一 solver 下能否区分成功与失败；没有组内增益也不否定任务级估分的用途。
3. **数据成本是限制，不是换分类器就能解决。** EarlyEval 不必另找一套训练题，因为它复用其他 agent 在同题上的完整带标签轨迹。新 frontier benchmark 往往既缺同题历史，也缺足够相近的独立题；让目标 solver 在相似题上跑出 0／1 是真实成本，重复运行也不增加独立题数。候选检验是复用已有、与测试题不重叠的轨迹，先测无需新增目标 solver 标签的性能，再看少量目标 solver 完整运行能否校准；有可用的本 solver 历史不必排除。若目标是低成本估分，将新增完整运行、读取前缀及预测成本合并，与同预算随机抽题完整跑对照。固定榜单的重复评测和新榜单的首次评测分开结算。
4. **Hinted Scaling Laws 是另一种信息预算。** 它用改变提示强度来测量能力，再外推聚合无提示表现。我们讨论的辅助短试跑若使用参考线索，属于独立的特权信息协议：要预测的仍是原始无提示结果，必须和可继续执行的等成本无提示前缀比较，并计入提示制作、prefill 和重跑开销。[已有 pilot 骨架](https://github.com/WingchunSiu/PreSolve/tree/experiment/hinted-probe/experiments/task_information/hinted_probe)，不是主方法，也没有真实结果。

以上是文献关系与设计判断，不是已验证的提升，也不启动历史 SWE 或扩量支线。

### 代码核对与版本

- LLMs Encode：[a072094](https://github.com/KabakaWilliam/llms_know_difficulty/tree/a072094df18fdfc46952b057e11b0cd18f471aa8)，检查 `linear_eoi_probe.py` 与 CV utilities：已有 L2 logistic、层／位置选择、Platt scaling。读取的是仓库该快照，未声称其与论文 v4 完全对应。
- Hard(er)：[e422424](https://github.com/pengcuix/explain-difficulty/tree/e422424782de77463dd60726ed02a8d0cda782c7)，检查 `irt/fit.py` 的 `1pl` 与 `hypotheses/discover.py`。后者 `read_items` 在输入带有 `answer`／`explanation` 时会追加到文本；迁移方法时需审计实际 payload，不能把该代码路径默认当作 question-only。该观察不等于判定所有论文结果使用了这些字段。
- CCPS：[dd6d3e6](https://github.com/ledengary/CCPS/blob/dd6d3e6daddff93e6da406092c9b6a1c3315f08d/models/origpert_hidden_state_logit_extraction.py#L243)，核对提取器会附加生成答案并处理回答 token，与论文 §3.1 一致。
- ZeroRouter：[0f00de2](https://github.com/Codeffun3/ZeroRouter/tree/0f00de2066af0b49b97fcaab750158eaf9a016d7) 的公开 tree／README 未提供方法实现；其 anchor 设计判断依据论文公式。Scout 所读 v1 写明计划发布代码；本轮依据原文附录核对，没有运行其复现。

## 逐篇摘记

以下摘记来自此前查阅的一手来源。实验数字均为论文作者报告，未在本地复现。不同论文的任务、模型、划分和指标不同，数值不宜直接横向比较。预印本按所读版本记录，后续版本可能更新。

## 生成前的逐题成败预测

### LLMs Encode Their Failures: Predicting Success from Pre-Generation Activations

- 来源：Lugoloobi et al.，COLM 2026，[arXiv:2602.09924](https://arxiv.org/abs/2602.09924)。
- 方法：读取 chat template 末尾非 padding token 的 residual states，在任何答案 token 生成前训练 probe。通过交叉验证选择层、位置和 L2 正则；预测目标包括多次 rollout 成功率，以及 Greedy、Maj@5、Pass@5 二元结果。
- 论文结果：数学和代码的多数二元设置 AUROC 超过 0.7，部分超过 0.8；Qwen2.5-Math-1.5B 的 Greedy／Maj@5 AUROC 为 0.84／0.76。人类 IRT 难度的线性解码 Spearman 相关为 0.83–0.87，模型自身成功率对应值为 0.40–0.64。GPT-OSS-20B 的 Maj@5 probe 在 reasoning effort 从 low 调到 high 时，AUROC 从 0.78 降至 0.64。
- 报告边界：不同模型和 policy 主要分别训练 probe；未测试 math→code 跨域迁移；结果对 token 位置敏感。

### LLM Router: Rethinking Routing with Prefill Activations

- 来源：Varshney et al.，2026，[arXiv:2603.20895v3](https://arxiv.org/abs/2603.20895v3)。此前引用的 “Prefill is All You Need” 对应这一工作的版本标题。
- 方法：对开放权重 encoder 的 prefill residual states 做 last／mean pooling 和 PCA，再用多目标 SharedTrunkNet 预测多个 target model 的正确概率。encoder 与 target 可以是不同模型；训练仍使用各 target 的历史成败标签。
- 论文结果：三个模型池的平均 per-target AUC 为 0.856／0.826／0.882；相应语义基线约为 0.804／0.760／0.807。若干开放 target 上，外部 encoder 优于 target 自身 states。完全移除 HLE 训练数据后，宏平均 AUC 为 0.6367，所比较语义基线最高为 0.5541。
- 报告边界：常规结果主要来自分层 IID 切分；HLE 留出结果低于常规划分。论文建立的是预测关联，不是内部状态的因果解释。

### No Answer Needed: Predicting LLM Answer Accuracy from Question-Only Linear Probes

- 来源：Moreno Cencerrado et al.，2025；所读 v3 为 2026，[arXiv:2509.10625](https://arxiv.org/abs/2509.10625)。
- 方法：在问题最后一个 token 的中间层 residual activation 上，以正确／错误类的均值差构造线性方向。标签来自 temperature 0 的单次答案，读取发生在答案生成前。
- 论文结果：在 3 个模型家族、6 个模型、7B–70B 规模上分别实验。TriviaQA 学到的方向可迁移到 Cities、Notable People、Medals 和合成 Math-Operations；相对文本 embedding assessor 或 verbalized confidence，不同设置提高约 4–39 个 AUROC 点。迁移到 GSM8K 时接近随机，增加 TriviaQA 训练量未解决该问题。
- 报告边界：每个模型使用自己的标签和方向，不是跨模型 head 迁移；输出是投影分数而非校准概率；单次 greedy 标签不表示随机采样 policy 下的期望成功率。

### Language Models (Mostly) Know What They Know

- 来源：Kadavath et al.，2022，[arXiv:2207.05221](https://arxiv.org/abs/2207.05221)。
- 方法：训练模型在输入最后 token 的 value head 输出 \(P(IK)\)，监督来自每题 30 次采样的正确率；该量不同于看到候选答案后评估的 \(P(True)\)。该方法会微调模型，而非只训练冻结表示上的 probe。
- 论文结果：52B 模型只在 TriviaQA 上训练时，AUROC 分别为 TriviaQA 0.864、Mixed-Arithmetic 0.928、LAMBADA 0.606、Python Function Synthesis 0.687、GSM8K 0.624。加入目标任务训练后均有改善；论文同时报告 OOD Brier／calibration 变差。两个同架构、不同预训练数据的 12B 模型在同题分歧子集上，各自对“自己答对”的题给出更高 \(P(IK)\)，均值差异约 5–7 个百分点。
- 报告边界：模型和训练方式较早；跨模型对照仅涉及两个同架构模型，交叉初始化结果并不完全一致。

## 任务特征、行为历史与能力建模

### General Scales Unlock AI Evaluation with Explanatory and Predictive Power

- 来源：2026，[Nature 正式发表页](https://www.nature.com/articles/s41586-026-10303-2)，[arXiv:2503.06378](https://arxiv.org/abs/2503.06378)。
- 方法：为每个固定 LLM 分别训练 assessor，以该模型的历史逐题结果和自动 rubric 标注的任务需求向量预测二元成功概率。主要预测器使用 19 维需求／实例特征。
- 论文结果：覆盖 15 个 LLM、63 个任务、20 个 benchmark。按模型准确率加权的平均结果为：随机同分布划分 AUROC 约 0.84、ECE 0.01；整任务留出 AUROC 0.81、ECE 0.02；整 benchmark 留出 AUROC 0.75、ECE 0.04。需求特征在 OOD 划分下优于 GloVe 文本嵌入和微调 LLaMA assessor。
- 报告边界：任务与需求空间仍有限，极难题较少；整 benchmark OOD 的下降在推理模型上更明显。主表主要报告 AUROC／ECE，没有直接报告逐题概率平均后的 benchmark 分数 MAE。

### Agent Psychometrics: Task-Level Performance Prediction in Agentic Coding Benchmarks

- 来源：2026，[arXiv:2604.00594v2](https://arxiv.org/abs/2604.00594v2)。
- 方法：使用特征化 IRT 分解 agent 能力与任务难度，预测 coding agent 的逐题成功概率。任务特征来自题干、仓库状态、测试用例、参考补丁的 embedding 或 LLM rubric；agent 侧包含 LLM 与 scaffold 信息。
- 论文结果：同 benchmark 内留出新题时，组合特征 AUC 约为 0.763–0.841，超过只使用 agent 历史平均成功率的基线。三个 benchmark 训练、第四个完全留出时，各特征法在 SWE-bench Pro／GSO 上 AUC 为 0.667–0.743；最佳分别为 0.696／0.743，低于相应 oracle 的 0.913／0.912。
- 报告边界：主要指标是 AUC，而非概率校准或平均分误差。新 agent 实验要求 LLM 和 scaffold 分别都在训练数据中出现过；部分任务特征依赖参考补丁、测试和仓库状态。

### LLM Evaluation on Unseen Questions: Contextual Multidimensional IRT Model

- 来源：2026，[arXiv:2608.22295](https://arxiv.org/abs/2608.22295)。
- 方法：将上下文题目表示与多维模型能力结合，用 contextual MIRT 建模 task×model 的逐题结果，并考察 scenario 内及跨 scenario 泛化。
- 论文结果：同 scenario 内预测有效；固定模型跨 scenario 给题目排序时，多项结果接近随机。
- 报告边界：跨 scenario 结果与同 scenario 结果差异明显，不能把前者由后者的表现推定。

### 100 Instances Is All You Need: Predicting the Success of a New LLM on Unseen Data by Testing on a Few Instances

- 来源：2024，KDD GenAI Evaluation Workshop，[arXiv:2409.03563](https://arxiv.org/abs/2409.03563)。
- 方法：通用 assessor 同时使用过去多个 LLM 的逐题结果、新 LLM 在约 100 道参考题上的成功向量，以及新题文本 embedding 和其与参考题的相似度。
- 论文结果：参考集大小约在 100 题后趋于饱和；同分布下，通用 assessor 接近使用目标模型完整训练集训练的专用 assessor。随机选择参考题经常与更复杂的选择方法相当。OOD 数据集留出时整体明显变差，没有稳定获胜的方法。
- 报告边界：通用 assessor 需要其他模型的数据；约 100 道参考题来自 source 池，不是新 OOD 域的 100 个标签。论文明确指出 AUC 不保证概率校准。

### Representing LLMs in Prompt Semantic Task Space

- 来源：2025，[arXiv:2509.22506](https://arxiv.org/abs/2509.22506)。
- 方法：从 source prompt 的语义 embedding 和各模型 exact-match 二元结果，以正则化伪逆闭式求出每个模型的“成功方向”，并研究逐题预测、模型选择及逐题预测聚合后的 benchmark 分数相关性。
- 论文结果：EmbedLLM 的整数据集 OOS 环境、768 维表示下，AUC 为 0.698、benchmark score correlation 为 0.882；EmbedLLM 对应结果为 0.685／0.866。较独立的 T5→BBH OOS 设置中，AUC 约为 0.61–0.65，分数相关性约为 0.37–0.56。
- 报告边界：OOD 结果受奇异值阈值影响；点积分数不是校准后的成功概率；高分数相关性不等同于低偏差。

### From Benchmarks to Skills

- 来源：TACL 2026，[ACL Anthology](https://aclanthology.org/2026.tacl-1.75/)。
- 方法：从 60 个模型在 44 个 benchmark 上的分数矩阵学习低维技能空间，再用少量多样化任务刻画新模型。
- 报告边界：研究对象主要是模型在 benchmark 上的聚合分数与技能表示，而非逐题成功概率。

## 规模外推与 benchmark 分数预测

### Hinted Scaling Laws

- 来源：2026，[arXiv:2611.02270](https://arxiv.org/abs/2611.02270)，[官方代码](https://github.com/tatsu-lab/hinted-scaling-laws)。
- 方法：联合拟合模型规模 \(C\) 与提示强度 \(H\) 对 benchmark 平均分的影响，并外推到更大模型的无提示表现（\(H=0\)）。提示通过截断参考解答、遮蔽恢复或与教师模型 logits 混合等方式构造。
- 论文结果：Delphi ladder 上，只使用至多 \(10^{20}\) FLOPs 的模型，对 \(10^{23}\) FLOPs 模型 GSM8K 准确率的预测误差在 3 个百分点内（目标实测准确率为 25.9%）；普通 scaling law 在相同小模型上低估 13 点。论文汇总的 GSM8K、AIME、HLE 选定预测任务中，中位误差由 21 点降至 4.3 点；19 个主要面板中，平均 hinted forecast 有 17 个优于基线。
- 与本项目的关系：观测来自逐题 hint／rollout，汇总为各模型、hint 强度下的准确率，再拟合 L(C,H) 并外推 H=0；§5 还比较每题少量 rollout 支持的模型排序。保留其“用可控帮助获取更有信息的能力测量”思路。把这种测量用于新题的逐题成功概率，需要单独建立与验证模型。五个家族中只有 Delphi 使用同配方完整预训练 ladder；logit mixing 要求教师及 tokenizer 兼容。

### Observational Scaling Laws and the Predictability of Language Model Performance

- 来源：NeurIPS 2024，[arXiv:2405.10938](https://arxiv.org/abs/2405.10938)。
- 方法：使用约 80–100 个公开模型在标准 benchmark 上的分数，经 PCA 构造低维能力坐标，预测下游平均分、agent 总分以及 CoT／Self-Consistency 的收益。
- 论文结果：前三个主成分解释约 97% 的 benchmark-model 矩阵变化，第一主成分单独解释近 80%。在 AgentBench／AgentBoard 上，可从较弱模型外推留出强模型的 agent 总分。作者报告约 10–20 个有代表性的模型即可复现不少核心结果。
- 报告边界：预测对象是跨模型聚合分数，而非固定模型的逐题结果；目标 agent benchmark 对弱模型已有观测标签。

### Anticipatory Evaluation of Language Models: Predicting LLM Benchmark Scores from Descriptions

- 来源：2026；早期版本题为 Look Before You Leap，[arXiv:2509.20645](https://arxiv.org/abs/2509.20645)。
- 方法：EvalCast 使用来自 1,519 篇论文的 2,290 个描述—结果对，仅凭自然语言任务描述和生成／评分配置预测固定模型的整个 benchmark 分数。
- 论文结果：GPT-5 在 2023–2024 和 post-cutoff 2025 划分上的 MAE 分别为 14.7 和 14.8 个分数点。匹配协议下的两两难度排序高于随机基线，真实分数差越大，排序越准；post-cutoff 与流式测试结果相近。
- 报告边界：目标模型主要限于 GPT-4／GPT-4o；描述由完成的论文重建，间接训练污染无法彻底排除。作者将其定位为粗略规划工具。

## 路由、表示与 shortcut 检验

### Dynamic LLM Routers are Often Misguided

- 来源：2026，[arXiv:2610.02762v1](https://arxiv.org/abs/2610.02762v1)。
- 方法：比较商业动态 router 与同成本简单基线，并分析 semantic matching 是否依据真实难度和能力分配模型。
- 论文结果：六个商业 router 在 14 个设置下均不能稳定超过同成本的简单随机基线。论文指出部分 semantic routing 更依赖题目来源／领域，而非实际难度与模型能力。
- 报告边界：主要研究路由决策及成本—性能关系，不提供逐题成功概率校准结论。

### Embedding Geometry Shapes LLM Routing

- 来源：2026，[arXiv:2610.19198](https://arxiv.org/abs/2610.19198)。
- 方法：研究语义及 hidden-state 表示的几何结构对路由和历史检索的影响，并包含 unseen task family 划分。
- 论文结果：语义近邻在留出任务族上可能检索到误导性历史；hidden-state 表示改善了部分留出族迁移，但部分改善与 answer format 有关。
- 报告边界：表示带来的收益与格式因素存在混合，不能全部归因于任务语义或模型能力。

## 部分生成与轨迹早期预测

### Certainty Is Not Just Correctness: Rethinking Token-Level Certainty in LLM Reasoning

- 来源：Zhou et al.，2026，[arXiv:2610.00296](https://arxiv.org/abs/2610.00296)。
- 方法：从已生成 token 的 next-token 分布计算 logit gap、self-certainty、entropy 等，分别研究同题不同 response 的正确性和固定模型下不同题目的经验正确率。
- 论文结果：5 个模型、AIME 2024／2025 和 GPQA-Diamond 上，完整 trace 的平均 cross-question C-index 为 0.740，而 within-question AUROC 为 0.615。prefix 的跨题排序信号约在 1,000 tokens 后趋于平台。用前 1,000 tokens 分配采样数时，生成 token 减少 82.44%，准确率下降 0.17–0.33 个百分点。
- 报告边界：使用部分生成，不是 prefill-only；最多观察 256 条 trace；阈值按模型另行校准。完整 TACS 还使用末端 voting，不能将全部收益归因于早期 prefix。

### EarlyEval: Cheaper Agent Evaluation via Early Outcome Prediction

- 来源：Shi et al.，2026，[arXiv:2609.02783v1](https://arxiv.org/html/2609.02783v1)，重点见 §III–V、§VIII。
- 方法：完整轨迹的最终官方标签监督其各个前缀；行为统计、任务／动作／反馈文本用于两个 LightGBM，分别拟合 \(y\) 与 \(1-y\) 并独立 Platt 校准。超过成功或失败阈值就停止，否则继续。两模型允许独立拟合，不增加标签信息；一个成功概率加上下阈值也能给出三种决策，论文没有直接比较这一对照。仅 SWE-bench Verified 使用 gold patch 相关特征，另两套无参考解特征。
- 论文结果：SWE-bench Verified（500 题）、TerminalBench（89 题）、Toolathlon（108 题）采用 leave-one-agent-out；推荐工作点减少约 13%–26% steps。SWE-bench Verified 上，提前停止覆盖 34.8%，其中 95.0% 判对，步数减少 26.0%，平均绝对 Pass@1 偏差 1.1 个百分点。95.0% 不是全体轨迹的准确率；总分中早判成功和早判失败的误差也可能抵消。
- 报告边界：外层留 agent，训练可见同题的其他 agent 历史；内部按题分 train／validation 做拟合与校准不等于外层留出新题。TerminalBench 另测排除相同模型或相同 scaffold。作者将其定位为已有历史的固定榜单上辅助迭代，而非替代可正式引用的实跑成绩。节省的步数／tokens 不能直接读作端到端时间或费用。

### Doomed from the Start: Early Abort of LLM Agent Episodes via a Recall-Controlled Probe Cascade

- 来源：2026，[arXiv:2607.06503v2](https://arxiv.org/html/2607.06503v2)，重点见 Method、Experimental Setup、Results。
- 方法：模型 × 环境 × 轮次分别训练 L2 logistic（\(C=1\)），由当前已生成动作最后一个 token 的 hidden state 预测最终失败；主表使用加简单行为特征的版本，消融中 activation-only 接近。前六轮设停止阈值，只提前判失败，控制完整执行原本会成功的运行被误停的比例；独立留样可为冻结后的规则做保留率认证，不是逐题概率校准。
- 论文结果：TextCraft、WebShop 做主实验，ALFWorld 做压力测试。前两套最强设置在 90% 目标成功保留率下分别节省 60.2%／54.9% 的生成 tokens，95% 目标下为 45.0%／41.5%。同环境整题留出，使用已记录轨迹回放；不是跨来源泛化，也不是 live latency。

### It’s the Problem, Not the Path: Budget and Difficulty Confounds in LLM Reasoning Trajectories

- 来源：Bulut，2026，[arXiv:2609.03436](https://arxiv.org/abs/2609.03436)。
- 方法：使用前 512 tokens 的 entropy、surprisal、分布差异和 hidden-state geometry 等统计预测最终成功，并与仅题目特征和 model identity 的基线比较。
- 论文结果：held-out baseline AUROC 为 0.828，加入早期信号后为 0.853；增量为 0.026，95% CI 为 [−0.054, 0.167]。首 4 个生成 token 的 hidden-state probe pooled AUROC 为 0.849，同题内部为 0.496。192K 条 DeepSeek-R1 生成上，不读取当前 trace 的难度代理 AUROC 为 0.873。
- 报告边界：确认性实验使用两个小型 4-bit 模型和较小题集，置信区间仍允许中等正效应；作者指出文本难度基线弱于真正的 prefill activation probe。

### Disentangling Task Difficulty from Run-Level Failure in Agent Failure Prediction

- 来源：EsfandyariDoulabi et al.，2026，[arXiv:2610.05572](https://arxiv.org/abs/2610.05572)。
- 方法：使用同一 model–task unit 的重复运行，分别比较 run-blind 难度预测、前若干轮行为／文本特征、公开 monitor 和 hidden states 对最终二元成功的预测。
- 论文结果：pooled AUROC 的正负样本对中，超过 99.93% 来自不同 unit。难度 oracle 的 pooled AUROC 可达 0.945，但同题同模型内部为 0.500。各种早期 monitor 的 within-task AUROC 通常只有 0.50–0.55。轨迹 replay 中，给任务分配计算优于依据当前 monitor 提前中止。
- 报告边界：主要研究 coding agents，部署部分是 replay；within-task AUROC 只在同时有成功和失败运行的 unit 上定义，与单次 deterministic 新题预测的估计量不同。
