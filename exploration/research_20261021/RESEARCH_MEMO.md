# 从结果标签到成功率预测：研究建模与实验建议

2026-10-21（America/Los_Angeles）。本轮是文献研究和实验设计，没有启动新的 GPU 任务，也没有修改原 proposal。这里的方案与 hypothesis 都尚未执行。

建议主问题：**在固定 solver 下，训练时利用它未来计算产生的额外监督，能否在不生成解答的情况下，比仅用成功／失败标签更准确、以更少标签预测新题的成功概率？** 模型身份和题目难度作为必要对照；证明特殊的“自知能力”不作为项目成立的前提。

## 1. 一个有明确对象的建模方式

把 solver 看作固定随机 policy π，状态 s 是完整题目、已生成前缀及剩余预算，终局奖励 R 是外部检查器判定的成功指标。需要学习的是

\[
V^\pi(s)=\mathbb E_\pi[R\mid s],\qquad p_\pi(x)=V^\pi(s_0(x)).
\]

这属于 **policy evaluation / value-function approximation**；训练可以完全使用监督学习，不需要更新 solver、不需要训练路由策略，也不需要实际做 RL。词语“amortized”强调昂贵轨迹用于离线训练，在线只做廉价预测。固定 solver、固定采样设置时，输入题目就足够定义目标；换模型或换设置必须重新条件化。

价值函数的经典起点是 [Sutton 1988](https://doi.org/10.1007/BF00115009)。[UVFA，ICML 2015](https://proceedings.mlr.press/v37/schaul15.html) 的相关启发是将预测对象显式条件化；原论文条件化的是 goal，不等于它已经解决任意 LLM policy 的泛化。

另一条更早的家谱是 empirical performance models：[Rice 1976 的 Algorithm Selection Problem](https://www.sciencedirect.com/science/article/pii/S0065245808605203)，以及 [Hutter 等，AI Journal 2014，Algorithm Runtime Prediction](https://www.sciencedirect.com/science/article/pii/S0004370213001082)。后者用问题特征和算法参数预测未见实例上的算法运行表现。它们说明应当将 solver 身份与实例共同建模；运行时间与成功概率仍是不同目标，不能把相关结果当作我们的预测精度保证。

每题 K 次独立同 policy 尝试，成功 S 次：S|x ~ Binomial(K,pπ(x))。使用二项似然

\[
L_{outcome}=-S\log p_\theta(x)-(K-S)\log(1-p_\theta(x)).
\]

无需把 S/K 当成精确真值。K 相同时这与现有 soft-label BCE 只差统一常数。K 不同时必须事先说明是每题等权还是每条 rollout 等权。K=4 时单题成功率估计的最大标准差为 0.25；更多 prefix 不能把四条独立轨迹变成数百条独立样本。

## 2. 文献地图：哪些已经做过，哪些可以借用

下面只使用作者论文、正式论文集或官方模型说明作为依据。标为预印本的结果不作为已经确立的普遍规律。前几篇查看了方法、实验设置和限制，后面的理论或架构论文用于定位与借鉴；这不是穷尽性 novelty 审查。

| 工作 | 已有证据／与项目的关系 | 成熟程度与边界 |
|---|---|---|
| [Language Models (Mostly) Know What They Know](https://arxiv.org/html/2207.05221v4#S5), 2022 | P(IK)：用多次回答的对错训练独立 value head，在回答前预测成功；还比较自己与其他模型。 | 直接先例；不能把新增 head 预测成功当新想法。 |
| [No Answer Needed](https://arxiv.org/html/2509.10625), 2025 / 2026 修订 | question-only hidden-state probes；报告知识任务可迁移、数学迁移较弱。 | 预印本；相关信号不等于特殊自知。 |
| [LLMs Encode Their Failures](https://arxiv.org/html/2602.09924), 2026 | 生成前预测 policy-specific success；长推理设置下 probe 变弱。 | 原 proposal 已引用；本轮核对了方法和限制，不能把复现包装成新发现。 |
| [Masked by Consensus](https://arxiv.org/html/2604.12373), 2026 | 同题 self/peer probes，在模型对错不一致子集比较；事实任务有自身优势，数学任务无一致优势。 | 预印本；主要 greedy 输出，不是多次随机采样成功概率。 |
| [Future Confidence Distillation](https://arxiv.org/html/2607.07626), 2026-07 | post-solution probe 的分数监督 pre-solution predictor，直接提供训练路线。 | 预印本；greedy、筛选类别比例，主要 ECE/AUROC；不能直接当自然分布下随机成功率的证明。 |
| [Semantic Entropy Probes](https://arxiv.org/html/2406.15927), 2024 | 用多次采样获得的语义熵训练廉价 probe，包含生成前位置。 | 可借鉴“预测模型自身输出分布统计量”；熵不等于正确率。 |
| [PredictaBoard](https://aclanthology.org/2025.findings-acl.790/), Findings ACL 2025 | 将 instance-level performance predictor 称为 assessor，并评估可预测性。 | 正式发表；提供任务定位和评估思路。 |
| [100 instances is all you need](https://arxiv.org/html/2409.03563), 2024 | 用少量 anchor 题上的表现表征新模型，再预测新题表现；OOD 变弱。 | 预印本；适合作为 model-conditioned 外部基线。 |
| [IRT-Router](https://aclanthology.org/2025.acl-long.761/), ACL 2025 | 显式建模模型能力和问题属性，包含多维交互。 | 正式发表；不能只击败一个常数先验或单维难度就声称模型特异性。 |
| [Learning Compact Representations of LLM Abilities via IRT](https://arxiv.org/abs/2510.00844), 2025 | 能力、问题区分度和难度共同预测成功。 | 预印本；模型与题目交互已有成熟建模先例。 |
| [Generalized Correctness Models](https://arxiv.org/html/2509.24988), 2025 / 2026 修订 | 使用目标模型身份和历史行为；包含 answerless 消融。 | 预印本；主实验不少是 answerful，不能全盘挪作生成前方法。 |
| [Looking Inward](https://modelintrospection.com/), ICLR 2025 | 自我行为预测与跨模型预测，及修改行为后的预测检验。 | 正式发表；主要简单行为任务，不能外推到复杂数学成功率。 |
| [Learning Using Privileged Information](https://www.jmlr.org/papers/v16/vapnik15b.html), JMLR 2015 | 训练时可获得、推理时没有的信息可以辅助学习。 | 成熟框架；能否帮助取决于信息与任务及学生的关系。 |
| [Unifying distillation and privileged information](https://arxiv.org/abs/1511.03643), 2015 / 2016 | generalized distillation，将 richer teacher 与受限 student 联系起来。 | 理论起点；不是所有未来信息都能被无损压缩。 |
| [Distilling Step-by-Step!](https://aclanthology.org/2023.findings-acl.507/), Findings ACL 2023 | rationale 作为额外训练任务，帮助小模型学习。 | 正式发表；原目标是任务预测，不是预测某固定 solver 的成功。 |
| [The Predictron](https://proceedings.mlr.press/v70/silver17a.html), ICML 2017 | 学习抽象 latent dynamics，通过有限内部展开预测 value。 | 成熟架构先例；原实验不是 LLM，移植是我们的待测方案。 |
| [Causal Distillation for Language Models](https://aclanthology.org/2022.naacl-main.318/), NAACL 2022 | 蒸馏干预下的教师行为，超出仅匹配普通 hidden states。 | 正式发表；有启发，但对当前课程项目实施成本较高。 |
| [Improving Value-based Process Verifier via Low-Cost Variance Reduction](https://arxiv.org/html/2508.10539), 2025 | 利用相关未来状态的 MC 估计研究 value 标签方差。 | 预印本；降方差需要条件和协方差核算，不能说复用轨迹自动增加样本。 |
| [Post-Training Shifts Confidence](https://arxiv.org/html/2607.13753), 2026 | 对比 SFT/RL/OPD 在推理不同阶段的置信信号。 | 预印本；提示训练目标会影响信号位置，不能当我们的监督配方已有效。 |
| [Pause Tokens](https://arxiv.org/abs/2310.02226), ICLR 2024；[Coconut](https://arxiv.org/abs/2412.06769), 2024 | 增加隐藏计算、连续 latent 推理的架构参照。 | 原目标主要是解题；只作为低预算预测计算的扩展，不能据此扩大项目到解题。 |

Muse Glimmer 的[官方说明](https://research.meta.ai/blog/introducing-muse-glimmer-open-agentic-model)把 pretraining 描述为 logit distillation，posttraining 包含 on-policy distillation 和 RL。它支持“把昂贵教师计算摊销进训练”的类比；它蒸馏的是生成分布，而我们的目标是固定 policy 的成功概率，两者不能直接等同。

## 3. 推荐主线：先改变监督，再判断是否需要改变架构

### 假设 H1：未来计算作为训练期信息，能改善廉价成功率预测

这是有先例、但仍可认真测试的假设，不声明为全新方法。对同一个输入 x 收集固定 solver 的轨迹 τ 和结果 R。学生输入只允许 x；教师可以看到训练轨迹。

最小版本先复现 future-confidence 路线：

1. 使用训练题的 post-solution hidden states 训练 correctness teacher T。
2. 以题目为单位做 K-fold cross-fitting，生成每条训练轨迹的 out-of-fold 教师分数。不得把同一道题的另一条轨迹分到教师训练侧。
3. 每题聚合这些分数为 t̄(x)，训练题目侧预测器。
4. 比较纯 outcome 监督、纯教师监督、两者混合；学生架构和在线输入保持一致。

示例目标：

\[
L = L_{outcome} + \lambda\left(p_\theta(x)-\operatorname{stopgrad}\bar t(x)\right)^2.
\]

λ 只在验证集选；允许 λ=0。各主方法获得相同的验证集校准机会，避免只给某一种方法做校准。先训练 frozen MLP；只有额外监督确实有收益后，再比较相同输入和 head 的 LoRA，不把改参数数量作为主要研究变量。

**关键数学限制。** 令 Z 是某个未来前缀。如果教师恰好等于 Vπ(x,Z)，则期望塔性质给出 E_Z[Vπ(x,Z)|x]=pπ(x)。但任意回答后 probe 不自动具有这个性质。纯蒸馏学到的是 E[T|x]，其相对真实成功率的偏差是 E[T−R|x]。教师整体校准良好，也不保证这个逐题条件偏差为零。完整轨迹加完美检查器最终只给出 R，本身不会比同样数量的 R 凭空多出独立统计信息。

因此，蒸馏潜在收益应被理解为更好的表示、归纳偏置或平滑监督，需要与普通 label smoothing 和校准对照。这段是本备忘录的推导与设计判断，不是声称某篇论文证明了我们的收益。

**必要对照：**同样的 hard/soft 标签；调优后的 label smoothing / validation calibration；仅文本特征的教师；在共享难度桶内打乱教师额外信号。真正的检验是它是否超出这些对照，而不只是降低一个 ECE 数字。

### 假设 H2：成功率之外的模型行为统计量，可以提供更可迁移的辅助监督

借鉴 SEP，但不把不确定性当正确性。对同一组 K 个可规范化的最终答案，除了成功数，还计算答案一致率：

\[
\hat c(x)=\binom{K}{2}^{-1}\sum_{a<b}\mathbf 1[A_a=A_b].
\]

这是 Σ_j P(A=j|x)^2 的无偏 U-statistic（采样独立且答案规范化可靠时）。同一批 rollout 就能构造，不需要外部 LLM judge。给预测器另加一个一致率 head，检验是否帮助主成功率 head 泛化。答案熵也可测试，但小 K 的 plug-in 熵有有限采样偏差，不宜作为第一项新目标。

一致率高可能是稳定正确，也可能是稳定错误，不能替代主标签。必须特别分析“高度一致但错误”的题；多任务成功也不意味着预测器知道正确答案。先将此路线作为与 H1 并列的独立实验，避免一次堆叠所有 loss 后无法归因。

### 假设 H3：低维未来计算比一个静态 head 更适合近似 value

只有 H1/H2 暴露出表示或容量瓶颈时，再做架构扩展。受 Predictron 启发，定义 z0=P(hπ(x))，用小的共享 recurrent cell 做 z(k+1)=F(z(k))，最后输出成功率；比较 0、1、2、4 步内部展开。

这是一种待测的 value approximator，不要求重建每一个思维链 token。不要直接声称“小网络模拟了 solver 的全部推理”。如果使用整段未来 hidden state 的逐元素 MSE，一个未来随机路径未必可由题目预测，且其条件均值未必是有用的计算状态；优先蒸馏与 value 有关的投影或统计量。

必须对照同参数量和近似 FLOPs 的加宽/加深 MLP；并同时报告额外在线计算。单纯增加层数后变好，不构成隐式规划机制的证据。

## 4. 数据怎样改变，才能区分解释

### 主实验：固定 policy 的新题泛化

- 先复用已保存的训练轨迹、对错标签与权重；post-solution 特征需要重新前向提取，这不是零成本。
- 上一轮看过的 400 道 test 现在只能用于诊断；新方法的最终报告应另锁未看过的测试题。
- 方法训练、教师训练、cross-fitting、校准、超参数搜索都只使用训练/验证题；同源改写题也按原题分组。
- 保留自然成功率分布。不因为失败稀少就按结果筛出“更均衡”的 test，然后声称自然分布校准。
- 主评估直接对独立的 rollout 结果计算 Brier/NLL，不把有限次通过率当精确 oracle。模型差异按题目 cluster bootstrap；训练至少多个 seed。
- 固定总 rollout 预算，比较“更多不同题、每题少采样”和“更少题、每题多采样”，例如 1000×4、500×8、250×16；这些数仅是设计示例，不是本轮新增实验。
- 更强学生如需更多训练 compute，要与“相同 offline compute 用于再收集标签”比较；在线成本与 offline 总成本分别报告。

### 模型特异性：作为解释性检验，不是成功的必要条件

相同题目上运行两个或三个 solver/checkpoint。每个目标模型都有自己的结果标签。比较：

1. 文本 + 每模型常数/校准；
2. 文本 + model identity / anchor 表现向量；
3. 多维 IRT / 低秩模型与题目交互；
4. 目标模型自身表示与 peer/通用表示，匹配预测头、训练规模和调参机会。

诊断性分解可以写作 logit p_m(x)=a_m+d(x)+r_m(x)，但 a、d、r 不是天然可识别的真实因果因素；需要约束或直接比较可检验的预测模型。单维难度是起点，不能代替多维 IRT 等更强对照。

重点看同一道题不同 solver 的概率差异，以及模型对错不一致的诊断子集。不要在“恰好一对一错”子集上专门训练再声称发现自身知识；这个筛选会产生可被利用的负相关。随机单次采样导致的不一致也可能只是噪声，需要独立重复来确认。

如果想测试 solver 更新后的迁移，先用旧 checkpoint 训练，再锁定新 checkpoint、允许的 anchor 校准量和测试问题。通用文本预测器不读取新 policy 信息，不能期待它自动知道模型变化。不同模型 hidden states 的维度、基底与尺度也不保证对齐；共享 head 的跨模型失败不能直接解释成没有能力信息。

## 5. 一个最小、能得到答案的项目矩阵

| 编号 | 输入 | 训练监督 | 能回答什么 |
|---|---|---|---|
| A | question 的固定 hidden state | Binomial / outcome BCE | 现有强基线，避免只和 TF-IDF 比较。 |
| B | 与 A 相同 | 调优的 smoothing + calibration | 蒸馏收益是否只是概率平滑。 |
| C | 与 A 相同 | out-of-fold future-teacher + outcome | 未来计算监督是否在相同在线成本下有增益。 |
| D | 与 A 相同 | outcome + 一致率辅助任务 | 模型自身分布统计量是否改善泛化。 |
| E（条件扩展） | 相同题目表示 + 小 latent recurrent cell | C 或 D 的胜出监督 | 静态 readout 是否受限于计算深度。 |

先做 A/B/C/D，冻结 solver；不要同时开展一般 decision SFT、模型 routing、真实 RL 更新和大型架构改造。C/D 哪个有效再扩展哪个；全都无效也能给出清楚的失败边界。无需发明新的头部名字。

三个主结果图足够：训练标签数—Brier；在线预测成本—Brier；ID 与预先定义 shift 下相对强基线的改善。AUROC、校准曲线和 selective risk/coverage 辅助解释；ECE 不单独担任主要结果。所有方法始终比较同一 solver 的同一批独立结果。

理想正结果：C 或 D 在自然分布的独立新题上降低 Brier/NLL，在等标签量或等总 offline compute 下保留收益，并在预先指定 shift 上超出文本、平滑、peer 表示等强对照。

有解释力的负结果：只在 ECE 上好转、经校准后优势消失，说明主要是校准；只在某些题型有效，说明泛化范围有限；自身表示没有特殊优势，但 C/D 仍提升预测，项目依然可以成立；所有训练修改均无效，额外少量 latent 计算才有收益，则支持计算限制而非单纯监督不足，但还需要 matched-capacity 对照。

## 6. 与课程要求的关系

[课程说明](https://usc-csci467.github.io/project)要求 dataset、明确 test 与 metric、baseline、错误分析；最终方法需比 linear classifier 更先进，且不能只改超参数。成功率预测使用自建 outcome dataset，MLP、多任务或蒸馏都可以形成具体的方法比较。网页未要求论文级算法新颖性，但研究动机与对照需要清楚。topic 和 method 可以调整；页面另有大幅改题需与 staff 沟通的说明。上述主线仍保留原 proposal 的生成前成功率预测任务。

## 7. 当前判断

值得探索的不是“成功率回归是否存在”，而是：**以什么训练信号、多少离线数据和多少在线计算，能学到一个跨新题仍可靠的 fixed-policy success forecast？** 这有成熟的 value-learning 与 privileged-information 框架，也有直接的 LLM 先例和负结果，适合用受控实验推进。

最推荐 H1 为主线、H2 为独立辅助路线；H3 留作前两者结果支持后的架构扩展。新的研究价值应来自严格回答“未来计算监督到底增加了什么、在哪些分布与预算下有用”，不来自将一个预测头改称 decision model。这个组合是否已有完全相同实现仍需进一步 novelty 核查，不能保证原创。
