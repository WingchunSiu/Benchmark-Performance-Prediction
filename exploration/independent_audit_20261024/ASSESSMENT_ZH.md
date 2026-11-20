# 独立评审：生成前的、针对指定 solver 的成功率预测

2026-10-24，America/Los_Angeles。此文是在阅读原始实现、复核 Modal 保存的实验文件、进行 CPU 重分析后写成。以前的解释只作为待检验假设。原实验与本次审计分别保存，没有改写旧指标，没有新生成回答或使用 GPU。

**判断：项目的问题成立，已有有用的预测基线；但当前实验没有回答“多少信息能够跨 target 共享”，也没有证明 target-specific 信息很少。最值得推进的是有限标签下的新 target 适配，而不是继续扩大独立 heads 的架构搜索。** 对原 null result，应该具体审查统计效率、校准和覆盖，而不能把所有可能原因一律视为已发生。

## 1. 数学问题及使用场景

令 t=(模型 checkpoint、system/user prompt 模板、thinking mode、decoding、输出预算、checker)，并固定其执行规则。对问题 x：

\[
p_t(x)=\mathbb E_{A\sim\pi_t(\cdot\mid x)}[R_t(x,A)].
\]

预测器只能使用生成前的信息 I，如文本、target 身份、历史 anchor outcomes，或可访问的 target prefill state。学习 q(I)，在预先指定的问题分布 D 和 target 权重 ν 上最小化

\[
L(q)=\mathbb E_{x\sim D,t\sim\nu,Y\sim\mathrm{Bern}(p_t(x))}
[-Y\log q_t(x)-(1-Y)\log(1-q_t(x))].
\]

固定 x,t 时，期望损失为 H_B(p_t)+KL(Bern(p_t)||Bern(q_t))。因此单次 outcome 的 NLL 就是合适的概率预测评价；不必先用大量 rollout 得到每题的“真 p”。如果预测器信息受限，其最优解是 E[Y|I]，未必等于完整条件下的 p_t(x)。固定 greedy solver 和确定性 checker 时，严格的逐题 p 是 0 或 1；模型输出的中间概率仍可表示受限信息下的预测不确定性，重复相同 greedy 请求不自动产生有用的概率测量。

建议先把实际用途限定为：**给定一个待处理问题，为固定候选 solver 清单输出成功概率，用于生成前的可靠性预估；接入新 solver 时只采集少量 anchor outcomes。** 这是概率预测服务，是否用于路由、预算分配是后续决策问题。当前可检验的 D 只是去重后的历史 MMLU 问题分布、ν 为三个 targets 等权；不是已经验证的真实用户问题分布，也不是数学长推理部署分布。

若使用真实部署分布，应保持其自然任务比例和成败比例。能力边界诊断是另一项评价，可以按独立 pilot 或题目元数据选题，不能把它冒充总体部署收益。若把候选 targets 换成更强系统，要重新检查覆盖，不能直接把本次结果外推。

在线应分别计量预测延迟、显存和额外 target prefill 次数；离线应分别计量共享训练成本和每个新 target 的标签/适配成本。当前 head 数量增加带来的在线矩阵乘成本很小，独立 head 的主要问题是统计效率与适配标签需求，不能把 head 参数数当成主要推理成本。

## 2. 对已有理论说法的修正

**你的质疑有依据，但“强 target 需要难题”与“需要 target-specific 排序”不是同一命题。** σ(θ_t−d(x)) 能同时表达强弱差异和能力边界移动。更宽题库有助于识别，却不保证多维交互存在。

还应细分两种 crossover。若 p_A(s)=σ(s)、p_B(s)=σ(2s)，s 从 −1 到 +1 时，A/B 的强弱顺序会反转，但两个 targets 对问题的排序仍完全相同。现有 a_t+b_t s、b_t>0 的基线已经允许这种 target 顺序反转。真正反驳共同问题排序的是：在可重复测量或可靠统计估计下，同两道问题 x₁,x₂ 满足 p_A(x₁)>p_A(x₂)，而 p_B(x₁)<p_B(x₂)。单纯比较两个学科的 A−B 均值正负还不充分，它可能对应共同难度轴的不同区段。

共同排序也是比当前基线更宽的假设：p_t=g_t(s)，g_t 可为任意递增函数。正 affine-logit 只是其中一小类。因此额外 head 的收益既可能来自更多问题信息，也可能是校准形状、优化或正则化差异。不能直接把其收益命名为“模型特有知识”。

给固定表征 H 和固定标量 S=f(H)，若两侧都允许任意条件概率预测，则最优 NLL 差为 I(Y;H|S,T)。但本次两侧是受限、拟合后的算法，而且都知道 T，故观察到的差值既不是 I(Y;T|H)，也不是“剩余特异信息”的估计。

在未裁剪的理论线性函数类中，独立向量确实包含平行向量的共享模型。总体 oracle 最优不会更差，但独立训练的有限样本风险没有此保证。原实现的共享分数先拟合 mean outcomes，再逐 target 校准；它不是联合优化的 rank-one likelihood。校准参数还限制 slope∈[0.1,5]、intercept∈[−5,5]。这些都是具体算法设定，不是 IRT 理论结论。

一次成败不一致不等于能力差异。旧代码对一对一错子集使用 σ(logit q_A−logit q_B) 作为条件胜率。其推导需要相应条件下的 outcome 独立性：若 j=P(Y_A=1,Y_B=1|I)，真实条件胜率为 (p_A−j)/(p_A+p_B−2j)；只有 j=p_Ap_B 才化成该 logit 差公式。即使随机种子在完整 x 上独立，在粗略特征/不准确概率上也不能直接代入。该子集统计只能作有假设的描述性诊断。

共享外部模型不是任意 target 私有知识的读取器。跨 target 泛化需要可学习的结构，或 anchors/描述符/内部状态等额外观测。三个 targets 都提供约 9,668 个训练标签的实验，是多 target 监督拟合；尚未测量新 target 的少样本适配或 zero-shot 泛化。

## 3. 已有实验究竟成立了什么

单 target 实验说明：在 GCM 历史 MMLU+TriviaQA 标签上，问题侧冻结 8B 表征的 logistic head 有明显预测价值，优于常数、文本和主题先验。LoRA 的原始 NLL 更差，验证集校准后没有检测到稳定优势。这支持在当前数据下使用冻结基线，不支持“微调表示无用”的普遍命题。

多 target 实验说明：用一次 4B/8B 外部 encoder forward，能够预测三个历史 model-policy 的不同成功概率；8B encoder 在同一 cohort 上取得更低 NLL，但成本也更高。它不是 4B-target vs 8B-target 比较，不是 self-state 优势实验，也没有测 end-to-end solver 加速。8B 预测器使用 non-thinking 模板，而历史 target 的逐行完整设置缺失，因此即使 checkpoint 名称一致，也不能保证这个 state 就是历史 target 的真实 prefill state。

截至这次审计，不能定论“最佳 predictor 架构”。能定论的工程基线是 frozen encoder + regularized head；已有 LoRA 结果不足以支持增加它的成本。4B 与 8B 的选择应由概率质量和部署成本共同决定，不能仅因 4B 更小就称它胜出。

## 4. 本次实际完成的 CPU 审计

代码：`audit_core.py`、`remote_audit.py`；预先记录范围：`protocol.json`；完整结果：`audit_summary.json`。读取、哈希验证和所有数组运算在 Modal 完成；仅返回汇总。本地 shared-assessor 实现与远端 code manifest 一致；单 target 的核心训练实现 value_training.py 也一致（启动控制脚本 remote_run.py 后来有变化）。所有旧 macro NLL 重算到 1e−12 精度一致。

固定已拟合模型、按题整行 bootstrap（保留三个 targets 的关联），新种子、3,000 次抽样：

| assessor | heads−shared NLL | 95% CI | 80% 检测能力的近似差异尺度 |
|---|---:|---:|---:|
| 4B | +0.001302 | [−0.001933,+0.004621] | 0.004668 |
| 8B | −0.000994 | [−0.002199,+0.000241] | 0.001776 |

最后一列用 (1.96+0.842)·SD(逐题平均损失差)/√3449 估算，是针对这些固定比较、iid questions 的设计近似，不是潜在信息的检测能力，也不包含训练、调参、题目来源聚类和多重比较。按同一方差估计检测 0.002 的 4B 比较约需 18,793 题；检测 0.005 约需 3,007 题。换模型/算法后方差会变，不能机械照搬这些样本量。

这些区间不是毫无信息：在固定模型、当前 D 和抽样假设下，不支持本次 4B heads 存在 0.005 NLL 的平均优势。但它们没有约束未拟合出的更好 target-specific 方法，也不能宣布两类模型总体等价。8B per-target 差异方向不同，但每个区间也都跨零，不能挑选其中两个 targets 声称稳定收益。

**“题都太容易”不是当前总体结果的充分解释。** 32B target 有 646/3449 个失败。按验证集预测四分位确定切点，再用于 test，其最低分一组在 8B assessor 下有 827 题、记录成功率 62.27%；4B assessor 对应组有 914 题、成功率 64.11%。这是共同难度轴定义的组，不是已知真实逐题 p，但足以反驳“整体几乎全对”。它仍不能证明跨任务能力边界覆盖充分。57 个学科的验证题数中位数只有 8，最少 1，细粒度结论尤其脆弱。

**正则化搜索存在边界问题。** 6 个 hidden-state 独立 heads 都选择最小 C=1e−4，即给定网格最强的收缩；不能称为充分调优后的最佳线性独立 heads。选择边界不证明扩展一定有收益，但应在扩大模型类别前修复这一比较。

**校准影响概率质量，却不能单独解释全部 null result。** 验证集成功率为 77.71%、75.11%、83.79%；测试为 75.04%、70.51%、81.27%。拟合后的 affine calibration 在 test 上平均高估约 2.2–4.8 个百分点。独立 4B heads 的 raw→calibrated macro NLL 为 0.483359→0.486725，8B 为 0.469766→0.473044。不能因此事后选择 raw 版本并宣布胜利：原协议主比较用校准后概率，raw shared 又尚未充分条件化 target 身份。

将验证题整行 bootstrap 300 次、固定原 head 与 C、重拟合校准，4B heads−shared 差异的 2.5/50/97.5 分位为 [−0.000705,+0.001253,+0.002971]，只有 6.3% 的重采样为负；8B 为 [−0.001743,−0.001013,−0.000207]，98.7% 为负。这只是校准样本敏感性，不是包含测试或训练不确定性的 CI。它不支持“校准波动掩盖了一个明显的 4B heads 优势”，也不能让 8B 的测试区间凭空变显著。

旧条件胜率诊断也值得降级：实际三对 disagreement 为 16.6–19.5%，把共享预测概率代入条件独立式所得为 28.6–32.2%。这个差距可能来自遗漏的共同题目因素、边际概率误差或 outcome 依赖，不能识别其中哪一种；它足以说明不应把该公式当成已验证的解释模型。

## 5. 文献与数据来源审查的实际影响

[GCM](https://arxiv.org/html/2509.24988v2) 已明确研究 answerless correctness prediction 和 self/cross 比较；这种任务本身不需要宣称新颖。[Amortized Model-based Evaluation](https://proceedings.mlr.press/v267/truong25c.html) 以内容预测难度并结合 IRT；[ATLAS](https://proceedings.mlr.press/v306/li26fx.html) 的能力测量与信息选题可以启发诊断，但估计一个模型的总体 ability 不等同于准确估计每一道题的成功率。[Sonata](https://machinelearning.apple.com/research/adaptive-thinking) 预测 query-prefill 的 self-consistency，不能把它的结果当成 correctness prediction 的保证。

重新读取三份 Gnosis dataset cards 并固定 revision，详见 `gnosis_metadata_audit.json`。4B-instruct 与 4B-thinking 分别明确指向 Qwen3-4B-Instruct-2507 和 Qwen3-4B-Thinking-2507，均不是原锁定 Qwen3-4B。8B card 本身没有补齐所有 generation/selection provenance。

更关键的是 [Gnosis 数据处理文档](https://github.com/Amirhosein-gh98/Gnosis/blob/1417f2103174d5ab00ed1fd48c8aa562365103ab/DATA_PREPROCESS.md) 和对应代码：训练流程包含按 all-correct/all-wrong/mixed 分桶、可配置重采样；当前 merge_sft_data.py 中 ONLY_PARSED=True、MIXED_STRATEGY='downsample'，会过滤无法解析的样本，且可能改变题内 completion 比例。现有源码不证明每份公开文件都使用这些默认值；但在缺少每次发布的 manifest 时，不能认证它们是未经结果相关筛选的完整 outcomes。不能仅因“包含失败”就当作自然分布数据。需要原始 verified shards、实际选择配置或可计算的纳入概率；对于已删除且纳入概率为零的失败，后续校准无法恢复。

因此本轮没有下载 Gnosis 的大规模 trajectories，也没有据此启动 4B-target 的 GPU 比较。源码与 cards 的小型审计材料存本地；不是把未来实验改成使用 2507 的隐含决定。

## 6. 最小下一实验：先检验新 target 的适配需求

最有用、可证伪的问题是：**给一个共享 predictor，再给新 target K 个完整 outcomes，两个校准参数是否够用；允许收缩的 target-specific residual 是否有可复现的概率收益？** 它直接回答实用需求，并比解释“共享信息百分比”更容易识别。

第一步可只用已有三个 targets 和现有 4B features，在 CPU 做 leave-one-target-out 的探索性模拟。每次仅用另外两个 targets 的训练 outcomes 拟合共享分数；被留出 target 的任何标签不参与该共享分数训练。不能沿用目前用三个 targets 共同训练的 shared score，否则已看过所谓新 target。

对留出 target，固定 K=128、512、2048 的训练区 anchor 子集，使用 outcome-independent、按题固定的抽样与 5 个预先指定抽样种子。K 计入所有适配、调参和校准标签，不能额外无偿使用 691 个该 target 的 validation 标签。使用 anchors 内部分组交叉验证选择收缩和校准形式；其他 source targets 可用于事先选共享 encoder/超参数。原 3449 题 test 只比较锁定预测，本轮仍必须标为探索性，不能因新拟合就重新称为 untouched test。

只比较三种适配：

1. 共享分数上的 target-specific affine-logit calibration。
2. 同一共享分数上的低自由度递增校准，控制概率形状限制。
3. 同一 score 加一个 L2 收缩的 target residual；显式包含 residual=0 候选。从 shared 解 warm-start，适配预算相同。正则化网格覆盖旧边界之外，禁止看 test 后拓展。

第 3 项若胜出，直接支持“在当前信息和标签预算下，额外适配有预测价值”；不自动证明私人知识或真正不同的问题排序。对结构解释，需要进一步用 shared score 上同样灵活的校准和共同表示修正做控制，而不是以此最小实验包办所有理论问题。第 3 项若不胜出，只能约束这个读出与预算，不能排除别的特异信号。跨家族泛化、4B-target，以及目标 prefill 的价值仍留作独立问题。

具体读出可锁定为 logit q_t=g_t(s)+v_tᵀh：h 仅用 source-training 标准化；g_t 用 3 段递增线性函数，结点由 source-training 的 s 三分位确定；residual 的目标为 summed Bernoulli NLL+||v_t||²/(2C)，C∈{1e−6,1e−5,1e−4,1e−3,1e−2}，另有 v=0 的精确候选。只在 anchors 内做三折选择，再用全部 K anchors 重拟合；不额外套用一次免费 target 校准。affine 是 3 段斜率相等的子类。g_t 的斜率保持正数，三个模型的优化容差、输入和标签预算一致。这里 v 与 s 的方向可能冗余，L2 会给出某种拟合分解；不对其系数做“知识”解释，只比较预测风险。为了先验证流程，可从留出 Qwen2.5-32B、K=512 这一格开始，阳性对照通过后才扩展完整表；这不会被称为 4B-target 实验。

**运行真实适配对比之前应先做检测能力闸门。** 在现有问题特征上建立无交互的模拟 null，再注入已知可读出的 target×subject 或特征方向 residual，选择幅度使 oracle NLL 收益约 0.002、0.005、0.01；保留实际题数、K、target 权重和完整调参流程。另加仅改变单调校准形状的对照，避免把 calibration misspecification 当作交互。每一设置用 200 次模拟，报告误报率、检测概率及二项区间。200 次在检测概率 0.8 附近的 Monte Carlo SE 约 0.028；它能区分严重无力和基本可测，不能支持精细的 power 差别。

若 0.005 的已知可读出信号也经常检测不到，就不能把真实 null 当成有解释力的证据。若该尺度上达到约 80% 检测、null 误报合理，再运行一次锁定的真实对比。0.005 是本轮根据旧比较方差选的工程敏感性尺度，不是用户已经认可的价值阈值。旧 4B 比较在 3449 题下 MDE≈0.0047，说明选择这一尺度有经验基础；新算法必须自己通过模拟，不能继承旧 power。阳性对照只验证被注入、能由现有 features 读取的信号，不验证任意真实知识差异。

若之后确实需要原版 Qwen3-4B vs 8B 的受控 target 比较，才补采样：先锁共同 prompt/mode/budget/checker，保留失败、截断和无法解析的结果，使用独立、覆盖宽难度的 pilot 决定诊断题库。主要 held-out NLL 不要求每题大量 repeats；repeats 只服务于逐题概率差、随机性分解和 checker 一致性。不可用同一批 noisy outcomes 同时挑选“分歧题”并确认分歧。K 与题数要从 pilot 的题间/题内方差及希望辨识的差值确定，而非直接照搬 4 或 16。

重复采样的收益也有上限：对固定两个预测器，单题平均损失差的方差可分成题间差异与题内 rollout 噪声；若每题独立重复 K 次，总体均值的方差形如 [Var_x(E[d|x])+E_x Var(d|x)/K]/n。增大 K 只能减少第二项，不能修复问题覆盖不足，也不能让 100 道题变成 1600 道独立题。K=1 的 NLL 对期望风险仍无偏，因此“没有 repeats”不构成对现有预测效果评估的否定。

本轮已完成前置数据和测量审计；上述适配与 power 闸门是下一轮锁定方案，尚未声称执行。没有必要现在启动更多 solver generation 来回答原来的 null result。

## 7. target 自身 prefill 与外部 predictor 的取舍

若已决定调用一个可访问内部状态的 target，且 prefill 可以直接复用其 KV cache，自身 probe 的边际成本可能很低；这时另跑 4B 不一定划算。若要在调用任何大模型前评估多个候选 targets，或 targets 仅提供 API，一个共享外部 predictor 更有部署价值。两者应在同一目标 policy 和同一题目上比较概率质量，并以真实的 prefill 复用方案计成本。

当前实现 use_cache=False、assessor 模板与历史 target 配置不完全一致，所以已有时延不能支持“免费复用 target prefill”的说法。更强 encoder 赢得所有 target，也不等于 self-state 有优势；至少需要相同 targets 的交叉 encoder 对照和匹配的训练/校准预算。

## 8. 课程交付与保存

[课程页](https://usc-csci467.github.io/project)要求最终方法比线性分类器更先进、相对于 midterm 有实际方法改动，并允许有充分分析的负结果。已有 LoRA / MLP 工作可以形成非线性方法比较；不必为了制造正结果继续添加架构。最终报告应根据真实 midterm 内容说明新增方法，包含随机 development error audit，并更新旧 proposal 中尚未执行的 general decision training/GSM8K 叙述。此轮没有擅自改写 proposal 或提交内容。

审计 run：Modal volume `cs467-public-outcomes-20261023`，`/runs/cs467-independent-audit-20261024-v1`。完成的 CPU app：`cs467-independent-audit-20261024`；没有碰其他 workloads。首次审计的 JSONL reader 把合法 Unicode 分隔字符误当换行，失败后修正为逐物理行读取并重新运行成功；旧实验读取器本来已正确处理，此问题不影响旧指标。源码、协议与摘要均有保存。

复现命令（在 project 目录）：

```sh
/opt/miniconda3/bin/modal run exploration/independent_audit_20261024/remote_audit.py
```

已经完成的 run 会返回已保存摘要，不覆盖结果。若修改分析算法，应使用新的 output run ID。所有权重、features 和逐题数组仍在 Modal；本地只有代码、公开源码/card 和小型汇总。
