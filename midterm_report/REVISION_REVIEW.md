# 2026-11-01 写作修订与当前不足

**后续课程要求核查：** [完整要求](https://usc-csci467.github.io/project)对final明确要求一个相对midterm新增/实质改进的方法，超过仅调超参数，并高于线性分类器。当前midterm方法要求已覆盖；现有MLP已在midterm，不能直接当作final新增方法。仅改数据覆盖和开发选择的计划不足以稳妥满足final方法要求。详见COURSE_REQUIREMENTS.md；尚未启动新方法。

## 采用的写作方法

用户提供的 [Research Paper Writing skill](https://github.com/Master-cai/Research-Paper-Writing-Skills/blob/main/research-paper-writing/SKILL.md)，尤其是 [Introduction](https://github.com/Master-cai/Research-Paper-Writing-Skills/blob/main/research-paper-writing/references/introduction.md)、[段落反向提纲](https://github.com/Master-cai/Research-Paper-Writing-Skills/blob/main/research-paper-writing/references/does-my-writing-flow-source.md) 和 [Paper Review](https://github.com/Master-cai/Research-Paper-Writing-Skills/blob/main/research-paper-writing/references/paper-review.md)。

先确定主线，再逐段修改；每段一个主要意思；每个主要结论对应证据。将受控实证发现写清楚，不把简单head包装成新架构，不把原因假设写成已验证结论。

## 紧凑提纲

1. 昂贵能力评估提供动机；一次训练成本可在反复预测中摊销。
2. 固定solver与策略，预测新题成功概率，聚合成benchmark成功率。
3. 生成前表示加小head；当前用8B短任务做受控验证。
4. 固定预算的覆盖面对照是已有贡献；困难题的概率高估是关键不足。
5. 后续改进围绕概率准确度与泛化，保留logistic主线。

## Introduction 段落角色

| 英文段落 | 角色 | 主要信息 |
|---|---|---|
| Opening | 动机、方法、范围 | 数学推理评测需要生成并评分大量解答；当前固定8B，数学训练和数学/科学迁移测试。 |
| Task | 定义 | 输入题目，输出固定策略的成功概率，均值估计benchmark表现。 |
| Changes since the proposal | 变更 | 改用冻结solver与小head；general decision pretraining尚未测试。 |
| Progress | 证据、局限 | 796题覆盖面对照、2,396题final-layer结果、困难/非数学题的概率误差。 |

修订后的段落见 main.tex。反向提纲检查：每段均连接到低成本能力预测；结果与长期目标分开。

## Claim-evidence map

| Claim | Evidence | Status |
|---|---|---|
| 数学推理的直接评测需要生成和评分大量解答，提前预测具有成本动机。 | 当前数学任务的采样/评分流程及生成与特征提取时间。 | Supported within current scope；agentic仅为相关/长期应用。 |
| 拟合后的head可反复用于新题。 | 冻结模型的新500题评估，无重新拟合。 | Supported within fixed solver/policy；不代表已验证新checkpoint。 |
| 固定796题预算下mixed优于GSM8K-only。 | generalization_eval_20261028/evaluate.json：九组NLL下降29.9%，新来源下降34.7%。 | Supported empirical finding。 |
| 原final-layer logistic整体最强。 | 九组NLL0.30527；新500题NLL0.29654。 | Supported for tested methods/settings。 |
| 最强head在困难题上也有重要均值偏差。 | frozen_eval_20261101/historical_audit.json：AIME40.786%/23.333%，高估17.453pp，95%区间[9.557,24.488]pp。 | Supported；原final head，不是mixed或LDA。 |
| 选择题模板不能完全解释当前非数学误差。 | prompt_domain_20261101/evaluate.json：同模板MMLU math/science各24题，预测89.6%/89.8%，实测91.7%/72.9%。 | Exploratory；题目不同，不是因果领域实验。 |
| 增加hard/non-math outcomes会改善误差。 | 已有错误模式提供动机，尚无该干预的完整结果。 | Needs experiment；仅写为假设。 |
| 多领域开发选择会改善层/正则化选择。 | 数学dev偏好layer24，其broader-test表现差。 | Motivated, needs controlled comparison。 |
| 已能预测checkpoint变化和agentic表现。 | 当前证据不足。 | Unsupported；正文只写范围边界。 |

## 当前不足，按对目标的影响排序

1. **困难题benchmark均值高估。** 原final head在AIME上AUROC0.820，但预测40.8%对实测23.3%；高估区间明确为正。这直接影响能力估计。新500题四组数学AUROC约0.75--0.91、NLL优于常数，且各组均值偏差区间覆盖零，所以不能说原head全面失效。
2. **迁移及开发选择不稳定。** 数学dev曾偏好科学表现很差的layer24。原final head也在小规模MMLU science上高估；替代head的巨大失败不能算到原head头上。措辞变化还会改变真实难度：science只交换Solve/Answer首句，实测72.9%变85.4%，预测89.8%变89.9%。
3. **原因尚未分开。** 训练覆盖、正则化、读出容量、表示选择都可能影响结果。已有MLP用layer24，不是与最佳final-layer logistic匹配的容量对照。2,396题的393次失败来自270道至少失败一次的题；失败覆盖有限，但4,096维大于题数本身不证明样本不足。
4. **贡献以受控实证为主。** 固定预算对照、明确回答策略、审计标签和泛化边界可以据实强调；logistic本身不是新架构。完整decision pretraining路线尚未测试，不能说它无用。
5. **长期应用范围尚未覆盖。** 目前一个固定8B solver、非thinking、短任务；checkpoint变化及agentic环境状态未解决。它们是范围差距，无需为了midterm直接扩大模型或做大型agent inspection。

## 五维自审

| 维度 | 状态 | 本次处理 / 剩余工作 |
|---|---|---|
| Contribution | Pass with bounded claims | 写为受控实证贡献；未声称新架构或已解决agentic evaluation。 |
| Writing clarity | Revised | 明确动机、聚合、成本摊销与796/2,396/新500题含义。 |
| Experimental strength | Supported, with remaining confound | 保留数据对照；明确MLP和最强logistic的层不同。 |
| Evaluation completeness | Needs targeted work | 原final AIME偏差已确认；当前受控dev的随机预测错误分析仍应加强，现有新数据审计主要关注grader。 |
| Method soundness | Bounded | 固定solver/策略、按题划分；已用于诊断的测试集不再算新的盲测。 |

没有新训练或GPU任务。原扩量仍暂停。
