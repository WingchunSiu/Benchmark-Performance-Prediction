# 固定 solver 的成功概率近似：数学目标与扩大训练

2026-10-22，America/Los_Angeles。新实验目录独立于上一轮 pilot。

## 一个优化对象

固定原始 Qwen3-8B solver、prompt、采样参数和 16K 输出预算。令其随机回答通过参考检查器的结果为 Y∈{0,1}，目标为 pπ(x)=E[Y|x]。预测器只读取题目，不生成解题 token。

主要优化与选 checkpoint 的量统一为等题目权重的 Bernoulli NLL：

L(φ)=E_x E_Y[-Y log pφ(x) -(1-Y)log(1-pφ(x))].

对每道题，条件期望损失恰好等于 H(Bern(pπ)) + KL(Bern(pπ)||Bern(pφ))。因此人口目标的最优预测就是 pπ；无需把有限次通过率当成精确真值。Brier、AUROC、概率分组实际通过率、accuracy 作为解释与诊断指标，不再用它们分别挑选不同模型。

## 为什么优先增加题目数

若 logit 为 z，单次标签的梯度为 σ(z)-Y，其条件期望为 pφ(x)-pπ(x)。每道新题一次结果已经能提供无偏的损失梯度。

对一个固定预测器，每题 K 次、共 N 道独立题，平均损失估计的方差为

Var_x(E[ℓ|x])/N + E_x Var(ℓ|x)/(NK).

固定总回答预算 B=NK，变为 K·Var_x(E[ℓ|x])/B + E_x Var(ℓ|x)/B。重复采同一题不会减少第一项；更多独立题能改善输入覆盖。这是固定预测器的估计方差结论，用作训练数据分配的起点，不是非凸训练最优性的定理。

因此新训练题每题一条结果；验证/测试每题两条，保留重复采样的诊断能力。旧题已有两条结果直接复用。训练时每题先平均标签 q=S/K，再等题目权重 BCE，避免旧题因为多采一次被加倍加权。

## 从可解释的优化起点进入非凸训练

1. 使用 Qwen3 最终 RMSNorm 后、最后 prompt token 的完整 4096 维状态。只在训练题上拟合 StandardScaler，不做 PCA。
2. 在固定状态上求 L2 正则化 logistic 的凸优化解；唯一小范围选择是一个一维正则化路径，按 validation NLL 选择。
3. 用其权重初始化相同的 scalar head。LoRA 的 A 随机、B 为零，初始 ΔW=BA=0，预测与冻结模型逐点相同。
4. 更新 q/v attention 的 rank16 LoRA 与相同的预测头，仍优化同一个 outcome NLL。原始解题 solver 完全不更新。
5. 第零步也作为可选 checkpoint；随后每 32 次优化步用相同 validation NLL 选最佳 checkpoint。只训练两轮，固定学习率与 warmup，不铺开架构/多任务超参数矩阵。

L2 正则化凸头的驻点满足 mean[(p-Y)h]+λw=0，bias 满足 mean[p-Y]=0；这些条件不要求 mean[(p-Y)∂h/∂φ]=0。因此线性头已收敛后，表示的梯度仍可能提供改善方向。LoRA 从零函数更新起步，随后由 adapter 和头共同继续训练。L2 提供稳定起点；LoRA 阶段使用固定配置的 AdamW weight decay，所有 checkpoint 始终按同一个 validation NLL 选择。A、B 不能同时置零，否则双线性参数化会令初始梯度也为零。

不做 PCA 的理由是保留可供监督选择的方向；保留维度可能增加有限样本方差，由 L2 控制。PCA 选择的是输入方差大的方向，目标相关信息不一定在这些方向。这里使用完整状态作为明确起点，不宣称它对所有样本规模都优于压缩。

## 为什么本轮直接使用 outcomes

上一轮任意 post-answer teacher 的软标签 T，纯蒸馏的人口目标会变成 E[T|x]，相对真实目标的偏差是 E[T-Y|x]。整体校准或更好的 post-answer 分数不自动消除这个条件偏差。本轮先扩大真实 outcome 监督并训练表示，不加入额外 teacher loss 或蒸馏系数。

## 规模与严格的预测顺序

| Split | Questions | Samples per question |
|---|---:|---:|
| train | 4096 | 新题1，复用旧题2 |
| validation | 512 | 2 |
| test | 1024 | 2 |

复用旧 train256、validation64，旧 test128 全部排除。共 5,632 道题、7,424 条结果，其中新增 6,784 条。自然来源比例，先随机抽题再生成结果，不根据成功率平衡或筛掉题目。独立来源是 MMLU-Pro 的公开 test pool；这是新的 forecasting 数据集，不是官方 benchmark score。

顺序：准备数据 → 生成 train/validation → 训练冻结 anchor → LoRA → 锁定模型 → **先保存所有新 test 的预测** → 再生成 test 回答 → 评分与比较。目标严格定义为参考检查器在固定预算下的接受概率；已知 benchmark 选项歧义不通过预测误差来事后删题。

## 存储与运行

- 基础权重仅复用 Modal volume `cs467-self-success-cache` 的 `/cache/hf`。
- 所有新数据、特征、训练 adapter、optimizer/RNG、checkpoint、报告位于 volume `cs467-scaled-value-20261022`。
- 云端根目录：`/runs/cs467-scaled-value-qwen3-20261022-v1`。
- 本地只保存代码、protocol、约 1 MB 的旧题种子清单以及小型 metadata/指标。没有下载基础权重或新 checkpoint 的代码路径。
- 生成最多并行两张 H100；训练使用一张 H100。每个回答 chunk 单独持久化；训练每次验证保存 latest/best 与 optimizer/RNG，支持恢复。
- 按 pilot 测得吞吐，按最初两批实测吞吐，新增回答预计约 9–10 H100 小时，另加训练与启动开销；两张卡并行缩短历时。记录的新增生成工作设 12 H100 小时上限，单 chunk 30 分钟超时；这些不是精确账单上限。

## 官方实现依据

- [PEFT LoRA 初始化与 adapter](https://huggingface.co/docs/peft/package_reference/lora)
- [Modal detached batch execution](https://modal.com/docs/guide/batch-processing)
- [Modal volume commits/reloads](https://modal.com/docs/guide/volumes)

数学推导与本实验选择为本轮设计判断，未声明算法新颖性。
