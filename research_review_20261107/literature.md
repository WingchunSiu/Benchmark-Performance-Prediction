# 文献记录

整理日期：2026-11-19。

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

### Contextual Multidimensional Item Response Theory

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
- 论文结果：Delphi ladder 上，只使用至多 \(10^{20}\) FLOPs 的模型，预测 \(10^{23}\) FLOPs 模型的 GSM8K 准确率为 25.9%，误差在 3 个百分点内；普通 scaling law 在相同小模型上低估 13 点。论文汇总的 GSM8K、AIME、HLE 选定预测任务中，中位误差由 21 点降至 4.3 点；19 个主要面板中，平均 hinted forecast 有 17 个优于基线。
- 报告边界：预测对象是同一家族更大模型的 benchmark 平均分，不是固定模型的逐题成功概率。五个家族中只有 Delphi 是同一数据配方下完整的预训练 scaling ladder；简单联合函数不能完美描述所有家族和提示方式，logit mixing 还要求教师及 tokenizer 兼容。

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

- 来源：Shi et al.，2026，[arXiv:2609.02783](https://arxiv.org/abs/2609.02783)。
- 方法：根据不断累积的 action／observation prefix，以行为统计、TF-IDF 文本和代码修改特征训练 LightGBM，预测最终成功／失败。
- 论文结果：SWE-bench Verified、TerminalBench、Toolathlon 上采用 leave-one-agent-out。推荐工作点减少约 13%–26% steps；提前提交预测的精度约为 89%–97%，单个 agent 的 resolve-rate 平均偏差约为 1–2 个百分点。
- 报告边界：测试的是新 agent，而不是新任务；训练可包含其他 agent 在相同任务上的轨迹。89%–97% 是达到阈值并提前停止的选择性子集精度，不是全轨迹 AUROC。部分 SWE 特征使用 gold patch；unseen scaffold 时预测明显变弱。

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
