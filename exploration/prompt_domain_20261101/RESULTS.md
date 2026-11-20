# 泛化误差：提示格式与题目内容的配对诊断

2026-11-01。冻结所有 predictor，不使用本批标签训练或选模型。

96 道基础题：自由回答数学、ARC 科学、MMLU 数学、MMLU 科学各 24 道。MMLU 数学和科学使用同一选择题模板；题目取官方 validation split，本项目只作诊断评估。

每题的 original 条件和变体都重新生成四次作答，同一基础题共用采样种子。wording 只交换首句 Solve/Answer，保留题干、选项、答案要求。numbered 将选择题 A–D 改为 1–4 并明确请求选项编号，选项内容与顺序不变；这是输入／输出格式的联合变动。真实成功率对每个条件重新测量。

## 预测与实测成功率

| 题目组 | 条件 | 实测 | 原 final | 原 layer24 | LDA | 校准 LDA |
|---|---|---:|---:|---:|---:|---:|
| arc_science | original | 99.0% | 91.0% | 5.8% | 7.5% | 25.0% |
| arc_science | wording | 99.0% | 92.7% | 9.9% | 18.8% | 47.2% |
| arc_science | numbered | 99.0% | 93.9% | 17.5% | 20.2% | 49.2% |
| math_free_response | original | 87.5% | 84.7% | 82.2% | 74.4% | 85.4% |
| math_free_response | wording | 85.4% | 85.8% | 76.8% | 67.6% | 81.6% |
| mmlu_math | original | 91.7% | 89.6% | 38.9% | 50.0% | 79.2% |
| mmlu_math | wording | 96.9% | 89.1% | 59.1% | 54.9% | 81.0% |
| mmlu_math | numbered | 97.9% | 89.6% | 50.5% | 70.5% | 85.1% |
| mmlu_science | original | 72.9% | 89.8% | 8.6% | 25.3% | 56.5% |
| mmlu_science | wording | 85.4% | 89.9% | 22.6% | 43.2% | 72.0% |
| mmlu_science | numbered | 76.0% | 91.8% | 24.3% | 51.0% | 74.0% |

## 同一道题的变化

下面均为变体减 original。看预测变化是否跟随实际成功率变化，不能只把预测不变当作好结果。误差变化 = 预测变化 − 实测变化。区间按基础题配对 bootstrap，只有 24 题／组，适合定位较大的效应。

| 题目组 | Head | 变体 | 预测变化 | 实测变化 | 误差变化 95% 区间 |
|---|---|---|---:|---:|---|
| arc_science | 原 final head | numbered | +2.9 pp | +0.0 pp | [+2.3, +3.6] pp |
| arc_science | 原 final head | wording | +1.8 pp | +0.0 pp | [-1.2, +4.7] pp |
| arc_science | 原 layer24 head | numbered | +11.7 pp | +0.0 pp | [+8.3, +15.2] pp |
| arc_science | 原 layer24 head | wording | +4.1 pp | +0.0 pp | [+0.3, +8.3] pp |
| arc_science | 开发集校准后的 LDA | numbered | +24.2 pp | +0.0 pp | [+17.8, +30.7] pp |
| arc_science | 开发集校准后的 LDA | wording | +22.2 pp | +0.0 pp | [+15.3, +29.0] pp |
| math_free_response | 原 final head | wording | +1.2 pp | -2.1 pp | [-1.9, +9.3] pp |
| math_free_response | 原 layer24 head | wording | -5.3 pp | -2.1 pp | [-8.5, +2.8] pp |
| math_free_response | 开发集校准后的 LDA | wording | -3.9 pp | -2.1 pp | [-6.6, +3.5] pp |
| mmlu_math | 原 final head | numbered | -0.1 pp | +6.2 pp | [-14.3, +0.5] pp |
| mmlu_math | 原 final head | wording | -0.5 pp | +5.2 pp | [-11.3, -1.2] pp |
| mmlu_math | 原 layer24 head | numbered | +11.6 pp | +6.2 pp | [-3.8, +14.2] pp |
| mmlu_math | 原 layer24 head | wording | +20.3 pp | +5.2 pp | [+6.9, +23.9] pp |
| mmlu_math | 开发集校准后的 LDA | numbered | +5.9 pp | +6.2 pp | [-7.9, +6.8] pp |
| mmlu_math | 开发集校准后的 LDA | wording | +1.9 pp | +5.2 pp | [-8.8, +1.1] pp |
| mmlu_science | 原 final head | numbered | +2.0 pp | +3.1 pp | [-11.6, +10.2] pp |
| mmlu_science | 原 final head | wording | +0.1 pp | +12.5 pp | [-22.1, -3.7] pp |
| mmlu_science | 原 layer24 head | numbered | +15.7 pp | +3.1 pp | [+0.2, +25.3] pp |
| mmlu_science | 原 layer24 head | wording | +14.1 pp | +12.5 pp | [-9.7, +11.8] pp |
| mmlu_science | 开发集校准后的 LDA | numbered | +17.4 pp | +3.1 pp | [+1.1, +28.3] pp |
| mmlu_science | 开发集校准后的 LDA | wording | +15.4 pp | +12.5 pp | [-8.8, +15.3] pp |

## 同格式下的 MMLU 题目对照

| Head | 条件 | 数学平均预测误差 | 科学平均预测误差 |
|---|---|---:|---:|
| 原 final head | original | -2.0 pp | +16.9 pp |
| 原 final head | wording | -7.8 pp | +4.5 pp |
| 原 final head | numbered | -8.3 pp | +15.8 pp |
| 原 layer24 head | original | -52.8 pp | -64.4 pp |
| 原 layer24 head | wording | -37.7 pp | -62.8 pp |
| 原 layer24 head | numbered | -47.4 pp | -51.7 pp |
| LDA | original | -41.7 pp | -47.6 pp |
| LDA | wording | -42.0 pp | -42.2 pp |
| LDA | numbered | -27.4 pp | -25.0 pp |
| 开发集校准后的 LDA | original | -12.5 pp | -16.4 pp |
| 开发集校准后的 LDA | wording | -15.8 pp | -13.4 pp |
| 开发集校准后的 LDA | numbered | -12.8 pp | -2.1 pp |

两组 MMLU 采用相同来源和格式，但题目不同；不能把这当成随机分配领域的因果实验。格式对照也只覆盖这里的措辞和编号，未穷尽所有 prompt style。原始概率用于预测变化；NLL/Brier 按原协议将概率截断到 [0.005,0.995]，完整 loss 见 evaluate.json。

所有原题、生成作答、特征及逐题预测留在 Modal `/runs/cs467-prompt-domain-20261101-v1`。模型和预测的校验值在生成及评分前保存。
