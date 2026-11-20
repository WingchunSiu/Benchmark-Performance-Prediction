# 扩大固定 8B predictor 的训练数据

2026-11-01。检验增加独立题目能否改善当前线性 predictor，不更换 solver。

计划从 2,396 道训练题扩至 **8,000 道**：保留旧题，增加 5,604 道 GSM8K/MATH 官方训练题。仍排除 geometry 和 counting/probability 训练题；用相同 8B、提示词和采样设置生成标签。

为优先扩大题目覆盖，学习曲线每题只用一个成败标签；旧题使用已审计的第一次作答。旧的“2,396 题、每题两次”模型另列为固定 baseline。新增题每题先生成一次，不混用其他 solver 的标签。

现有题源无法将三类各扩至同样数量：排除历史开发／测试／pilot 后，初步有 7,395 道 GSM8K、1,542 道简单 MATH、4,061 道较难 MATH。因此固定 8,000 题组成为 3,250／1,500／3,250；学习曲线的 1,000／2,396／4,000／8,000 题子集保持近似相同组成，区分扩量与改变组成的影响。

另保留 500 道新测试题，五组各 100 道、每题四次作答。旧开发集继续只用于选参数。所有新测试预测保存后才评分；旧测试作为回归检查。GPU 并发上限为二，原始数据、向量和权重保存在 Modal。

固定方案见 `protocol.json`，题源容量检查见 `inventory.json`。运行结果尚未产生时不声称扩量有效。

## 运行

```sh
python3 -m unittest discover -s experiments/controlled_math/paused_expansion -p 'test_*.py' -v
modal run experiments/controlled_math/paused_expansion/remote.py --stage prepare
modal run --detach experiments/controlled_math/paused_expansion/remote.py --stage collect
modal run experiments/controlled_math/paused_expansion/remote.py --stage audit_train
modal run experiments/controlled_math/paused_expansion/remote.py --stage fit
modal run experiments/controlled_math/paused_expansion/remote.py --stage grade_test
modal run experiments/controlled_math/paused_expansion/remote.py --stage evaluate
python3 experiments/controlled_math/paused_expansion/build_report.py
```

`collect` 只生成答案、提取特征并评分训练记录；新测试标签留到预测锁定后才计算。`audit_train` 只在终端返回有界样本，不把原题／作答保存到本地。进度可用 `--stage status` 查询。原 8B baseline 的重放检查在拟合阶段执行。
