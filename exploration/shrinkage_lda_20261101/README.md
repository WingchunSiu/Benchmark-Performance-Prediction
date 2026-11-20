# 带协方差收缩的 LDA：小规模预测器实验

2026-11-01。已完成：LDA 未改善概率预测，保留原 logistic baseline。结果见 [RESULTS.md](RESULTS.md)。

假设：成功／失败标签较少时，假设两类 hidden state 近似服从共享协方差的高斯分布，是否比直接拟合 logistic 权重更稳定？

线索来自苏剑林的[《概率视角下的线性模型：逻辑回归有解析解吗？》](https://kexue.fm/archives/8578)。应用到 solver 成功概率是本项目的实验假设，原文没有验证这一点。

保留 Qwen3-8B、2,396 道训练题、每题两次作答、4,096 维最终层特征。训练集拟合 StandardScaler；按每题成功比例估计两类均值、自然类别先验和共享类内协方差。使用 `(1-alpha) * covariance + alpha * mean_variance * I`，只在原数学开发集选择 alpha。没有类别平衡、概率校准或新标签。

主要比较：当前最佳 logistic head（C=0.001）与开发集选出的 LDA。查看 NLL、Brier、各组平均预测与实际成功率。已研究过的测试集只作探索性回归比较。特征、标签、模型和逐题预测留在 Modal，本地只保存代码及汇总。CPU 运行，不生成答案。

运行（项目根目录）：

```sh
python3 -m unittest discover -s exploration/shrinkage_lda_20261101 -p 'test_*.py' -v
modal run exploration/shrinkage_lda_20261101/remote.py --stage all
modal run exploration/shrinkage_lda_20261101/diagnose.py
```

`fit` 阶段先保存开发集选择、模型及测试预测的校验值；`evaluate` 阶段才使用测试标签评分。`diagnose.py` 只作训练后诊断，并将 AUROC 改用未截断的 logit 计算，避免评分概率截断带来的额外并列；NLL、Brier、参数选择和逐题预测均不变。首次汇总保存在 `comparison_initial.json`，最终汇总为 `comparison.json`，诊断为 `diagnostics.json`。

其他线索暂记：R-Drop 可用于小 MLP 的一致性正则；分类 loss 的改进必须单独验证概率质量。旧实验已用过 PCA 白化，不将其当作新方法。
