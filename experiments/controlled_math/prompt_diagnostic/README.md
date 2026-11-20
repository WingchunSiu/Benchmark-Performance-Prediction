# Prompt style 与题目内容的配对诊断

2026-11-01。检查原 final head、原 layer-24 head 和收缩 LDA 的迁移误差。

固定 96 道题：现有测试中的 24 道自由回答数学题、24 道 ARC 科学题，以及 MMLU 官方 validation split 的 24 道数学题和 24 道科学题。MMLU 两类采用相同选择题模板。这里的 MMLU validation 是题源的 split 名称，本项目仅将其用于诊断，不用于训练或选参数。

同一题仅切换指令前句（Solve/Answer）；选择题另比较 A–D 字母编号与 1–4 数字编号，选项内容和顺序不变，明确要求对应的最终字母／数字。每种条件都重新采四个 solver 结果，避免假设任务难度不变。共 264 个题目／模板组合、1,056 次作答。

这既能检查相同题目的格式敏感性，也能检查相同 MMLU 格式下数学／科学是否仍有误差差异。先保存冻结 head 的预测，再生成并评分新的作答。不会用这批结果重选 head。

```sh
python3 -m unittest discover -s experiments/controlled_math/prompt_diagnostic -p 'test_*.py' -v
modal run experiments/controlled_math/prompt_diagnostic/remote.py --stage prepare
modal run --detach experiments/controlled_math/prompt_diagnostic/remote.py --stage pipeline
python3 experiments/controlled_math/prompt_diagnostic/build_report.py
```

GPU 阶段排在当前扩量收集结束后，避免超过项目的两张 GPU 并发上限。`pipeline` 内部依次执行特征、冻结预测、生成、评分及汇总，不训练 head。
