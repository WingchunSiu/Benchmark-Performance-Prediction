# Predicting Benchmark Scores Before Generation

A full benchmark run generates and grades an answer for every task. We estimate a fixed language model's score before it generates any answers. Our predictors learn from earlier pass/fail outcomes and read the model's prompt representations. We average their per-task pass probabilities to estimate the score.

The [CSCI 467 final report](final_report/main.pdf) compares pass-rate baselines, logistic regression, an MLP, and a mixture of experts on 1,955 held-out questions from MMLU-Pro, GPQA, CRUXEval-output, and MBPP+. All predictions target Qwen3-1.7B.

We ran the experiments on Modal. To rerun them, [set up your own Modal account and volumes](final_report/README.md#rerun-the-evaluation-and-analysis) with the archived inputs.

- [Rebuild the tables, figures, and PDF](final_report/README.md#rebuild-the-report) locally from the saved aggregate results.
- [Find the benchmark releases and pinned protocols](final_report/README.md#data-and-protocol).
- [Read the nine-case error analysis](experiments/task_information/benchmark_specific/score_confirmation/joint_training/ERROR_REVIEW.md).

This branch holds the class report and its reproduction files. Research development continues on [main](https://github.com/WingchunSiu/Benchmark-Performance-Prediction/tree/main).
