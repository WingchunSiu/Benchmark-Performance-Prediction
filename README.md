# Predicting Benchmark Scores from Prefill States

A full benchmark evaluation runs inference on every task and grades each response. We estimate the score from prefill, the phase of inference that processes the prompt. A predictor trained on earlier pass/fail outcomes uses the model's prefill hidden state to estimate each task's probability of success before response decoding. We average those probabilities to estimate the benchmark score.

The [CSCI 467 final report](final_report/main.pdf) compares pass-rate baselines, logistic regression, an MLP, and a mixture of experts on 1,955 held-out questions from MMLU-Pro, GPQA, CRUXEval-output, and MBPP+. All predictions target Qwen3-1.7B.

We ran the experiments on Modal. The reproduction guide covers [Modal setup](final_report/README.md#rerun-the-evaluation-and-analysis) and [adapting the jobs to another GPU cluster](final_report/README.md#run-on-another-gpu-cluster).

- [Rebuild the tables, figures, and PDF](final_report/README.md#rebuild-the-report) locally from the saved aggregate results.
- [Download the exact public benchmark releases](final_report/README.md#data-and-protocol) and find the pinned evaluator protocols.
- [Read the nine-case error analysis](experiments/task_information/benchmark_specific/score_confirmation/joint_training/ERROR_REVIEW.md).

This branch holds the class report and its reproduction files. Research development continues on [main](https://github.com/WingchunSiu/Benchmark-Performance-Prediction/tree/main).
