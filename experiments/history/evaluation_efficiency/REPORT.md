# Pivot assessment: cheaper evaluation with a fixed success predictor

Date: 2026-10-25. This is a small retrospective sampling study. It generated no new answers and used Modal CPUs only.

## The useful objective

Estimate the average success rate of a fixed answering model on a new question set with fewer real answers, while reporting the remaining uncertainty. This changes the primary goal from minimizing individual-question probability loss to minimizing evaluation error at a fixed total compute budget.
The current predictor is a useful candidate input to this system, but it is not itself a validated replacement for running the benchmark. The best initial setting is repeated evaluation of the same frozen model, with historical answer records already available. A first evaluation of a completely new model is a weaker fit because collecting thousands of training outcomes may cost more than a simple evaluation sample. Reusing a predictor after the answering checkpoint changes is a separate unverified capability.

## A design that can tolerate biased predictions

Keep the predictor fixed. Predict every question in the new set. Run the answering model on a uniform random sample. Estimate the full-set score as:

    average prediction over all questions + average(actual outcome − prediction) on the sampled questions

For a uniform sample, the correction has the right expectation even if the predictor is systematically too optimistic or pessimistic. The pilot answers are part of the evaluation budget. They are not an unreported extra training set. This estimator does not require retraining the prediction head.
The variance of the remaining error determines whether the predictor saves samples. A poor predictor can make this estimator worse than ordinary sampling. Independently estimated shrinkage of the correction and other methods can help, but were not tuned in this pilot.
An alternative is to sort questions into five groups using their predicted success, sample from each group, and combine their observed success rates with the correct group-size weights. The scores determine sampling groups; their exact probability values need not be accurate. We also tested grouping by known subject names, which needs no model predictor.

## Retrospective test

We reused the frozen `broad_all` predictor from the subject-holdout study. The target here is the question-weighted mean of the historical correct/incorrect outcomes. This differs from the earlier equal-subject training comparison. Each method uses the same count of sampled real outcomes. We repeated each sampling experiment 5,000 times at budgets of 50, 100, and 200 questions.
No evaluation labels select the prediction groups or train the predictor. Full historical outcomes are used only to score the estimation procedures after sampling. These simulations estimate sampling error on this fixed dataset. They do not measure new stochastic rollouts, full system latency, or pass@K.

At 100 sampled answers:

| Question set | Uniform random sample | Prediction + error correction | Groups from predictions | Groups from known subjects |
|---|---:|---:|---:|---:|
| Unseen subjects (3,090 questions) | 4.89 pp | 4.55 pp | 4.41 pp | 4.62 pp |
| Familiar subjects (2,439 questions) | 4.10 pp | 3.73 pp | 3.75 pp | 4.49 pp |
| Unseen math subjects (411 questions) | 3.10 pp | 3.02 pp | 3.12 pp | 3.14 pp |

The table gives root mean squared estimation error: a measure of score error across repeated samples, in percentage points. Smaller is better. Errors of four to five percentage points are still substantial; this is an early screen, not a precise final benchmark estimate.
For the fixed prediction-plus-correction estimator, the exact residual-to-outcome variance ratio is about 0.884 on unseen subjects, 0.848 on familiar subjects, and 0.951 on unseen math. For small sampling fractions these correspond to roughly 12%, 15%, and 5% fewer labels for the same variance, before computation costs. The finite-population correction slightly reduces these savings at larger sampling fractions. The benefit is modest, especially for math.
Prediction-based groups beat the tested subject-only sampling rule on the unseen-subject aggregate in this replay, but this is not a claim against every topic-based or adaptive sampler. Minimum-two-per-subject allocation is used to estimate within-subject variance; at small budgets, this can be inefficient when there are many subjects.
Normal confidence intervals were also checked. Their empirical coverage is not exactly 95%, and some small-budget conditions under-cover. The implementation does not claim finite-sample coverage guarantees. See `results.json` for coverage, widths, all sample budgets, and Monte Carlo estimates.

## Cost accounting that the next experiment needs

Compare at least:

1. Run every benchmark question.
2. Run a random subset and estimate the mean.
3. Use existing subject categories to choose a representative sample.
4. Use the predictor plus a sampled correction or prediction-based groups.

Charge method 4 for all question-vector computations, predictor training, and sampled full answers. If historical labels already exist for another purpose, report that marginal-cost setting explicitly; also report the cost of collecting them from scratch. A saved cache from these experiments does not make vector extraction free in deployment.
Using the solver as the vector extractor still requires processing every question. It can avoid long answer generation for most questions. On the sampled questions, a deliberately integrated implementation can reuse that processing to continue generation. Saving repeated long answers is more promising than saving a short multiple-choice response, but this needs a measured cost comparison.
The current replay therefore establishes a small statistical benefit, not a net GPU-cost saving.

## Why pass@K needs another experiment

Pass@K is the probability of at least one correct answer in K attempts. For a fixed question with independent attempts, each with success probability p, this is 1 − (1 − p)^K. For a benchmark, average this quantity over questions. Do not apply that formula to the benchmark-wide average p.
Two models can both have 50% pass@1 but very different pass@K: one succeeds independently with probability 0.5 on every question; another always succeeds on half the questions and always fails on the rest. Their pass@10 values are about 99.9% and 50%.
Our current single-outcome-per-question dataset cannot distinguish such per-question sampling behavior without additional modeling assumptions. To evaluate pass@K savings, collect repeated outcomes on a reserved set. One valid design is to use the predictor as a proxy, run K attempts on a random subset, and correct against the observed any-success outcome. The proxy may help efficiency but cannot substitute for validation of repeated-sampling behavior.
Choosing training data is another distinct endpoint. Identifying questions the current model fails does not prove that training on them produces the largest improvement. Establish cheaper evaluation first, then separately test training-data selection.

## Related primary sources

- [Prediction-Powered Inference](https://arxiv.org/abs/2301.09633): combines predictions with real observations to make statistical estimates and uncertainty intervals. Our simple fixed-predictor error correction is a standard model-assisted estimation idea, not a new invention.
- [Stratified Prediction-Powered Inference](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c9fcd02e6445c7dfbad6986abee53d0d-Abstract.html): studies more efficient evaluation by combining prediction-based information, sampling groups, and real labels. Its language-model examples concern hybrid evaluation; their savings should not automatically be interpreted as savings in solver generation.
- [Reliable and Efficient Amortized Model-based Evaluation](https://proceedings.mlr.press/v267/truong25c.html): learns difficulty from question content and uses it for efficient model measurement and adaptive testing. This directly establishes prior work on the use case, though it differs from our solver-specific internal-vector predictor.
- [Efficient Prediction of Pass@k Scaling](https://arxiv.org/abs/2510.05197): proposes a statistical model of repeated-attempt outcomes and allocates more sampling to hard problems. This is directly relevant to the pass@K extension; its claims are not independent validation of our predictor.

## Files

- `remote_pilot.py`: CPU replay implementation.
- `results.json`: latest replay, including the subject-only baseline.
- `results_v1.json`: initial replay before adding that baseline.
- Modal `/runs/cs467-evaluation-efficiency-20261025-v2`: code, protocol, and results. Raw outcomes remain in the original Modal run.
