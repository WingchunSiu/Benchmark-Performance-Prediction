# How many training labels? Quantitative audit

The current 600-label study is a small-data frozen-feature study. It is reasonable to test more labels. Parameter count alone does not set a sufficient training size. We calculated local regularized capacity from the actual saved heads before selecting the larger experiment.

## Actual model sizes and capacity

| Solver | Readout | Labels | Nominal parameters | Local effective df | Labels / local df | Failures | Train NLL | Dev NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| qwen17 | pooled | 600 | 2049 | 100.21 | 5.99 | 338 | 0.4977 | 0.6235 |
| qwen17 | expert_chemistry | 200 | 2049 | 37.16 | 5.38 | 115 | 0.4991 | 0.6489 |
| qwen17 | expert_engineering | 200 | 2049 | 36.26 | 5.52 | 129 | 0.5014 | 0.6028 |
| qwen17 | expert_math | 200 | 2049 | 39.71 | 5.04 | 94 | 0.4403 | 0.5996 |
| qwen8 | pooled | 600 | 4097 | 36.58 | 16.40 | 218 | 0.5298 | 0.6313 |
| qwen8 | expert_chemistry | 200 | 4097 | 14.49 | 13.81 | 72 | 0.5582 | 0.6289 |
| qwen8 | expert_engineering | 200 | 4097 | 13.94 | 14.35 | 102 | 0.6242 | 0.6759 |
| qwen8 | expert_math | 200 | 4097 | 11.41 | 17.53 | 44 | 0.4449 | 0.6108 |

The backbone is frozen. Each expert is a binary affine success readout. The domain gate uses domain identities as supervision; the following capacity diagnostic concerns the correctness-label readouts, not the gate or backbone. The larger learning curve keeps that gate fixed.

## Calculation

The installed sklearn 1.6 L2-logistic objective is mean BCE + ||w||²/(2*n*C); the intercept is unpenalized. See the [official objective](https://scikit-learn.org/1.6/modules/linear_model.html#logistic-regression).

At the fitted model, set W_i=p_i(1-p_i) and linearize the logistic fit as one weighted ridge/IRLS problem. For the augmented design Z=[1,X] and penalty P=diag(0,1/C,...,1/C), its local influence trace is

`df_local = trace((Z.T W Z + P)^(-1) Z.T W Z)`.

After centering X by its W-weighted mean, let mu_j be eigenvalues of X_center.T W X_center. Then

`df_local = 1 + sum_j mu_j/(mu_j + 1/C)`.

The first term is the unpenalized intercept. Small eigen-directions are shrunk. This is a local diagnostic conditional on fitted probabilities and the selected C, not an exact sufficient-sample theorem. The dual-Gram computation matches an independent direct augmented-Hessian calculation in a synthetic check.

The 1.7B pooled model has about 100 effective directions for 600 labels; its experts have roughly 36–40 for 200 labels each. The 8B heads select stronger regularization and have lower local df despite larger raw vectors. Both families have lower train NLL than dev NLL. These observations motivate a data-size comparison under a fixed method.

## A simple statistical scale reference

For an iid Bernoulli sample mean, SE = sqrt(p*(1-p)/n). At p=0.5, the approximate normal 95% margin is 1.96*0.5/sqrt(n). It is ±6.93 pp at 200 labels, ±4.90 pp at 400 and ±3.70 pp at 700. An approximate ±3 pp margin needs about 1,068 independent labels for that simple rate estimator. These numbers illustrate sampling noise under stated assumptions. A feature estimator has a different bias/variance profile; this finite benchmark also differs from an infinite iid population.

## Fixed larger experiment

Use nested 600/1200/2100 training labels, or 200/400/700 per domain. The methods, feature transforms, gate, development identities and test identities remain fixed. Update every success head and all simple controls with its matched label budget. The largest size is a feasible 3.5-fold increase while preserving the existing dev/test roles in the three-domain benchmark.

Reuse the original 1,000 official training outcomes per solver, including 400 mathematics labels outside the original mixed recipe. Add 100 math, 500 chemistry and 500 engineering identities: 1,100 new training questions and 2,200 outcomes across both solvers.

The actual C at each size is C_reference*n_reference/n. This preserves the mean-loss penalty strength for each grid entry as labels grow. Select reference C only with the existing development rule. Report all sizes, not the best test point. The test labels were already studied, so this is a regression learning curve.

Under a variance-only 1/sqrt(n) approximation, 700 versus 200 labels has SE ratio 0.535; the observed NLL and score-error curves will determine the actual gain.

See [fixed design](DESIGN.md), [audit aggregates](sizing.json) and [capacity plot](figures/capacity_audit.png).
