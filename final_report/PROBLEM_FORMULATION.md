# Mathematical formulation and status of the research

Prepared November 8, 2026, America/Los_Angeles. This note organizes the existing
statistical foundation and records which analyses have actually been done. It
does not introduce a new model, experiment, or theoretical contribution.

**Core problem and motivation, clarified November 24:** Choosing a model,
comparing checkpoints, and selecting training tasks all require knowing what a
model can currently do. Obtaining that knowledge by generating and grading a
complete answer to every evaluation question incurs a repeated inference cost.
We ask whether inexpensive information available before answering can estimate
which new questions a particular model will find difficult and how it will
perform across a question set. Under fixed answering conditions, we measure
model-relative difficulty through success probability. Evaluate the approach
by both prediction reliability and the target-model inference needed to obtain
those predictions. Knowing what a model can do also supports model selection,
training-data selection, training-gain forecasting, and routing. These downstream
uses motivate the research alongside evaluation itself. See the canonical
[problem and motivation](../RESEARCH_NOTES.md#核心问题与动机最高优先级).

We study inexpensive capability evaluation as one concrete approach within the
broader effort to understand and predict model performance from cheaper signals.
The study examines what pre-generation information reveals about an existing
checkpoint, how reliably it transfers to new questions, and the inference cost
of obtaining that knowledge. The checkpoint may be a base or post-trained model.
These capability estimates can inform downstream training-gain forecasts; the
current empirical focus is evaluation.

Benchmark evaluation is itself a direct application. Actual task outcomes let
us assess question-level forecasts, while estimating benchmark performance with
less target-model inference tests their practical use. The same evaluation
setting therefore measures both predictor quality and its usefulness for model
assessment. Training and evaluation outcomes remain separated according to the
registered protocol, and prediction quality and cost are measured separately.

The primary scope is mathematics, knowledge, and reasoning questions whose task
conditions are fully specified before answering. In long-horizon interactive
tasks, later observations, tool feedback, and decisions also affect success;
these are unavailable to a predictor that sees only the initial prompt and its
prefill representation. We therefore do not make those tasks a primary
application claim. This scope follows the information available at prediction
time, rather than answer length alone: a self-contained mathematics question
may require a long solution. Whether pre-generation features capture useful
information about that solution's success remains an empirical question.
Long-horizon interactive prediction has not been evaluated in this project.

Historical scores and outcomes are optional evidence sources, not prerequisites
in the problem definition. Whether to use outcomes through training, explicit
memory, or another method is an experimental choice. The prefill-vector readout
below describes the implemented baseline.

## 1. Target and available information

Let pi specify a fixed answering model, official prompt, decoding procedure,
output limit, and verifier. For question x, let Y_pi(x) be the binary official
outcome. Define

\[
p_\pi(x)=\mathbb E[Y_\pi(x)\mid x,\pi].
\]

For a benchmark B with fixed weights a_i>=0 and sum_i a_i=1, distinguish its
realized official score and expected policy score:

\[
S_B=\sum_i a_iY_i,\qquad \mu_{B,\pi}=\sum_i a_i p_\pi(x_i).
\]

Uniform weights give the ordinary benchmark mean. The same definitions apply
within each predeclared subject group. Expected and realized scores coincide
under fully deterministic answering and grading. Any official extraction
fallback randomness remains part of the recorded outcome protocol.

In the implemented baseline, the method observes the prompt and a frozen prefill vector
h_pi(x), before answer generation. It produces q_theta(h) in [0,1], then

\[
\widehat S_B=\sum_i a_i q_\theta(h_\pi(x_i)).
\]

The predictor estimates a function across questions. A binary training outcome
is an observation for learning that function; repeated answers are not required
to turn each training question into a measured true probability.

The prediction target is the question-level, model-specific success probability.
Estimating performance on a new question set with less target-model inference is
the primary evaluation use case. Question-level prediction quality and aggregate
score accuracy are measured separately. One mathematical statement over
estimators A with a specified information budget is

\[
\min_{\mathcal A}\;\mathbb E[(\widehat S_{\mathcal A}-S_B)^2]
\quad\text{subject to}\quad
\mathbb E[\operatorname{Cost}(\mathcal A)]\le C_0.
\]

In the implemented inference regime, A can use historical training outcomes and
the new questions' prefill features, without generating their target answers.
The offline label cost is recorded separately and is amortized over later uses.
The implemented route learns a conditional outcome predictor and
averages its forecasts. The project has not solved the global optimal design or
cost-allocation problem over all possible estimators.

## 2. Why likelihood is an appropriate training objective

At a fixed question, write p for its true success probability and q for a
prediction in (0,1). The expected binary log loss is

\[
\mathbb E[\ell(q,Y)]
=-p\log q-(1-p)\log(1-q)
=H(\operatorname{Ber}(p))+
D_{\mathrm{KL}}(\operatorname{Ber}(p)\|\operatorname{Ber}(q)).
\]

It is minimized by reporting p, with the boundary understood as a limit when
p is 0 or 1. This supplies a statistical reason to learn probabilities from
binary labels. The fitted restricted model and finite dataset still determine
how closely that target can be estimated.

For squared probability loss, the conditional-mean decomposition is

\[
\mathbb E[(Y-q)^2\mid x]
=p(1-p)+(q-p)^2.
\]

Both logarithmic and quadratic scores are standard proper scoring rules; see
[Gneiting and Raftery, 2007](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf).
These are established mathematical facts, not new results of this project.

## 3. From the statistical objective to optimization

For fixed standardized vectors z_i, the main predictor is

\[
q_{w,b}(z)=\sigma(w^\top z+b).
\]

The fitted readout solves the regularized empirical problem

\[
\min_{w,b}\;\frac1n\sum_i
\left[\log(1+e^{w^\top z_i+b})-y_i(w^\top z_i+b)\right]
+\frac\lambda2\|w\|_2^2.
\]

This objective is convex for the fixed-feature linear head. The L2 term controls
coefficient magnitude, and development data choose the penalty. In sklearn's
parameterization lambda=1/(n*C), so the sample-size study rescales actual C to
keep every candidate mean-loss penalty constant across sample sizes. See the
[pinned sklearn objective](https://scikit-learn.org/1.6/modules/linear_model.html#logistic-regression).

The current domain experts and domain classifier are fitted as separate logistic
regressions. Their probability mixture is a nonlinear readout. Earlier jointly
trained MLP, bilinear, and residual-gate branches use nonconvex objectives. Their
architecture choices were hypotheses evaluated by experiments, not the unique
solution of the convex problem above.

## 4. How individual probability errors relate to score error

For the realized benchmark, let e_i=q_i-Y_i and bar_e=sum_i a_i e_i. The exact
weighted identity is

\[
\underbrace{\sum_i a_i e_i^2}_{\text{observed Brier loss}}
=\underbrace{\bar e^2}_{\text{squared benchmark-score error}}
+\underbrace{\sum_i a_i(e_i-\bar e)^2}_{\text{dispersion of individual errors}}.
\]

In particular,

\[
(\widehat S_B-S_B)^2\le\sum_i a_i(q_i-Y_i)^2.
\]

The analogous inequality holds for error against expected score with Y_i
replaced by p_pi(x_i). No independence assumption is needed for these algebraic
identities. The bound does not provide a tight confidence interval on our score
forecasts, and a lower per-question loss need not monotonically lower the mean
error: the components can change by different amounts.

This relationship motivates reporting probability loss and group-score error
together. In the completed size study, 1.7B pooled NLL improves at all three
subjects as labels grow, while its absolute subject-score biases increase.
The result is consistent with treating those two endpoints separately.

## 5. Which mathematical tools address which research questions?

| Question | Mathematical perspective | Completed project work |
|---|---|---|
| What is the prediction target? | Conditional expectation under a fixed policy | Defined in the early memo and midterm; official policy is pinned in current studies |
| Why binary labels and log loss? | Bernoulli likelihood and proper probability scoring | Outcome-based training with NLL/Brier evaluation |
| How is a small head fitted? | Regularized empirical risk minimization; convex logistic optimization | Frozen-feature logistic heads, fixed grids and source-dev selection |
| Is the data budget restrictive? | Local Hessian geometry, effective degrees of freedom, learning curves | Local IRLS capacity audit and completed 600/1200/2100 matched-label study |
| Do domains need separate mappings? | Shared versus conditional function classes; data-sharing/flexibility tradeoff | Pooled heads, domain experts, known/learned routing and domain controls |
| How stable are measured differences? | Paired statistical inference with dependent observations kept together | Question bootstrap shared across methods/sizes/solvers; repeated historical answers kept in question clusters |
| What happens under a change of domain? | Distribution shift and calibration of a transported predictor | Separate covered-domain and held-out-subject evaluations |
| What is the cheapest reliable estimator? | Constrained estimation/design with offline and online costs | Component costs and limited retrospective pilots; no general optimal-budget solution |

The representation choice is a substantive assumption: a useful predictor of
success can be learned from the stored prompt vector. Predictive comparisons
against constant, domain and text baselines test its empirical value. The
project has no general theorem that this vector preserves all information about
future correctness or transfers across arbitrary policies.

The statistical mechanism behind the pooled-versus-expert difference remains an
interpretation. At 2100 labels, both solvers' mixtures have slightly lower train
loss and higher main-test loss than pooled heads. The experiment establishes
that performance pattern in this regime; shared-signal/estimation-variance
arguments motivate its explanation.

## 6. Role of sequential or dynamical modeling

The original [October 21 memo](../experiments/history/early_design/RESEARCH_MEMO.md)
also describes the target as an initial value:

\[
V^\pi(s_0(x))=\mathbb E_\pi[R\mid s_0(x)],\qquad R=Y.
\]

This is the fixed-policy value-estimation viewpoint; terminal rollout outcomes
can supervise an initial value predictor. See
[Sutton and Barto, chapters 3 and 5](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf).

The present implementation directly estimates the initial conditional value
from prefill features. It does not learn token/state transition dynamics or
apply Bellman bootstrapping. An analysis of how success evolves during reasoning
would be a separate sequential problem. The stored last-token vector is a
summary of the initial information, not an assumed complete Markov state.

For an interactive task, an initial prediction would average over possible
future observations and actions under the specified model and environment.
Predicting a particular execution as new feedback arrives would require a
different observation contract and evaluation. The value-estimation notation
does not by itself establish the usefulness of the current features for that
setting.

## 7. Chronology and contribution statement

- October 21: the research memo explicitly formulates fixed-policy value
  prediction and a binomial outcome likelihood. Several proposed extensions in
  that memo were design hypotheses, not completed results.
- Midterm: conditional success probability, mean-probability benchmark estimation,
  regularized fitting, losses and uncertainty are written explicitly in
  [the task definition](../midterm_report/main.tex).
- November 7: the capacity audit and larger-data learning curve quantify the
  small-label regime. These analyses were added in response to the sample-size
  question; they were not the original derivation of the earlier architectures.
- November 8: this note organizes the established mathematics and existing
  experiments into one account. No new model, GPU job or outcome collection is
  introduced by the note.

The accurate description is a statistically formulated empirical ML study.
Its contributions are the specified pre-generation estimator, controlled data
and method comparisons, and measured gains and transfer limits. The mathematical
tools justify objectives, diagnostics and comparisons. A new generalization
theorem or a globally optimal evaluator is not a completed contribution.
