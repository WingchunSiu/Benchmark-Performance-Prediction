# Historical trajectory supervision

**Question.** Does the frozen Qwen3-1.7B solver’s past output text contain learnable information that improves item-level prediction of this solver’s official success on different questions and task sources? The prediction input is the exact original prompt and established policy covariates. The target solver is unchanged, new questions are not answered, and all fitted predictors are locked before loading the official query outcomes. The six suites are previously inspected regressions, not prospective confirmation.

Earlier direct binary LoRA ([public outcomes](../../history/public_outcomes/REPORT.md)) gave frozen vs tuned NLL .48369 vs .49011 raw and .48349 vs .48155 after calibration. Training with a scalar post-solution hidden-state teacher ([future Qwen3](../../history/future_qwen3/REPORT.md)) gave .4823 vs .4821. Neither result tests assistant-token modeling of real historical outputs.

## Behavior-mode marginalization

Train a model to distinguish four subclasses of passes and four subclasses of failures; at query time sum the pass probabilities. The subclasses use surface features (shape) or shape plus position-aware lexical features (text), learned from historical responses. The shuffled control preserves outcome, train origin, group and subclass counts, with about 66% of train subclass labels changing in either fit pool. The historical text is never a query input. The mode-prediction diagnostic conditions on known pass/fail and is confined to developer examples: MMLU-only conditional mode CE is .950 for paired text vs 1.172 for shuffled (1.179 from priors). The same model can distinguish something about the future response without being a better general predictor of success.

**Source-only.** True text modes improve IFEval and IFBench NLL vs shuffled by −.033 [−.062, −.007] and −.289 [−.332, −.246]. The baseline comparisons separate probability quality from ranking: IFEval +.031 AUROC [−.007, +.067], IFBench +.056 [−.014, +.127]. IFEval aggregate error drops from 11.66 to 0.62 pp; IFBench still misses by 46.70 pp with AUROC .501. On all three official MMLU suites, true text modes worsen both NLL and AUROC vs logistic. Legacy NLL and score error improve while AUROC falls .035 [−.066, −.005].

**Mixed128.** True text modes worsen NLL vs matched logistic on five of six suites. Their MMLU developer mode CE improves relative to shuffled (.593 vs .728), but the developer gain does not translate to consistently better paired query estimates. IFEval actually reverses: +.093 NLL [+.033, +.149] vs shuffled. No mode recipe is selected for prospective confirmation.

The comparisons estimate the effect of a particular trajectory target and model under each fixed fit pool/readout selection, not the information-theoretic value of an entire trajectory. The shuffle breaks item pairing but preserves several output marginals; differences can reflect task-linked output style as well as reasoning. The large source-only IF NLL changes with uncertain within-suite ranking are consistent with better probability level rather than demonstrated item discrimination. Adding IF support also changes the fitted clusters and family weights; the between-condition difference is not a causal estimate of support alone.

Cells are group-macro NLL / Brier / within-group AUROC / absolute aggregate score error in percentage points. Legacy answers are weighted per question. Intervals above are pointwise 95% paired question-bootstrap intervals, not across training seeds.

| MMLU only (2,015) | Frozen logistic | Shape modes | Text modes | Shuffled text modes |
|---|---:|---:|---:|---:|
| MMLU covered (600) | .618 / .214 / .700 / 1.63 | .620 / .215 / .698 / 1.63 | .625 / .218 / .688 / 1.99 | .621 / .215 / .702 / 1.64 |
| MMLU subject shift (512) | .655 / .232 / .670 / 3.85 | .663 / .236 / .660 / 5.87 | .668 / .238 / .650 / 6.98 | .654 / .231 / .672 / 4.53 |
| MMLU eight subjects (660) | .673 / .240 / .620 / 6.20 | .677 / .242 / .625 / 7.52 | .686 / .247 / .603 / 8.52 | .671 / .239 / .620 / 6.12 |
| IFEval (413) | .679 / .229 / .511 / 11.66 | .640 / .219 / .520 / 4.91 | .629 / .216 / .542 / 0.62 | .661 / .226 / .506 / 9.96 |
| IFBench (172) | 1.390 / .523 / .445 / 60.27 | 1.109 / .424 / .486 / 51.33 | .996 / .381 / .501 / 46.70 | 1.284 / .494 / .434 / 58.05 |
| Legacy four groups (800) | .886 / .309 / .613 / 27.63 | .788 / .282 / .577 / 21.06 | .729 / .263 / .578 / 13.47 | .863 / .304 / .619 / 26.68 |

| Mixed128 (2,271) | Frozen logistic | Shape modes | Text modes | Shuffled text modes |
|---|---:|---:|---:|---:|
| MMLU covered (600) | .639 / .224 / .681 / 2.10 | .627 / .219 / .677 / 1.88 | .628 / .219 / .682 / 1.90 | .623 / .217 / .688 / 2.19 |
| MMLU subject shift (512) | .681 / .244 / .581 / 5.40 | .752 / .273 / .575 / 11.07 | .712 / .256 / .594 / 8.48 | .687 / .245 / .613 / 4.65 |
| MMLU eight subjects (660) | .676 / .241 / .622 / 7.52 | .736 / .264 / .588 / 10.20 | .720 / .259 / .592 / 9.71 | .706 / .254 / .581 / 7.60 |
| IFEval (413) | .736 / .260 / .533 / 8.94 | .916 / .306 / .485 / 8.37 | .902 / .298 / .510 / 8.92 | .809 / .271 / .560 / 6.21 |
| IFBench (172) | .540 / .178 / .640 / 10.39 | .602 / .182 / .651 / 7.14 | .619 / .192 / .641 / 8.52 | .633 / .197 / .641 / 7.58 |
| Legacy four groups (800) | 1.091 / .395 / .660 / 41.48 | 1.481 / .445 / .680 / 46.69 | 1.498 / .450 / .682 / 47.05 | 1.510 / .442 / .673 / 45.14 |

[Full aggregate results](modes_score.json): all metrics, reliability bins and registered paired intervals. [Modal run](https://modal.com/apps/michaelxiao1219/main/ap-a7bvpZjCqQMQPnVTaJpLsz), volume `cs467-public-outcomes-20261023`, `cs467-trajectory-modes-20261119-v1/evaluation.json`. Reproduce this exact run using commit `1890632` and `modal run experiments/task_information/trajectory_supervision/modes_remote.py`. Locked prediction SHA256 `8c4235f92fb6d29747d754abf1893b84f9d98210dabc91052f7b1a79ac5516ee`.

## Assistant-token modeling

[Protocol](protocol.json), [v2 first attempt](https://modal.com/apps/michaelxiao1219/main/ap-h0Lat7W0FsWzh4Cvrw3Xiu), and [v2 restart](https://modal.com/apps/michaelxiao1219/main/ap-p1iA4gqfCVoZKcs48cjNyO); volume `cs467-public-outcomes-20261023`, `cs467-trajectory-supervision-20261119-v2/`.

The original cached token IDs matched for all 2,439 history prompts. V1 stopped before training or scoring when prompt-only and teacher-forced BF16 passes of different shapes differed at the prompt boundary (min cosine .999848). V2 passes exact same-shape suffix-replacement invariance and the different-shape boundary threshold of .999; no training data, objectives or scoring rules changed. The 512-token cap clips 373/2,439 responses, retaining 551,624 of 975,227 tokens; assistant CE measures the retained text, not the entire rollout. The first v2 attempt received a Modal cancellation signal during the first trainable arm. The restart uses the original registration and artifact path, retaining the completed baseline. No query scores yet.
