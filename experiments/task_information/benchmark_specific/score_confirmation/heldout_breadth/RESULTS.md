# Three new held-out benchmark families

The frozen Qwen3-1.7B predictor underestimated all three scores. Mean absolute score error was **19.83 pp**, compared with **15.31 pp** for the source pass-rate prior. With 32 target labels, the adjusted predictor gave **7.26 pp** and the direct sample gave **7.34 pp** on the same remaining items. With 64 labels, the errors were **5.44** and **5.47 pp** respectively.

[Registered protocol](protocol.json) · [Complete evaluation](evaluate.json)

## Score transfer

| Suite | Items | Fixed-policy observed score | Frozen routed forecast | Absolute error | Source-rate error | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| DROP, seeded development subset | 400 | 70.00% | 40.60% | 29.40 pp | 26.34 pp | .573 |
| HumanEval+, complete release | 164 | 64.02% | 45.88% | 18.15 pp | 18.71 pp | .630 |
| IFStruct, 192 JSON and 192 YAML prompts | 384 | 44.53% | 32.59% | 11.94 pp | 0.88 pp | .524 |

The frozen knowledge head forecasts DROP and IFStruct. The existing code head forecasts HumanEval+ using its original CRUXEval-output and MBPP+ labels. Applying the knowledge head to all three gives 25.80 pp, mostly from a larger HumanEval+ miss. The original four-family panel retains its 3.70 pp error. Across the resulting seven suites (2,903 query items) the equal-suite average for these routed forecasts is 10.61 pp. The older code rows include in-benchmark support and the three new suites have zero target fitting labels.

The original Simple Evals DROP run also scores 62.50% exact match and 68.22 F1. HumanEval base pass@1 is 70.12%. IFStruct and DROP are fixed evaluation subsets using their original graders. [DROP implementation](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/drop_eval.py) · [EvalPlus release](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) · [IFStruct evaluator](https://github.com/Liquid4All/ifstruct/tree/73e03a6d3a8508357ba430675a106d4887abedf3)

## Item inspection

- **DROP:** The model answered 74.14% of the 263 numeric-reference questions correctly, with a mean forecast of 40.39%. Text-reference questions passed at 62.04%, with a 41.02% forecast. The reader assigns very similar probabilities to both sets. Only two of 400 responses omit the requested answer line.
- **HumanEval+:** The 105 passing programs average 46.72% predicted success. The 48 programs that fail both grader partitions average 44.28%. The 10 that pass the base tests but fail the added tests average 44.55%. The code head ranks some items correctly (AUROC .630) while assigning low probabilities to most successes.
- **IFStruct:** JSON passes at 55.21% and YAML at 33.85%, while the forecast is 32.26% and 32.92% respectively. This accounts for most of the shortfall on the overall score. In YAML, the validator flags 16 JSON/flow-style replies and 16 cases whose first error is a YAML parse error. It also finds format-independent failures such as returning a dictionary where a list was required or returning too few entries. The frozen forecast barely changes across failure categories.

## Target sample at equal label budget

| Suite | Direct, 32 | Adjusted, 32 | Direct, 64 | Adjusted, 64 |
|---|---:|---:|---:|---:|
| DROP | 6.70 | 6.63 | 5.01 | 4.98 |
| HumanEval+ | 7.81 | 7.61 | 6.06 | 5.98 |
| IFStruct | 7.52 | 7.53 | 5.35 | 5.35 |
| Equal-suite mean, pp | 7.34 | 7.26 | 5.47 | 5.44 |

There are 2,000 support draws per row and budget from the fixed benchmarks. Both methods use the same labels in each draw. The adjusted estimate adds the sample's mean residual to the mean frozen forecast on the remaining questions. Every absolute error is computed per draw before averaging. This test measures sensitivity to the target sample conditional on the fixed suites and frozen heads. It gives little practical improvement beyond direct sampling on these three families.

## Execution and evidence

All forecasts were locked before generation. The exact overlap screen flagged zero matching prior task stems. The distinct-question sampling comparison uses the first occurrence of the repeated DROP context. Both selected rows contribute to the original benchmark score. Prefill processed 802,694 tokens in 22.0 measured GPU seconds. Generation produced 488,662 answer tokens in 316.8 measured GPU seconds, including 289.4 seconds for IFStruct. The IFStruct summary's latency field comes from local replay. GPU timings exclude startup and grading.

Run `modal run experiments/task_information/benchmark_specific/score_confirmation/heldout_breadth/run.py`. The [prediction](predict.json) and [generation](generate.json) locks record artifacts and timing. Recovery fixes preserved the registered benchmark membership and scoring protocol. The last recovery verified the retained HumanEval+ pass flags against the original CLI scores. [Prediction input amendment](implementation_amendment.json) · [Scheduler amendment](generation_amendment.json) · [Grade reader amendment](grading_amendment.json) · [Completed Modal run](https://modal.com/apps/michaelxiao1219/main/ap-2JM3TjBYL6v20rz5vlvINV)
