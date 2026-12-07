# CSCI 467 final report

**Predicting Benchmark Scores from Prefill States** compares logistic regression, a multilayer perceptron (MLP), and a mixture of experts (MoE) on a shared split across MMLU-Pro, GPQA, CRUXEval-output, and MBPP+. The predictors use hidden states from one fixed Qwen3-1.7B checkpoint. The earlier Qwen3-8B study motivates our use of benchmark score error.

- [Editable manuscript](main.tex) and [references](main.bib)
- [Current PDF](main.pdf) and [verification record](verification.json)
- [Manual error review](../experiments/task_information/benchmark_specific/score_confirmation/joint_training/ERROR_REVIEW.md)
- [Original midterm](https://github.com/WingchunSiu/Benchmark-Performance-Prediction/blob/4a62cba6e9174777dc8dad7606dbd4d1e74b83d6/midterm_report/README.md)

## Rebuild the report

Clone the [report branch](https://github.com/WingchunSiu/Benchmark-Performance-Prediction/tree/cs467-final). Use Python 3.11 and install [Tectonic](https://tectonic-typesetting.github.io/). The commands below rebuild the report locally from the saved aggregate results without a Modal account.

```sh
git clone --branch cs467-final --single-branch https://github.com/WingchunSiu/Benchmark-Performance-Prediction.git
cd Benchmark-Performance-Prediction/final_report
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'matplotlib==3.9.0' 'pypdf==6.20.1'
python build_results.py
tectonic -X compile main.tex --keep-logs
python verify_report.py
mkdir -p ../output/pdf
cp main.pdf ../output/pdf/cs467_final_report.pdf
```

`build_results.py` recreates the workflow diagram, the two results tables, and both result plots. `verify_report.py` checks the reported values, page count, and PDF links, then records hashes for the report and its inputs.

| Report evidence | Saved files |
|---|---|
| Benchmark score and development tables | [Score estimates](../experiments/task_information/benchmark_specific/score_confirmation/joint_training/evaluate_report.json) and [development results](../experiments/task_information/benchmark_specific/score_confirmation/joint_training/fit.json) |
| MoE training and routing figures | [Checkpoint diagnostics](../experiments/task_information/benchmark_specific/score_confirmation/joint_training/debug_components.json) and [trained-only comparison](../experiments/task_information/benchmark_specific/score_confirmation/joint_training/trained_only_diagnostic.json) |
| Manual error analysis | [Nine reviewed cases and selection rule](../experiments/task_information/benchmark_specific/score_confirmation/joint_training/ERROR_REVIEW.md) and [saved review metadata](../experiments/task_information/benchmark_specific/score_confirmation/joint_training/error_review.json) |
| Structured-output transfer example | [IFStruct results](../experiments/task_information/benchmark_specific/score_confirmation/heldout_breadth/evaluate.json) |

## Data and protocol

The training pool uses 2,015 MMLU-Pro questions from chemistry, engineering, and mathematics, plus 96 questions each from CRUXEval-output and MBPP+. The development pool uses 168 MMLU-Pro questions and 32 questions from each code benchmark. GPQA and IFStruct are used for evaluation. We obtain the predictor's pass/fail labels by running Qwen3-1.7B and grading its responses under the corresponding benchmark protocol.

| Benchmark | Dataset release used | Frozen policy and version |
|---|---|---|
| MMLU-Pro | [Hugging Face `TIGER-Lab/MMLU-Pro`, revision `b189ec7`](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be/data) | Test Parquet for questions, validation Parquet for worked examples in prompts. Evaluator revision `f418b11`. See the [frozen protocol](../experiments/task_information/benchmark_specific/score_confirmation/protocol.json). |
| GPQA | [Simple Evals Diamond CSV](https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv) and [GPQA authors' Main archive, revision `56686c0`](https://github.com/idavidrein/gpqa/blob/56686c06f5e19865c153de0fdb11be3890014df7/dataset.zip) | Diamond and disjoint Main questions. `simple-evals` revision `652c89d`. See the [Diamond protocol](../experiments/task_information/benchmark_specific/score_confirmation/protocol.json) and [Main protocol](../experiments/task_information/benchmark_specific/score_confirmation/moe_confirmation/protocol.json). |
| CRUXEval-output | [`data/cruxeval.jsonl`, revision `190faf1`](https://github.com/facebookresearch/cruxeval/blob/190faf16d175b5847b0af05d937872b1fb395942/data/cruxeval.jsonl) | Original output prediction prompt and scorer. See the [pinned code protocol](../experiments/task_information/benchmark_specific/score_confirmation/code_transfer/protocol.json). |
| MBPP+ | [EvalPlus MBPP+ v0.2.0 release](https://github.com/evalplus/mbppplus_release/releases/tag/v0.2.0) | `MbppPlus.jsonl.gz` and EvalPlus 0.3.1, with the original base and plus tests. See the [pinned code protocol](../experiments/task_information/benchmark_specific/score_confirmation/code_transfer/protocol.json). |
| IFStruct | [`data/test.jsonl`, revision `73e03a6`](https://github.com/Liquid4All/ifstruct/blob/73e03a6d3a8508357ba430675a106d4887abedf3/data/test.jsonl) | JSON and YAML subsets for the Discussion's transfer example. See the [held-out protocol](../experiments/task_information/benchmark_specific/score_confirmation/heldout_breadth/protocol.json). |

From the repository root, download these public benchmark files with Python 3.11. The script writes to `output/datasets/` and checks each file against the recorded SHA-256. The [source manifest](benchmark_sources.json) lists the exact download URLs and checksums.

```sh
python3 final_report/fetch_benchmark_sources.py
```

These downloads provide the benchmark questions and grading references. The recorded training run uses `/work/joint_training/inputs.npz` in the project archives, with prefill features, model outcomes, and train/dev indices. Anyone can [rebuild the published report](#rebuild-the-report) from its aggregate results. Repeating the original item-level runs uses the archived inputs listed below.

The [joint preparation manifest](../experiments/task_information/benchmark_specific/score_confirmation/joint_training/prepare.json) pins the matched feature matrix and parent inputs. The [parent preparation manifest](../experiments/task_information/benchmark_specific/score_confirmation/joint_suite/prepare.json) pins the source outcomes, three query outcome files, code support labels, metadata, and feature arrays. The main solver revision is `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` in the [official Qwen repository](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e). The original 8B experiments and commands are in the [midterm evidence map](https://github.com/WingchunSiu/Benchmark-Performance-Prediction/blob/4a62cba6e9174777dc8dad7606dbd4d1e74b83d6/midterm_report/README.md).

## Rerun the evaluation and analysis

We ran the experiments on Modal. To rerun them, install the CLI and sign in to your own Modal account. See the [Modal setup guide](https://modal.com/docs/guide/getting-started).

```sh
python3 -m pip install modal 'numpy==1.26.4'
modal setup
```

Use a Modal workspace with access to the original archives, or create the volumes in your own workspace and restore the required inputs from an authorized copy. Use the volume names below so the published runners can find them. Keep the archived directory paths within each volume. Use `modal volume create` to create a volume and `modal volume put` to upload its inputs. See the [Modal volume commands](https://modal.com/docs/cli/latest/volume).

| Mount | Volume | Contents |
|---|---|---|
| `/runs` | `cs467-public-outcomes-20261023` | Archived knowledge runs and their inputs |
| `/work` | `cs467-nonagentic-code-20261130` | Archived code runs and joint predictor artifacts |
| `/cache` | `cs467-self-success-cache` | Model cache. This volume can start empty. |
| `/scaled` | `cs467-scaled-value-20261022` | Historical inputs used in upstream overlap checks |
| `/eval` | `cs467-heldout-breadth-20261206` | Held-out evaluation artifacts. The runner can create this volume. |

The public checkout contains the saved aggregate results for the local report build. The item-level archives contain the following inputs for reruns. Run the commands below from `experiments/task_information/benchmark_specific/score_confirmation`.

| Report evidence | Archived input |
|---|---|
| Original knowledge training and development outcomes | `/runs/cs467-general-task-prediction-20261119-v1/execution` |
| MMLU-Pro and GPQA initial outcomes and split | `/runs/cs467-score-confirmation-20261128-v1`, including `source_arrays.npz`, `query_metadata.json`, and `outcomes.npz` |
| Independent MMLU-Pro and GPQA additions used in the later joint panel | `/runs/cs467-moe-confirmation-20261129-v1`, including metadata and `outcomes.npz` |
| Code split, inputs, and official labels | `/work/nonagentic_code`, including `metadata.json`, `support_labels.json`, and `all_labels.npy` |
| Controlled fit and archived comparator vectors | `/work/joint_training`, `/work/joint_suite`, and `/runs/cs467-moe-selection-control-20261130-v1` |

For the archived study, run the following commands in order. The runners reuse completed registered stages. To reconstruct their parent artifacts, follow the upstream commands below first.

```sh
modal run joint_suite/run_joint.py --stage pipeline
modal run joint_training/run_training.py --stage pipeline
modal run joint_training/diagnose_trained.py
modal run joint_training/debug_components.py
modal run joint_training/error_review.py
python3 joint_training/correct_aggregate_labels.py
python3 joint_training/build_report.py
```

The [knowledge protocol and run guide](https://github.com/WingchunSiu/Benchmark-Performance-Prediction/blob/4a62cba6e9174777dc8dad7606dbd4d1e74b83d6/experiments/task_information/benchmark_specific/score_confirmation/RESULTS.md) document the initial inputs and frozen command sequence. The following upstream commands reproduce the archived knowledge and code stages with those source inputs.

```sh
modal run preflight.py
modal run runner.py
modal run moe_confirmation/preflight.py
modal run moe_confirmation/confirm.py
modal run selection_control/control.py
modal run code_transfer/preflight.py
modal run code_transfer/run_code.py --stage prepare
modal run code_transfer/run_code.py --stage extract
modal run code_transfer/run_code.py --stage predict_source
modal run code_transfer/run_code.py --stage generate
modal run code_transfer/run_code.py --stage grade
modal run code_transfer/resume_code.py
python3 code_transfer/report.py
```

The original code grading stage saved both official grader outputs before an aggregation exception. Once both outputs exist, the resume command completes the analysis from those files. If you restored the archived grader outputs, start at the resume step. See the [code result and grading provenance](../experiments/task_information/benchmark_specific/score_confirmation/code_transfer/RESULTS.md).

The [IFStruct evaluation](../experiments/task_information/benchmark_specific/score_confirmation/heldout_breadth/RESULTS.md) records the 192 JSON and 192 YAML prompts and the frozen knowledge predictor. Run `modal run heldout_breadth/run.py` from `experiments/task_information/benchmark_specific/score_confirmation` to reproduce the diagnostic on the registered Modal volume.

The [midterm data recipe](https://github.com/WingchunSiu/Benchmark-Performance-Prediction/blob/4a62cba6e9174777dc8dad7606dbd4d1e74b83d6/experiments/controlled_math/data_recipe/README.md) and [broader midterm evaluation](https://github.com/WingchunSiu/Benchmark-Performance-Prediction/blob/4a62cba6e9174777dc8dad7606dbd4d1e74b83d6/experiments/controlled_math/generalization/README.md) provide the original run commands and data sources. The final report cites the archived AIME finding as motivation.

### Run on another GPU cluster

To run on a cluster such as USC CARC Discovery, adapt the Modal launchers to the local scheduler and shared storage. Discovery uses Slurm. Use the dependency versions declared in the Modal images. Configure the archived inputs and model cache at the paths expected by the experiment stages. Keep the original benchmark splits, prompts, decoding settings, and graders. See the [USC CARC guide to running jobs](https://www.carc.usc.edu/user-guides/hpc-systems/using-our-hpc-systems/running-jobs).
