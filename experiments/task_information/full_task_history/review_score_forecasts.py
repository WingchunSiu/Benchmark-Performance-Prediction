"""Read-only, post-hoc score audit of frozen experiment aggregates.

No fitting, candidate selection, new outcomes, or changes to original results.
Run from any directory; output stays beside this script.
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCES = {}
ROWS = []
MMLU = ("mmlu_covered", "mmlu_subject_shift", "mmlu_eight_subjects")


def read(relative):
    path = ROOT / relative
    content = path.read_bytes()
    SOURCES[relative] = hashlib.sha256(content).hexdigest()
    return json.loads(content)


def add(family, setting, method, suite, seed, metrics, groups=None,
        equal_group_sizes=False):
    row = dict(family=family, setting=setting, method=method, suite=suite,
               seed=seed, nll=metrics["nll"],
               subject_mae_pp=metrics.get("score_mae_pp"))
    if "actual" in metrics and "predicted" in metrics:
        actual, predicted = metrics["actual"], metrics["predicted"]
        error = 100 * abs(predicted - actual)
        row.update(actual=actual, predicted=predicted)
    elif groups and all("predicted" in g for g in groups.values()):
        counts = [g.get("n", 200 if equal_group_sizes else None)
                  for g in groups.values()]
        assert all(n is not None for n in counts)
        actual = sum(n * g.get("observed", g.get("actual"))
                     for n, g in zip(counts, groups.values())) / sum(counts)
        predicted = sum(n * g["predicted"]
                        for n, g in zip(counts, groups.values())) / sum(counts)
        error = 100 * abs(predicted - actual)
        row.update(actual=actual, predicted=predicted)
    else:
        # Stability exports macro bias; this cohort has exactly 200/subject.
        assert equal_group_sizes
        error = abs(metrics["bias_pp"])
    if "score_error_pp" in metrics:
        # Some exports average float32 predictions but compute residuals in
        # float64; allow < .0001 pp and retain the original residual metric.
        assert abs(error - metrics["score_error_pp"]) < 1e-4, (family, setting, method, suite)
        error = metrics["score_error_pp"]
    row["suite_absolute_error_pp"] = error
    ROWS.append(row)


for filename, family in [("score.json", "sequential_sft"),
                         ("modes_score.json", "behavior_modes")]:
    data = read(f"experiments/task_information/trajectory_supervision/{filename}")
    for setting, suites in data["results"].items():
        for suite, result in suites.items():
            for method, metrics in result["metrics"].items():
                add(family, setting, method, suite, 467, metrics)

data = read("experiments/task_information/benchmark_specific/results.json")
for method, suites in data["metrics"].items():
    for suite, conditions in suites.items():
        for metrics in conditions["specific"]:
            add("benchmark_specific", "specific", method, suite,
                metrics["seed"], metrics)

data = read("experiments/task_information/full_task_history/evaluate.json")
for setting, methods in data["metrics"].items():
    if setting not in ("mmlu_only", "mixed128"):
        continue
    for method, runs in methods.items():
        for run in runs:
            for suite, metrics in run["suites"].items():
                add("task_history", setting, method, suite, run["seed"], metrics)

data = read("experiments/task_information/full_task_history/answer_state_results.json")
for method, result in data["arms"].items():
    add("answer_state", "complete_answer_diagnostic", method, "mmlu_covered",
        467, result["metrics"], result["groups"], equal_group_sizes=True)

data = read("experiments/task_information/full_task_history/partial_execution_results.json")
for checkpoint, result in data["by_checkpoint"].items():
    for method, arm in result["arms"].items():
        add("partial_execution", f"k{checkpoint}", method,
            f"unfinished_{result['questions']}", 467, arm["metrics"], arm["groups"])

data = read("experiments/task_information/full_task_history/stability_results.json")
add("stability", "covered600", "baseline", "mmlu_covered", 467,
    data["baseline"], equal_group_sizes=True)
for method, result in data["averages"].items():
    add("stability", "covered600", method, "mmlu_covered", "ensemble",
        result["metrics"], equal_group_sizes=True)
    ROWS[-1]["subject_mae_delta_ci95"] = result["paired_query_ci95"]["score_mae_pp"]

data = read("experiments/task_information/method_comparison/evaluate.json")
for key, metrics in data["metrics"].items():
    parts = key.split("__")
    if parts[2:4] != ["n128", "target"]:
        continue
    suite, seed, _, setting, method = parts
    add("target_support", "n128_target", method, suite, seed, metrics)

grouped = defaultdict(list)
for row in ROWS:
    grouped[(row["family"], row["setting"], row["method"], row["suite"])].append(row)
summaries = []
for (family, setting, method, suite), rows in grouped.items():
    result = dict(family=family, setting=setting, method=method, suite=suite,
                  runs=len(rows))
    for metric in ["nll", "suite_absolute_error_pp", "subject_mae_pp"]:
        values = [r[metric] for r in rows if r[metric] is not None]
        result[metric] = mean(values) if values else None
    summaries.append(result)

macro_groups = defaultdict(list)
for row in summaries:
    if row["suite"] in MMLU:
        macro_groups[(row["family"], row["setting"], row["method"])].append(row)
macros = []
for (family, setting, method), rows in macro_groups.items():
    if len(rows) != len(MMLU):
        continue
    result = dict(family=family, setting=setting, method=method)
    for metric in ["nll", "suite_absolute_error_pp", "subject_mae_pp"]:
        result[metric] = mean(r[metric] for r in rows)
    macros.append(result)

for relative, digest in SOURCES.items():
    assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest
output = dict(
    date="2026-11-28", scope="Post-hoc review of frozen, previously inspected query sets.",
    definitions={
        "suite_absolute_error_pp": "100 * abs(mean prediction - recorded suite score); weight questions by their original suite membership.",
        "subject_mae_pp": "Original equal-subject absolute-error metric; separate from suite error.",
        "run_aggregation": "Mean absolute error over ALL saved runs, not error of averaged predictions and not best seed.",
        "mmlu_three_suite_macro": "Equal weight to each existing MMLU suite; retrospective reporting, not a new preregistered test.",
        "nll": "Original stored NLL aggregation, unchanged.",
        "uncertainty": "No new intervals inferred from rounded aggregates. Existing stability subject-error intervals are conditional on fitted models.",
    }, source_sha256=SOURCES, rows=ROWS, suite_means=summaries,
    mmlu_three_suite_macro=macros,
)
destination = HERE / "score_forecast_review.json"
destination.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
print(f"Wrote {len(ROWS)} rows from {len(SOURCES)} unchanged aggregate files to {destination}")
