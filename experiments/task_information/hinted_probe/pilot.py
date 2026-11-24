"""Evaluate hinted short runs as probes; do not skip any original runs in the pilot."""

import argparse
import json
import math
import subprocess
from pathlib import Path


ARMS = ("hinted_short", "unhinted_short", "unhinted_full")


def cost(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("cost must be a finite nonnegative number")
    return value


def load_tasks(path):
    tasks, ids = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != {"id", "task", "hint", "hint_cost"}:
            raise ValueError("each task needs exactly id, task, hint, and hint_cost")
        for key in ("id", "task", "hint"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"{key} must be a nonempty string")
        if row["id"] in ids:
            raise ValueError(f"duplicate task ID: {row['id']}")
        ids.add(row["id"])
        cost(row["hint_cost"])
        tasks.append(row)
    if not tasks:
        raise ValueError("no tasks")
    return tasks


def evaluate_task(row, run, *, short_budget, full_budget, seed):
    if not 0 < short_budget < full_budget:
        raise ValueError("require 0 < short budget < full budget")
    record = {"id": row["id"], "hint_cost": row["hint_cost"], "seed": seed,
              "short_budget": short_budget, "full_budget": full_budget}
    for arm in ARMS:
        reply = run({
            "id": row["id"], "task": row["task"], "seed": seed,
            "hint": row["hint"] if arm == "hinted_short" else None,
            "budget": full_budget if arm == "unhinted_full" else short_budget,
        })
        if (not isinstance(reply, dict) or set(reply) != {"status", "cost"}
                or reply["status"] not in ("pass", "fail", "budget_exhausted")):
            raise ValueError(f"invalid adapter output for {row['id']} / {arm}")
        if arm == "unhinted_full" and reply["status"] == "budget_exhausted":
            raise ValueError("grade the full-budget artifact under the official policy, even at its cap")
        record[arm] = {"status": reply["status"], "cost": cost(reply["cost"])}
    return record


def summarize(rows):
    if not rows:
        raise ValueError("no completed tasks")
    n = len(rows)
    full_cost = sum(r["unhinted_full"]["cost"] for r in rows)
    result = {
        "tasks": n,
        "original_pass_rate": sum(r["unhinted_full"]["status"] == "pass" for r in rows) / n,
        "original_cost": full_cost,
    }
    for arm in ("hinted_short", "unhinted_short"):
        skipped = [r for r in rows if r[arm]["status"] == "fail"]
        false_skips = sum(r["unhinted_full"]["status"] == "pass" for r in skipped)
        probe_cost = sum(r[arm]["cost"] + (r["hint_cost"] if arm == "hinted_short" else 0) for r in rows)
        policy_cost = probe_cost + sum(r["unhinted_full"]["cost"] for r in rows if r[arm]["status"] != "fail")
        result[arm] = {
            "status_counts": {s: sum(r[arm]["status"] == s for r in rows)
                              for s in ("pass", "fail", "budget_exhausted")},
            "skip_rate": len(skipped) / n,
            "original_passes_among_skipped": false_skips,
            "original_pass_rate_among_skipped": false_skips / len(skipped) if skipped else None,
            "score_undercount_pp": 100 * false_skips / n,
            "probe_cost": probe_cost,
            "simulated_policy_cost": policy_cost,
            "relative_savings": 1 - policy_cost / full_cost if full_cost else None,
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="new JSONL results file")
    p.add_argument("--short-budget", type=int, required=True)
    p.add_argument("--full-budget", type=int, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--adapter-timeout", type=float, default=3600)
    p.add_argument("--adapter", nargs=argparse.REMAINDER,
                   help="adapter command and all its arguments (must come last)")
    args = p.parse_args()
    if not args.adapter:
        p.error("--adapter requires a command")
    if not 0 < args.short_budget < args.full_budget:
        p.error("require 0 < short budget < full budget")
    if not math.isfinite(args.adapter_timeout) or args.adapter_timeout <= 0:
        p.error("--adapter-timeout must be finite and positive")

    def run(request):
        proc = subprocess.run(args.adapter, input=json.dumps(request) + "\n", text=True,
                              stdout=subprocess.PIPE, check=True, timeout=args.adapter_timeout)
        return json.loads(proc.stdout)

    tasks, rows = load_tasks(args.tasks), []
    with args.out.open("x", encoding="utf-8") as out:
        for task in tasks:
            row = evaluate_task(task, run, short_budget=args.short_budget,
                                full_budget=args.full_budget, seed=args.seed)
            out.write(json.dumps(row) + "\n")
            out.flush()
            rows.append(row)
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
