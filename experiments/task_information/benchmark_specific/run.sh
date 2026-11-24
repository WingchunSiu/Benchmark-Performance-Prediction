#!/usr/bin/env bash
set -euo pipefail
python3 -m unittest discover -s experiments/task_information/benchmark_specific -p 'test_*.py' -v
modal run experiments/task_information/benchmark_specific/runner.py
modal run experiments/task_information/benchmark_specific/diagnose.py
python3 experiments/task_information/benchmark_specific/build_report.py
