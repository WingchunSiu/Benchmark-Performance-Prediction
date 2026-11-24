#!/usr/bin/env bash
set -euo pipefail
python3 -m unittest discover -s experiments/task_information/active_evaluation -p 'test_*.py' -v
modal run experiments/task_information/active_evaluation/runner.py
python3 experiments/task_information/active_evaluation/build_report.py
