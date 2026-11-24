#!/usr/bin/env bash
set -euo pipefail
python3 -m unittest discover -s experiments/task_information/prefix_replay -p 'test_*.py' -v
modal run experiments/task_information/prefix_replay/runner.py
