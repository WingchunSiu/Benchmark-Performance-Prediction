#!/usr/bin/env bash
set -euo pipefail

study_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
modal run "$study_dir/runner.py" --stage prepare_execution
modal run "$study_dir/runner.py" --stage extract_text
modal run "$study_dir/runner.py" --stage fit_baselines
for seed in 467 468 469; do
    modal run "$study_dir/runner.py" --stage "fit_neural_$seed"
done
modal run "$study_dir/runner.py" --stage evaluate
modal run "$study_dir/verify_export.py"
python3 "$study_dir/build_report.py"
