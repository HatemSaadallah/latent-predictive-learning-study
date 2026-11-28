#!/usr/bin/env bash
# Single-neuron LPL experiment: every panel of config.yaml, every seed, in one process.
# rlab sets RLAB_RUN_DIR and RLAB_METRICS, and RLAB_SMOKE=1 for a smoke run.
set -euo pipefail

experiment_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "$experiment_dir/../../.." && pwd)"
cd "$project_root"

args=(--config "$experiment_dir/config.yaml")
if [[ "${RLAB_SMOKE:-0}" == "1" ]]; then
    args+=(--smoke)
fi

exec uv run --frozen python -m neuroscience_project.lpl.toy_run "${args[@]}"
