#!/usr/bin/env bash
# CIFAR-10 layer-local conv net: one condition, every seed of config.yaml, in one process.
# Usage: run.sh [condition [seed ...]]. Without arguments it runs the config's condition and
# seeds; the conv-net cards pass their condition (and, to split seeds across jobs, seeds).
# rlab sets RLAB_RUN_DIR and RLAB_METRICS, and RLAB_SMOKE=1 for a smoke run.
set -euo pipefail

experiment_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "$experiment_dir/../../.." && pwd)"
cd "$project_root"

args=(--config "$experiment_dir/config.yaml")
if [[ $# -ge 1 ]]; then
    args+=(--condition "$1")
    shift
fi
if [[ $# -ge 1 ]]; then
    args+=(--seeds "$@")
fi
if [[ "${RLAB_SMOKE:-0}" == "1" ]]; then
    args+=(--smoke)
fi

exec uv run --frozen python -m neuroscience_project.lpl.convnet_run "${args[@]}"
