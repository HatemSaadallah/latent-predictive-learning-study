#!/usr/bin/env bash
# CIFAR-10 layer-local conv net: one condition, every seed of config.yaml, in one process.
# Usage: run.sh [condition [seed ...]]. Without arguments it runs the config's condition and
# seeds; the conv-net cards pass their condition (and, to split seeds across jobs, seeds).
# rlab sets RLAB_RUN_DIR and RLAB_METRICS, and RLAB_SMOKE=1 for a smoke run. RLAB_TIMING=1
# (set by card r0010's run.sh) runs the config's timing cut instead. LPL_NUM_WORKERS overrides
# the config's data-loader worker count (cloud machines have more CPUs than the laptop).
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
if [[ -n "${LPL_NUM_WORKERS:-}" ]]; then
    args+=(--num-workers "$LPL_NUM_WORKERS")
fi
if [[ "${RLAB_SMOKE:-0}" == "1" ]]; then
    args+=(--smoke)
elif [[ "${RLAB_TIMING:-0}" == "1" ]]; then
    args+=(--timing)
fi

exec uv run --frozen python -m neuroscience_project.lpl.convnet_run "${args[@]}"
