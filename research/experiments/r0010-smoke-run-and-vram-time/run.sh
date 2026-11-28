#!/usr/bin/env bash
# Card r0010: time whole epochs of the shared conv-net experiment (research/experiments/convnet)
# with its config's `timing` cut, full LPL. Besides the run's metrics (epoch_seconds,
# gpu_peak_mib, monitor_seconds) it samples GPU utilisation and memory once a second into
# gpu_samples.csv, to tell whether the data loader or the GPU limits the epoch time.
set -euo pipefail

card_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run_dir="${RLAB_RUN_DIR:-.}"
mkdir -p "$run_dir"

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total \
    --format=csv,nounits -l 1 >"$run_dir/gpu_samples.csv" &
sampler_pid=$!
trap 'kill "$sampler_pid" 2>/dev/null || true' EXIT

RLAB_SMOKE=0 RLAB_TIMING=1 bash "$card_dir/../convnet/run.sh"
