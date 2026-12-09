#!/usr/bin/env bash
# Usage: bash run.sh [condition [seed ...]] or bash run.sh --task-index index
set -euo pipefail

experiment_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "$experiment_dir/../../.." && pwd)"
cd "$project_root"

if [[ -z "${RLAB_RUN_DIR:-}" ]]; then
    mkdir -p "$experiment_dir/runs"
    RLAB_RUN_DIR="$(mktemp -d "$experiment_dir/runs/run-XXXXXXXX")"
fi
mkdir -p "$RLAB_RUN_DIR"
export RLAB_RUN_DIR RLAB_METRICS="${RLAB_METRICS:-$RLAB_RUN_DIR/metrics.jsonl}"
if [[ -s "$RLAB_METRICS" ]]; then
    printf 'Metrics already exist in %s\n' "$RLAB_METRICS" >&2
    exit 1
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-6}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export PYTHONHASHSEED=0

config="$RLAB_RUN_DIR/config.yaml"
cp "$experiment_dir/config.yaml" "$config"
cp "$project_root/uv.lock" "$RLAB_RUN_DIR/uv.lock"
args=(--config "$config")
if [[ "${1:-}" == "--task-index" ]]; then
    args+=("$@")
elif (( $# > 0 )); then
    args+=(--condition "$1")
    shift
    if (( $# > 0 )); then
        args+=(--seeds "$@")
    fi
fi

dependencies=()
if [[ "${RLAB_SMOKE:-0}" == 1 ]]; then
    args+=(--smoke --device "${SHAPES3D_DEVICE:-cpu}")
else
    dependencies+=(--with h5py==3.16.0)
    args+=(--device "${SHAPES3D_DEVICE:-cuda}")
fi
exec uv run --frozen "${dependencies[@]}" python -m neuroscience_project.lpl.shapes3d_run "${args[@]}"
