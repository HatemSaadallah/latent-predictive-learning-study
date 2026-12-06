#!/usr/bin/env bash
# Swap experiment (Fig. 4). Usage: run.sh pretrain [seed ...] | run.sh swap [seed ...]
# - pretrain: the bias-free layer-local LPL network on CIFAR-10 (pretrain.yaml), 800 epochs.
# - swap: the dense layer on the canvas, then the swap exposures (config.yaml), on the
#   checkpoints that config names.
# rlab sets RLAB_RUN_DIR and RLAB_METRICS, and RLAB_SMOKE=1 for a smoke run. LPL_NUM_WORKERS
# overrides the data-loader worker count.
set -euo pipefail

experiment_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "$experiment_dir/../../.." && pwd)"
cd "$project_root"

stage="$1"
shift
case "$stage" in
    pretrain)
        module=neuroscience_project.lpl.convnet_run
        args=(--config "$experiment_dir/pretrain.yaml" --condition lpl)
        ;;
    swap)
        module=neuroscience_project.lpl.swap_run
        args=(--config "$experiment_dir/config.yaml")
        ;;
    *)
        echo "unknown stage: $stage (pretrain | swap)" >&2
        exit 2
        ;;
esac
if [[ $# -ge 1 ]]; then
    args+=(--seeds "$@")
fi
if [[ -n "${LPL_NUM_WORKERS:-}" ]]; then
    args+=(--num-workers "$LPL_NUM_WORKERS")
fi
if [[ "${RLAB_SMOKE:-0}" == "1" ]]; then
    args+=(--smoke)
fi

exec uv run --frozen python -m "$module" "${args[@]}"
