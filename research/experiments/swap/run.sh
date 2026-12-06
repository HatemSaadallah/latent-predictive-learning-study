#!/usr/bin/env bash
# Swap experiment (Fig. 4). Usage:
#   run.sh pretrain [other.yaml] [seed ...]   the bias-free layer-local LPL network
#                                             (pretrain.yaml, or e.g. pretrain-stl10.yaml)
#   run.sh swap [other.yaml] [seed ...]       dense layer, then swap exposures (config.yaml, or
#                                             another config next to it, e.g. config-stl10.yaml
#                                             or the diagnostic diagnose-dense100.yaml)
#   run.sh control [other.yaml] <seed> <dense.pt>   the positive control on a stage-2 dense
#                                             checkpoint (CPU)
# rlab sets RLAB_RUN_DIR and RLAB_METRICS, and RLAB_SMOKE=1 for a smoke run. LPL_NUM_WORKERS
# overrides the data-loader worker count. pretrain-stl10.yaml is resumable: started again with
# the same RLAB_RUN_DIR and RLAB_METRICS, it continues from its last saved epoch.
set -euo pipefail

experiment_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "$experiment_dir/../../.." && pwd)"
cd "$project_root"

stage="$1"
shift
# An optional first argument ending in .yaml names another config of this folder.
config=""
if [[ $# -ge 1 && "$1" == *.yaml ]]; then
    config="$1"
    shift
fi
case "$stage" in
    pretrain)
        module=neuroscience_project.lpl.convnet_run
        args=(--config "$experiment_dir/${config:-pretrain.yaml}" --condition lpl)
        ;;
    swap)
        module=neuroscience_project.lpl.swap_run
        args=(--config "$experiment_dir/${config:-config.yaml}")
        ;;
    control)
        exec uv run --frozen python -m neuroscience_project.lpl.swap_control \
            --config "$experiment_dir/${config:-config.yaml}" --seed "$1" --dense "$2"
        ;;
    *)
        echo "unknown stage: $stage (pretrain | swap | control)" >&2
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
