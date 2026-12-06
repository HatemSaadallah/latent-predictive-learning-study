#!/usr/bin/env bash
# Spiking network (Fig. 5). Usage:
#   run.sh <condition> <seed>     condition: lpl | pred_off | hebb_off | inhib_off | inhib_fixed
# SPIKING_SIMULATOR_DIR is the authors' spiking_simulations folder with sim_lpl_spiking built
# (see README.md, "Spiking network"). rlab sets RLAB_RUN_DIR and RLAB_METRICS, and RLAB_SMOKE=1
# for a smoke run.
set -euo pipefail

experiment_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "$experiment_dir/../../.." && pwd)"
cd "$project_root"

args=(--config "$experiment_dir/config.yaml" --condition "$1" --seed "$2")
args+=(--simulator-dir "${SPIKING_SIMULATOR_DIR:?set it to the built spiking_simulations folder}")
if [[ "${RLAB_SMOKE:-0}" == "1" ]]; then
    args+=(--smoke)
fi

exec uv run --frozen python -m neuroscience_project.lpl.spiking_run "${args[@]}"
