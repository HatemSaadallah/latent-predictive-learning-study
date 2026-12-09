#!/usr/bin/env bash
# MNIST toy digits (Supp. Note S4), plan §1.9 and criteria M1-M2 (§2.8): every rule, both
# sequences and every seed of config.yaml in one CPU process, then the figures and verdicts.
# MNIST must already be under the config's data.root; fetch it on a machine with internet:
#     uv run --frozen python -m neuroscience_project.lpl.mnist_run --config <config> --download
# rlab (or slurm_job.sh) sets RLAB_RUN_DIR and RLAB_METRICS, and RLAB_SMOKE=1 for a smoke run.
# Writes into RLAB_RUN_DIR: env.json, inputs.sha256.json, config.resolved.json, results.npz,
# verdicts.json, figures/, and the metrics.
set -euo pipefail

experiment_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "$experiment_dir/../../.." && pwd)"
cd "$project_root"

config="$experiment_dir/config.yaml"
run_dir="${RLAB_RUN_DIR:?set RLAB_RUN_DIR to the run folder}"
export RLAB_METRICS="${RLAB_METRICS:-$run_dir/metrics.jsonl}"

args=(--config "$config")
if [[ "${RLAB_SMOKE:-0}" == "1" ]]; then
    args+=(--smoke)
fi

uv run --frozen python -m neuroscience_project.lpl.mnist_run "${args[@]}"
uv run --frozen python -m neuroscience_project.lpl.mnist_figures \
    --config "$config" --run-dir "$run_dir" --out "$run_dir/figures"
