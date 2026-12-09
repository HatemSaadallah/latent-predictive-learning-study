#!/usr/bin/env bash
# Submit from the project root on hatem-hpc or nour-hpc:
#   sbatch research/experiments/table_s2/slurm_job.sh
# Indices follow config order, with seeds varying fastest.
# The two concurrent tasks use 12 CPUs and two MIG slices in total.
#SBATCH --job-name=table_s2
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:4g.40gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-8%2
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
run_script="research/experiments/table_s2/run.sh"
job="${SLURM_ARRAY_JOB_ID:?Missing Slurm array job ID}"
index="${SLURM_ARRAY_TASK_ID:?Missing Slurm array task ID}"
run_root="$PWD/research/experiments/table_s2/runs"
mkdir -p "$run_root"
RLAB_RUN_DIR="$(mktemp -d "$run_root/$job-$index-XXXXXXXX")"
export RLAB_RUN_DIR
export RLAB_METRICS="$RLAB_RUN_DIR/metrics.jsonl"

status=0
bash "$run_script" --task-index "$index" 2>&1 | tee "$RLAB_RUN_DIR/log.txt" || status=$?
printf '%s\n' "$status" >"$RLAB_RUN_DIR/exit_code"
exit "$status"
