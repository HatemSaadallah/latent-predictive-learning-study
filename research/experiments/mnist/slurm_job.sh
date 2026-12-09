#!/usr/bin/env bash
# MNIST toy digits (plan §1.9) in one CPU job on the Bocconi HPC (partition `stud`).
# Before submitting, on the login node (compute nodes have no internet), from the code
# snapshot's root:
#     uv run --frozen python -m neuroscience_project.lpl.mnist_run \
#         --config research/experiments/mnist/config.yaml --download
# Then submit from the same root:
#     sbatch --job-name=mnist research/experiments/mnist/slurm_job.sh
# The run folder is research/experiments/mnist/runs/<job name>-<job id>/, started by run.sh.
# A single 3 136-weight neuron: 24 runs of 1 000 SGD steps, no GPU needed.
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
set -uo pipefail

export PATH="$HOME/.local/bin:$PATH"
# Two CPUs for the job; torch would otherwise start one thread per core of the node.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"

run_dir="$PWD/research/experiments/mnist/runs/$SLURM_JOB_NAME-$SLURM_JOB_ID"
mkdir -p "$run_dir"
export RLAB_RUN_DIR="$run_dir"
export RLAB_METRICS="$run_dir/metrics.jsonl"

echo "slurm job $SLURM_JOB_ID on $(hostname), code $(cat GIT_REVISION), run $run_dir"
bash research/experiments/mnist/run.sh 2>&1 | tee "$run_dir/log.txt"
status="${PIPESTATUS[0]}"
echo "$status" >"$run_dir/exit_code"
echo "run.sh exit code $status"
exit "$status"
